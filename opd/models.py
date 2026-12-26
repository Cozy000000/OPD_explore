"""Local Qwen checkpoints, parameter-efficient student, and EOS-aligned rollouts."""
import json
import math
import random
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from . import runtime


class LoRA(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device,
                                          dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device,
                                          dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        delta = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return torch.add(self.base(x), delta, alpha=self.scale)


def _float_residual(_module, args):
    # Only the residual stream stays FP32. Q/K/V, MLP, cached keys and the
    # states sent to the LM head keep the checkpoint's BF16 dtype.
    return (args[0].float(), *args[1:])


def _to_weight_type(module, _inputs, out):
    return out.to(module.weight.dtype)


def load_model(path, student=False, seed=7, fp32_residual=True):
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": torch.cuda.current_device()}, attn_implementation="sdpa")
    model.eval().requires_grad_(False)
    if student:
        torch.cuda.manual_seed(seed)
        if fp32_residual:
            model.model.layers[0].register_forward_pre_hook(_float_residual)
            for layer in model.model.layers:
                layer.input_layernorm.register_forward_hook(_to_weight_type)
                layer.post_attention_layernorm.register_forward_hook(_to_weight_type)
            model.model.norm.register_forward_hook(_to_weight_type)
        for block in model.model.layers:
            for target in ("q_proj", "v_proj"):
                setattr(block.self_attn, target, LoRA(getattr(block.self_attn, target)))
        if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
            raise RuntimeError("Expected tied student embeddings")
    assert not model.lm_head.weight.requires_grad
    assert not model.model.embed_tokens.weight.requires_grad
    return model


def lora_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


class Questions:
    """A fixed held-out partition is disjoint across all seeds and variants."""
    def __init__(self):
        if runtime.digest(runtime.STUDENT / "tokenizer.json") != runtime.digest(
                runtime.TEACHER / "tokenizer.json"):
            raise ValueError("Teacher/student tokenizer mismatch")
        self.tokenizer = AutoTokenizer.from_pretrained(runtime.STUDENT, local_files_only=True)
        self.pad = self.tokenizer.pad_token_id
        items = [json.loads(line) for line in runtime.DATASET.read_text().splitlines()]
        assert all(row["split"] == "train" for row in items)
        assert len(set(row["question"] for row in items)) == len(items)
        prompts = [self.tokenizer.apply_chat_template(
            [{"role": "user", "content": row["question"] + "\nGive a short solution and the final answer."}],
            add_generation_prompt=True, tokenize=False, enable_thinking=False) for row in items]
        encoded = self.tokenizer(prompts, add_special_tokens=False)["input_ids"]
        self.questions = [torch.tensor(ids, dtype=torch.long) for ids in encoded]
        self.max_prompt = max(map(len, self.questions))
        self.heldout = list(range(len(items) - 128, len(items)))
        self.train = list(range(len(items) - 128))

    def order(self, seed, count):
        rng = random.Random(seed)
        return sum((rng.sample(self.train, len(self.train))
                    for _ in range(math.ceil(count / len(self.train)))), [])[:count]

    def batch(self, indices):
        ids = [self.questions[i] for i in indices]
        width = max(map(len, ids))
        prompts = torch.full((len(ids), width), self.pad, dtype=torch.long)
        for i, row in enumerate(ids):
            prompts[i, -len(row):] = row
        return prompts.cuda(), torch.tensor(list(map(len, ids)), device="cuda")


@dataclass
class Trajectory:
    ids: torch.Tensor
    prompt: torch.Tensor
    response: torch.Tensor
    ended: torch.Tensor

    def pack(self):
        return torch.cat([self.prompt[:, None], self.response[:, None],
                          self.ended[:, None].long(), self.ids], dim=1).contiguous()

    @classmethod
    def unpack(cls, payload):
        return cls(payload[:, 3:].contiguous(), payload[:, 0], payload[:, 1], payload[:, 2].bool())

    def inputs(self):
        # The response at column p is predicted by hidden state p-1.
        length = int((self.prompt + self.response - 1).max().item())
        columns = torch.arange(length, device=self.ids.device)
        targets = columns[None, :] - self.prompt[:, None] + 1
        live = (targets >= 0) & (targets < self.response[:, None])
        return self.ids[:, :length].contiguous(), live

    def stats(self):
        return dict(tokens=int(self.response.sum()), max_new=int(self.response.max()),
                    truncated=int((~self.ended).sum()), prompts=len(self.prompt))


def hidden(model, inputs):
    ids, live = inputs
    # Rows are right padded; the causal mask protects every supervised position.
    return model.model(input_ids=ids, use_cache=False).last_hidden_state[live]


class GraphSampler:
    """A single CUDA graph for cached decode, with one variable length prefill.

    Each step samples from the full student softmax at temperature one.
    Once EOS is sampled the row is inert. No trajectory reuse across updates.
    """
    def __init__(self, model, batch, max_prompt, limit=256):
        self.model = model
        self.batch, self.limit = batch, limit
        self.max_len = ((max_prompt + limit + 15) // 16) * 16
        self.cache = StaticCache(config=model.config, max_batch_size=batch,
                                 max_cache_len=self.max_len, device="cuda", dtype=model.dtype)
        self.pad = int(model.generation_config.pad_token_id)
        self.eos = model.generation_config.eos_token_id
        if isinstance(self.eos, int):
            self.eos = [self.eos]
        self.token = torch.zeros((batch, 1), device="cuda", dtype=torch.long)
        self.attn = torch.zeros((batch, self.max_len), device="cuda", dtype=torch.long)
        self.pos = torch.zeros_like(self.token)
        self.col = torch.zeros(1, device="cuda", dtype=torch.long)
        self.step = self.col.clone()
        self.alive = torch.ones(batch, device="cuda", dtype=torch.bool)
        self.count = torch.zeros(batch, device="cuda", dtype=torch.long)
        self.generated = torch.empty(batch, limit, dtype=torch.long, device="cuda")
        self.graph = None

    def _sample(self, logits):
        # Gumbel-max via -log(Exp(1)); inputs are detached rollout logits.
        noise = torch.empty_like(logits, dtype=torch.float32).exponential_().log_()
        sampled = (logits.float() - noise).argmax(dim=1)
        new = torch.where(self.alive, sampled, self.pad)
        self.count.add_(self.alive)
        for eos in self.eos:
            self.alive.logical_and_(new != eos)
        self.token.copy_(new[:, None])
        self.generated.index_copy_(1, self.step, self.token)
        self.step.add_(1)

    def _decode(self):
        self.attn.index_fill_(1, self.col, 1)
        result = self.model(input_ids=self.token, attention_mask=self.attn,
                            position_ids=self.pos, cache_position=self.col,
                            past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self._sample(result.logits[:, -1])
        self.col.add_(1)
        self.pos.add_(1)

    @staticmethod
    def _decode_attention(module, query, key, value, attention_mask, scaling=None, **_):
        # One query position: the grouped query heads can be the query length
        # axis. No cache replication or materialisation of repeated K/V heads.
        b, heads, size, width = query.shape
        assert size == 1 and not torch.is_grad_enabled()
        q = query.reshape(b, key.shape[1], module.num_key_value_groups, width)
        result = F.scaled_dot_product_attention(q, key, value, attn_mask=attention_mask,
                                                is_causal=False, scale=scaling)
        return result.reshape(b, 1, heads, width), None

    @torch.no_grad()
    def capture(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        previous = self.model.config._attn_implementation
        ALL_ATTENTION_FUNCTIONS.register("opd_decode", self._decode_attention)
        try:
            self.model.config._attn_implementation = "opd_decode"
            self._capture()
        finally:
            self.model.config._attn_implementation = previous

    def _capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.col.zero_()
                self.pos.zero_()
                self.step.zero_()
                self._decode()
            self.col.zero_()
            self.pos.zero_()
            self.step.zero_()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self._decode()
        torch.cuda.synchronize()

    def replay(self,width,step):
        self.graph.replay()

    @torch.no_grad()
    def generate(self, prompts, lengths, seed, *, eager=False, frontier=None):
        n, width = prompts.shape
        assert n == self.batch and width + self.limit <= self.max_len
        torch.cuda.manual_seed(seed)
        self.attn.zero_()
        self.alive.fill_(True)
        self.count.zero_()
        self.step.zero_()
        self.generated.fill_(self.pad)
        self.col.fill_(width)
        self.pos.copy_(lengths[:, None])
        indices = torch.arange(width, device=prompts.device)
        positions = indices.unsqueeze(0) - (width - lengths[:, None])
        self.attn[:, :width].copy_(positions >= 0)
        first = self.model(input_ids=prompts, attention_mask=self.attn,
                           position_ids=positions.clamp_min(0), cache_position=indices,
                           past_key_values=self.cache, logits_to_keep=1, use_cache=True)
        self._sample(first.logits[:, -1])
        local_done = False
        for i in range(1, self.limit):
            if frontier is not None and i in frontier.cuts:
                if frontier.visit(i, self.count, self.alive):
                    break
            if not local_done and i % 8 == 0:
                local_done = not self.alive.any().item()
            if local_done:
                # A rank with no live rows must still join future DP decisions.
                if frontier is not None and i < frontier.cuts[-1]:
                    continue
                break
            if eager:
                self._decode()
            else:
                self.replay(width,i)
        # Move left padding to the end, keeping the EoS target itself supervised.
        source = torch.cat((prompts, self.generated), dim=1)
        offsets = torch.arange(self.max_len, device=prompts.device)[None, :] + width - lengths[:, None]
        ids = source.gather(1, offsets.clamp_max(source.shape[1] - 1))
        ids.masked_fill_(offsets >= width + self.count[:, None], self.pad)
        ended = ~self.alive
        if frontier is not None and frontier.censored is not None:
            ended.logical_and_(~frontier.censored)
        return Trajectory(ids, lengths, self.count.clone(), ended)
