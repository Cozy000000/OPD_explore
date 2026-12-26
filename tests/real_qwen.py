"""Opt-in, local checkpoint integration. Does not run via unit test discovery."""
import unittest
import time
import torch

from opd import runtime
from opd.models import (load_model, Questions, GraphSampler, lora_parameters, hidden)
from opd.loss import evaluate
from opd.measure import deviation


class QwenIntegration(unittest.TestCase):
    def test_real_trajectory(self):
        self.assertTrue(torch.cuda.is_available())
        torch.cuda.set_device(0)
        runtime.check_space()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        started = time.perf_counter()
        q = Questions()
        s = load_model(runtime.STUDENT, True)
        t = load_model(runtime.TEACHER)
        sampler = GraphSampler(s, 32, q.max_prompt)
        sampler.capture()
        batch = q.batch(q.order(7, 32))
        print("Load/capture time", time.perf_counter() - started, "max_prompt", q.max_prompt,
              flush=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        a = sampler.generate(*batch, 2718)
        torch.cuda.synchronize()
        print(a.stats(), "generation ms", (time.perf_counter()-start)*1e3, flush=True)
        b = sampler.generate(*batch, 2718)
        self.assertTrue(torch.equal(a.pack(), b.pack()))
        for i in range(32):
            plen, count = int(a.prompt[i]), int(a.response[i])
            self.assertTrue(torch.equal(a.ids[i, :plen], batch[0][i, -plen:]))
            eos_flags = [int(k) in sampler.eos for k in a.ids[i, plen:plen+count].tolist()]
            self.assertFalse(any(eos_flags[:-1]))
            self.assertEqual(eos_flags[-1], bool(a.ended[i]))
            self.assertTrue(count == sampler.limit or eos_flags[-1])
        ids, live = a.inputs()
        self.assertEqual(int(live.sum()), a.stats()["tokens"])
        self.assertTrue(torch.equal(live.long().argmax(1), a.prompt - 1))
        self.assertTrue(torch.equal(live.sum(1), a.response))
        hs = hidden(s, (ids, live))
        with torch.no_grad():
            ht = hidden(t, (ids, live))
        inputs = (hs, ht, s.lm_head.weight, t.lm_head.weight)
        subset = (hs[::17], ht[::17], *inputs[2:])
        loss, ref = evaluate(*subset, method="dense")
        comparison = {}
        params = lora_parameters(s)
        self.assertEqual(len(params), 4 * s.config.num_hidden_layers)
        def full_pullback(grad):
            param_grads = torch.autograd.grad(hs[::17], params, (grad / len(grad)).bfloat16(),
                                              retain_graph=True)
            return torch.cat([g.flatten() for g in param_grads])
        lora = full_pullback(ref)
        probe = deviation(full_pullback(ref), lora)
        print("Repeat reference", probe, flush=True)
        for name, chunk in (("fused_tokens_comp", 512), ("fused_cov_comp", 8192),
                            ("fused_recompute_comp", 8192),
                            ("fused_tokens", 512), ("fused_cov", 8192),
                            ("fused_recompute", 8192), ("liger_fp32", 0), ("liger", 0)):
            got, dx = evaluate(*subset, method=name, chunk=chunk or 1)
            comparison[name] = dict(kl=got.item()/len(ref),
                                    mean_kl_error=abs(got.item()-loss.item())/len(ref),
                                    hidden=deviation(dx, ref), lora=deviation(full_pullback(dx), lora))
            print(name, comparison[name], flush=True)
        runtime.save("real_qwen_residual.json", dict(
            trajectory=a.stats(), sampled_positions=len(ref), true_kl=loss.item()/len(ref),
            idempotent=True, repeat_ref=probe, params=sum(p.numel() for p in params), comparisons=comparison,
            peak_mib=torch.cuda.max_memory_allocated()/2**20))
        for name, result in comparison.items():
            if name == "liger":
                continue  # Unmatched logits precision. Keep it as a diagnostic.
            self.assertLess(result["mean_kl_error"], 1e-4)
            for key in ("hidden", "lora"):
                self.assertLess(result[key]["rel_l2"], .01)
                self.assertGreater(result[key]["cosine"], .9999)
