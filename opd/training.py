"""Real two-GPU on-policy steps and paired, identical-trajectory controls."""
from dataclasses import dataclass
import copy
import hashlib
import json
import time

import torch
import torch.distributed as dist

from . import runtime
from .distributed import (average_gradients, barrier, gather_records, load_head,
                          placed)
from .loss import evaluate
from .models import (GraphSampler, Questions, Trajectory, hidden, load_model,
                     lora_parameters)


@dataclass(frozen=True)
class Variant:
    name: str
    method: str
    placement: str
    chunk: int
    tile: int = 0
    fp32: bool = False


VARIANTS = {
    "A": Variant("A", "fused_tokens", "student", 2048),
    "B": Variant("B", "fused_cov", "student", 16384),
    "C": Variant("C", "fused_tokens", "teacher", 2048),
    "D": Variant("D", "fused_cov", "teacher", 16384),
    "DP": Variant("DP", "fused_tokens", "dp", 2048),
    "DP_cov": Variant("DP_cov", "fused_cov", "dp", 16384),
}


class Stopwatch:
    def __init__(self):
        self.events = {}
        self.start = time.perf_counter()
        self.mark("start")

    def mark(self, key):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events[key] = event

    def close(self):
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - self.start) * 1000
        previous = self.events["start"]
        parts = {}
        for name, event in self.events.items():
            if name != "start":
                parts[name] = previous.elapsed_time(event)
            previous = event
        return {"wall": elapsed, "ms": parts,
                "peak_mib": torch.cuda.max_memory_allocated() / 2**20}


@dataclass
class Reuse:
    packed: torch.Tensor
    objective: torch.Tensor | None
    grad: torch.Tensor | None


class Training:
    """0 = teacher, 1 = student, or one complete teacher/student pair per rank."""
    def __init__(self, rank, dp=False, seed=7):
        self.rank = rank
        self.dp = dp
        self.has_student = dp or rank == 1
        self.has_teacher = dp or rank == 0
        self.local_batch = 16 if dp else 32
        self.data = Questions()
        self.max_len = ((self.data.max_prompt + 256 + 15) // 16) * 16
        if self.has_student:
            self.student = load_model(runtime.STUDENT, True, seed)
            self.params = lora_parameters(self.student)
            self.reset(seed)
            self.sampler = GraphSampler(self.student, self.local_batch, self.data.max_prompt)
            self.sampler.capture()
            self.ws = self.student.lm_head.weight
        else:
            self.ws = load_head(runtime.STUDENT, "model.embed_tokens.weight")
        if self.has_teacher:
            self.teacher = load_model(runtime.TEACHER)
            self.wt = self.teacher.lm_head.weight
        else:
            self.wt = load_head(runtime.TEACHER, "lm_head.weight")
        assert (self.ws.shape, self.wt.shape) == ((151936, 1024), (151936, 4096))
        assert self.ws.dtype == self.wt.dtype == torch.bfloat16
        assert not self.ws.requires_grad and not self.wt.requires_grad
        barrier()

    @torch.no_grad()
    def reset(self, seed):
        if self.has_student:
            torch.cuda.manual_seed(seed)
            for p in self.params:
                if p.shape[0] == 8:
                    torch.nn.init.kaiming_uniform_(p, a=5**.5)
                else:
                    p.zero_()
            self.optimizer = torch.optim.AdamW(self.params, lr=1e-5, fused=True)

    def snapshot(self):
        if self.has_student:
            return ([p.detach().clone() for p in self.params],
                    copy.deepcopy(self.optimizer.state_dict()))

    @torch.no_grad()
    def restore(self, snapshot):
        if self.has_student:
            weights, optimizer = snapshot
            for actual, saved in zip(self.params, weights):
                actual.copy_(saved)
            self.optimizer.load_state_dict(copy.deepcopy(optimizer))
            self.optimizer.zero_grad(set_to_none=True)

    def _rollout(self, indices, draw_seed, fixed):
        if fixed is not None:
            return fixed
        if self.has_student:
            local = (indices[16*self.rank:16*(self.rank+1)] if self.dp else indices)
            batch = self.data.batch(local)
            return self.sampler.generate(*batch, draw_seed + (self.rank if self.dp else 0)).pack()
        return torch.empty((32, self.max_len + 3), device="cuda", dtype=torch.long)

    def _forward(self, payload, clock):
        if not self.dp:
            dist.broadcast(payload, src=1)
        traj = Trajectory.unpack(payload)
        inputs = traj.inputs()
        clock.mark("trajectory")
        student = teacher = None
        if self.has_teacher:
            with torch.no_grad():
                teacher = hidden(self.teacher, inputs)
            clock.mark("teacher")
        if self.has_student:
            student = hidden(self.student, inputs)
            clock.mark("student")
        return traj, student, teacher

    def step(self, variant, indices, draw_seed, *, reuse=None, fixed=None, wait_for_teacher=False):
        """reuse supplies the exact adjoint for a calibration step only.

        All timed on-policy steps, including ideal controls, regenerate IDs.
        fixed only applies to separately labelled no-rollout diagnostics.
        """
        if self.dp != (variant.placement == "dp"):
            raise ValueError("Wrong layout for this model allocation")
        if self.has_student:
            self.optimizer.zero_grad(set_to_none=True)
        barrier()
        torch.cuda.reset_peak_memory_stats()
        clock = Stopwatch()
        payload = self._rollout(indices, draw_seed, fixed)
        clock.mark("rollout")
        traj, hs, ht = self._forward(payload, clock)
        if self.dp:
            n = torch.tensor(len(hs), device="cuda", dtype=torch.int64)
            dist.all_reduce(n)
        if reuse is not None:
            if wait_for_teacher and not self.dp:
                signal = torch.ones(1, device="cuda")
                dist.broadcast(signal, src=0)
            loss, dx = reuse.objective, reuse.grad
        elif self.dp:
            loss, dx = evaluate(hs, ht, self.ws, self.wt, method=variant.method,
                                chunk=variant.chunk)
            loss = loss / len(hs)
            dx = (dx / n).to(hs.dtype)
        else:
            loss, dx = placed(hs if self.rank else ht, self.ws, self.wt,
                              variant.method, variant.chunk, variant.placement, variant.tile,
                              return_fp32=variant.fp32, on_ready=lambda: clock.mark("received"))
        clock.mark("objective")
        if self.has_student:
            hs.backward(dx)
            clock.mark("backward")
            if self.dp:
                average_gradients(self.params)
                clock.mark("allreduce")
            self.optimizer.step()
            clock.mark("optimizer")
        # No CPU-side collection, validation, I/O or test-only barrier in wall time.
        local = clock.close()
        if reuse is not None and not torch.equal(reuse.packed, payload):
            raise RuntimeError("Paired trajectory changed: cached adjoint would be invalid")
        local.update(traj.stats())
        if self.has_student:
            local["kl"] = loss.item()
            local["grad_norm"] = torch.cat([p.grad.reshape(-1) for p in self.params]).norm().item()
            if not (0. < local["grad_norm"] < 1e6 and -1e-4 <= local["kl"] < 1e5):
                raise ArithmeticError(f"Invalid update {local}")
        r0, r1 = gather_records(local)
        active = (r0, r1) if self.dp else (r1,)
        tokens = sum(r["tokens"] for r in active)
        seconds = max(r0["wall"], r1["wall"]) / 1000
        record = dict(variant=variant.name, seed=draw_seed, tokens=tokens,
                      truncated=sum(r["truncated"] for r in active),
                      kl=sum(r["kl"] * r["tokens"] for r in active)/tokens,
                      seconds=seconds, tps=tokens / seconds, gpus=[r0, r1],
                      oracle=reuse is not None, fixed=fixed is not None)
        return record, Reuse(payload, loss, dx)

    @torch.no_grad()
    def check_replica(self):
        if self.dp:
            flat = torch.cat([p.flatten() for p in self.params])
            src = flat.clone()
            dist.broadcast(src, src=0)
            torch.testing.assert_close(flat, src, atol=0., rtol=0.)

    def verify_update(self, start):
        if self.has_student:
            assert any(not torch.equal(p, x) for p, x in zip(self.params, start[0]))
            assert not self.student.lm_head.weight.requires_grad
        self.check_replica()

    def paired_block(self, variant, indices, draw_seed):
        # ABBA controls for clock/temperature drift. Use a single adapter and
        # Adam state at the beginning of every arm. Commit only the final real update.
        state = self.snapshot()
        r0, saved = self.step(variant, indices, draw_seed)
        records = [r0]
        for ideal in (True, True, False):
            self.restore(state)
            rec, generated = self.step(variant, indices, draw_seed,
                                       reuse=saved if ideal else None)
            if not torch.equal(saved.packed, generated.packed):
                raise RuntimeError("The matched rollout was not identical")
            records.append(rec)
        self.verify_update(state)
        checksum = hashlib.sha256(saved.packed.cpu().numpy().tobytes()).hexdigest()
        return dict(draw_seed=draw_seed, steps=records, ids_sha256=gather_records(checksum))


def gate_job(rank, dp, seeds, blocks, output):
    trainer = Training(rank, dp)
    variant = VARIANTS["DP" if dp else "A"]
    # Warm up rollout, backward, cuBLAS, Triton and optimizer before resetting.
    for i in range(2):
        trainer.step(variant, trainer.data.heldout[32*i:32*(i+1)], 421+i)
    previous = runtime.ROOT / output
    prior = json.loads(previous.read_text()) if previous.is_file() else []
    # A completed seed is independent of the next one. Never stitch a partial
    # optimizer trajectory to a freshly initialised student.
    results = []
    for seed in seeds:
        saved = [r for r in prior if r["seed"] == seed]
        if ([r["group"] for r in saved] == list(range(blocks))
                and all(s["variant"] == variant.name for r in saved for s in r["steps"])):
            results.extend(saved)
            continue
        trainer.reset(seed)
        order = trainer.data.order(seed, blocks*32)
        for i in range(blocks):
            rec = trainer.paired_block(variant, order[32*i:32*(i+1)], seed*10000+i)
            rec.update(seed=seed, group=i)
            results.append(rec)
            if rank == 1:
                ws = [round(step["seconds"], 4) for step in rec["steps"]]
                print(variant.name, seed, i, rec["steps"][0]["tokens"], ws, flush=True)
                runtime.save(output, results)
    if rank == 1:
        runtime.save(output.replace(".json", "_environment.json"), runtime.manifest())
