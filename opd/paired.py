"""Direct controls. Only compare matched trajectory hashes within each layout."""
from dataclasses import replace
import hashlib
import json

import torch

from . import runtime
from .distributed import gather_records
from .measure import deviation
from .training import Training, VARIANTS


def _grad(t):
    return torch.cat([p.grad.detach().flatten() for p in t.params]) if t.has_student else None


def _check_same(block, runs):
    reference = block[0]
    for packed in block[1:]:
        if not torch.equal(packed, reference):
            raise ValueError("Cannot compare unequal on-policy trajectories")
    if max(r["kl"] for r in runs) - min(r["kl"] for r in runs) > 1.e-4:
        raise ArithmeticError("KL mismatch within a matched block")
    return hashlib.sha256(reference.cpu().numpy().tobytes()).hexdigest()


def paired_job(rank, dp, seeds, blocks, output, include_liger=False):
    """Real online throughput, with counterbalanced order and no cached gradients."""
    t = Training(rank, dp)
    names = ["DP", "DP_cov"] if dp else ["A", "B", "C", "D"]
    variants = dict(VARIANTS)
    if include_liger:
        variants["DP_liger"] = replace(VARIANTS["DP"], name="DP_liger",
                                       method="liger_fp32", chunk=1)
        names = ["DP", "DP_cov", "DP_liger"]
    for i, name in enumerate(names):
        t.step(variants[name], t.data.heldout[32*i:32*(i+1)], 111+i)
    result = []
    path = runtime.ROOT / output
    prior = json.loads(path.read_text()) if path.is_file() else []
    for seed in seeds:
        rows = [r for r in prior if r["seed"] == seed]
        if [r["group"] for r in rows] == list(range(blocks)):
            result.extend(rows)
            continue
        t.reset(seed)
        indices = t.data.order(seed, 32*blocks)
        for j in range(blocks):
            # Rotate every variant through all measurement positions. Each
            # matched set advances the reference trajectory by exactly one step.
            arms = names[j % len(names):] + names[:j % len(names)]
            state = t.snapshot()
            records, payloads, grads = [], [], {}
            for i, name in enumerate(arms):
                if i:
                    t.restore(state)
                run, cache = t.step(variants[name], indices[j*32:j*32+32], seed*10000+j)
                records.append(run)
                payloads.append(cache.packed)
                grads[name] = _grad(t)
                if name == names[0]:
                    reference = t.snapshot()
            digest = _check_same(payloads, records)
            grad_err = ({k: deviation(g, grads[names[0]]) for k, g in grads.items()}
                        if t.has_student else {})
            t.restore(reference)
            t.verify_update(state)
            row = dict(seed=seed, group=j, steps=records, grad_vs_baseline=grad_err,
                       ids_sha256=gather_records(digest))
            result.append(row)
            if rank == 1:
                print(seed, j, [(r["variant"], round(r["tps"], 1)) for r in records],
                      flush=True)
                runtime.save(output, result)
    if rank == 1:
        runtime.save(output.replace(".json", "_environment.json"), runtime.manifest())


def replay_job(rank, output):
    """Remove generation for a separate placement diagnostic on the same inputs."""
    trainer = Training(rank, False)
    seed = 7
    indices = trainer.data.order(seed, 32)
    base = list(VARIANTS[k] for k in "ABCD")
    variants = (base + [replace(v, name=v.name + "_pipe", tile=1024) for v in base]
                + [replace(v, name=v.name + "_fp32", fp32=True) for v in base[2:]])
    first, cache = trainer.step(base[0], indices, seed * 10000)
    assert first["tokens"] > 0
    state = trainer.snapshot()
    rows = []
    for iteration in range(4):
        outcomes = []
        for arm in (variants if iteration % 2 == 0 else reversed(variants)):
            trainer.restore(state)
            record, reuse = trainer.step(arm, indices, seed, fixed=cache.packed)
            if arm.name == "A":
                baseline = reuse
            outcomes.append(record)
        # A real gradient cannot precede its teacher. This control removes the
        # head and main payload but retains the teacher completion dependency.
        trainer.restore(state)
        ready, _ = trainer.step(base[0], indices, seed, fixed=cache.packed,
                                reuse=baseline, wait_for_teacher=True)
        ready["variant"] = "oracle_ready"
        outcomes.append(ready)
        if iteration:
            rows.extend(outcomes)
            if rank == 1:
                runtime.save(output, rows)
                print([(r["variant"], round(r["seconds"]*1000, 1)) for r in outcomes], flush=True)
