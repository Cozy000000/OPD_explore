"""Longitudinal study, conditional on measured end-to-end headroom."""
import random

from . import runtime
from .analysis import effect, joint_gate, read, resamples
from .distributed import launch
from .training import Training, VARIANTS, Stopwatch

import torch
import torch.distributed as dist


def decision():
    split, dp = read("gate_disagg.json"), read("gate_dp.json")
    expected = [(s, j) for s in (7, 13, 37) for j in range(6)]
    if any([(r["seed"], r["group"]) for r in rows] != expected for rows in (split, dp)):
        raise ValueError("Both complete three-seed paired schedules are required")
    gate = joint_gate(split, dp)
    upper = max(gate[key]["ci95_pct"][1] for key in
                ("ideal_disagg_over_best", "ideal_dp_over_best"))
    checks = read("full_batch_accuracy.json")
    valid = {}
    for name in ("fused_tokens", "fused_cov", "liger_fp32", "fused_recompute"):
        records = [r for r in checks if r["method"] == name]
        valid[name] = (sorted(r["seed"] for r in records) == [7, 13, 37] and
                       all(r["mean_abs_delta"] < 1e-4 and r[stage]["rel_l2"] < .01
                           and r[stage]["cosine"] > .9999
                           for r in records for stage in ("hidden", "lora")))
    return {"gate": gate, "upper_pct": upper, "accuracy": valid,
            "run_long": upper >= 5. and valid["fused_cov"] and valid["fused_tokens"]}


@torch.no_grad()
def heldout(t, seed):
    """Same fresh held-out rollout protocol and exact evaluator for every arm."""
    total = torch.zeros(2, device="cuda", dtype=torch.float64)
    for k in range(4):
        ids = t.data.heldout[k*32:(k+1)*32]
        payload = t._rollout(ids, seed + k, None)
        _, xs, xt = t._forward(payload, Stopwatch())
        if not t.dp:
            if t.rank == 0:
                dist.send(xt.contiguous(), 1)
                continue
            xt = torch.empty(len(xs), t.wt.shape[1], device="cuda", dtype=xs.dtype)
            dist.recv(xt, 0)
        from .loss import evaluate
        kl, _ = evaluate(xs, xt, t.ws, t.wt, method="fused_tokens", chunk=2048)
        total[0].add_(kl)
        total[1].add_(len(xs))
    dist.all_reduce(total)
    loss, tokens = total.tolist()
    return dict(kl=loss/tokens, tokens=int(tokens), prompts=128)


def longitudinal_job(rank, dp, seeds, steps):
    """Independent updates; no optimizer rollback or trajectory replay."""
    t = Training(rank, dp)
    variants = ["DP", "DP_cov"] if dp else list("ABCD")
    for i, key in enumerate(variants):
        t.step(VARIANTS[key], t.data.heldout[32*i:32*i+32], 2000+i)
    for seed in seeds:
        order = t.data.order(seed, steps * 32)
        arms = variants.copy()
        random.Random(seed).shuffle(arms)
        for key in arms:
            t.reset(seed)
            records = []
            for i in range(steps):
                record, _ = t.step(VARIANTS[key], order[32*i:32*i+32], seed*10000+i)
                records.append(record)
            t.check_replica()
            test = heldout(t, 900000+seed*10)
            if rank == 1:
                runtime.save(f"train/{key}-{seed}.json", dict(
                    seed=seed, variant=key, steps=records, heldout=test))


def summarize(seeds, steps):
    # Each independent trajectory is one resampling unit. Do not pretend
    # that 100 consecutive updates are 100 independent runs.
    totals, evaluation = {}, {}
    for key in VARIANTS:
        runs = [read(f"train/{key}-{seed}.json") for seed in seeds]
        if any(len(r["steps"]) != steps or any(s["fixed"] or s["oracle"] for s in r["steps"])
               for r in runs):
            raise ValueError("Incomplete or replayed training run")
        totals[key] = [[sum(s["tokens"] for s in r["steps"]),
                        sum(s["seconds"] for s in r["steps"])] for r in runs]
        evaluation[key] = [r["heldout"] for r in runs]
    def throughput(key):
        return sum(t for t, _ in totals[key])/sum(w for _, w in totals[key])
    # C changes the communication direction. DP and A are the reference layouts.
    ref = max(("A", "DP"), key=throughput)
    draws = resamples(seeds)
    results = {k: effect(totals[ref], v, draws) for k, v in totals.items()}
    return dict(reference=ref, throughput=results, validation=evaluation,
                meets_speed_threshold=[k for k, v in results.items()
                                       if v["ci95_pct"][0] >= 5. and v["gain_pct"] >= 5.])


def run():
    record = decision()
    runtime.save("decision.json", record)
    if not record["run_long"]:
        print("Insufficient speed headroom or accuracy. Stopping before long training.")
        return record
    seeds = (7, 13, 37)
    for dp in (True, False):
        launch(longitudinal_job, dp, seeds, 100)
    record["long"] = summarize(seeds, 100)
    runtime.save("decision.json", record)
    return record
