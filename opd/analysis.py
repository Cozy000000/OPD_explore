"""Paired throughput analysis. Sampling units are complete same-state blocks."""
import json
from collections import defaultdict

import numpy as np

from . import runtime


def read(file):
    return json.loads((runtime.ROOT / file).read_text())


def interval(bootstrap):
    return [float(x) for x in np.percentile(bootstrap, [2.5, 97.5])]


def resamples(seeds, num=20000):
    # Resample seeds, then whole paired blocks within each sampled seed.
    groups = defaultdict(list)
    for i, seed in enumerate(seeds):
        groups[seed].append(i)
    idx = np.array(list(groups.values()))
    if idx.ndim != 2:
        raise ValueError("Expected balanced seed groups")
    rng = np.random.default_rng(20261223)
    m, n = idx.shape
    si = rng.integers(0, m, size=(num, m, 1))
    gi = rng.integers(0, n, size=(num, m, n))
    return idx[si, gi].reshape(num, m*n)


def effect(ref, new, draws):
    """Each row is total useful tokens and total wall seconds, not mean TPS."""
    a, b = np.asarray(ref, dtype=float), np.asarray(new, dtype=float)
    if a.shape != b.shape or not (np.all(a > 0) and np.all(b > 0)):
        raise ValueError("Disjoint sample sets, or nonpositive time/tokens")
    def tps(z):
        return z[..., 0] / z[..., 1]
    base, candidate = tps(a.sum(0)), tps(b.sum(0))
    boot = tps(b[draws].sum(1)) / tps(a[draws].sum(1))
    return dict(base_tps=float(base), candidate_tps=float(candidate),
                gain_pct=100. * float(candidate/base - 1.),
                ci95_pct=interval(100.*(boot - 1.)))


def gate_arrays(rows):
    ref, oracle = [], []
    for pair in rows:
        a, b, c, d = pair["steps"]
        if ([step["oracle"] for step in pair["steps"]] != [False, True, True, False]
                or any(step["fixed"] for step in pair["steps"])
                or len(set(step["tokens"] for step in pair["steps"])) != 1):
            raise ValueError("Invalid paired control")
        ref.append([a["tokens"] + d["tokens"], a["seconds"] + d["seconds"]])
        oracle.append([b["tokens"] + c["tokens"], b["seconds"] + c["seconds"]])
    return np.array(ref), np.array(oracle)


def gate_summary(rows):
    ref, oracle = gate_arrays(rows)
    draws = resamples([r["seed"] for r in rows])
    result = effect(ref, oracle, draws)
    steps = [s for pair in rows for s in pair["steps"] if not s["oracle"]]
    # Use the same endpoint that determines wall time for each real step.
    # Taking per-phase maxima could count the same wait twice.
    slower = [max(s["gpus"], key=lambda g: g["wall"]) for s in steps]
    wall_ms = sum(g["wall"] for g in slower)
    rollout_ms = sum(g["ms"]["rollout"] for g in slower)
    result.update(pairs=len(rows), actual_steps=len(steps), tokens=int(ref[:, 0].sum()),
                  baseline_mean_ms=1000*float(ref[:, 1].mean())/2,
                  ideal_mean_ms=1000*float(oracle[:, 1].mean())/2,
                  slower_endpoint_rollout_mean_ms=rollout_ms/len(steps),
                  slower_endpoint_rollout_share=rollout_ms/wall_ms,
                  mean_ms_needed_for_5pct=(1.-1./1.05)*wall_ms/len(steps),
                  max_gpu_mib=[max(s["gpus"][i]["peak_mib"] for s in steps) for i in range(2)],
                  truncated_frac=sum(s["truncated"] for s in steps)/(len(steps)*32),
                  mean_stages_ms=[{k: float(np.mean([s["gpus"][i]["ms"][k] for s in steps]))
                                   for k in steps[0]["gpus"][i]["ms"]} for i in range(2)])
    return result


def joint_gate(disagg, dp):
    if [(x["seed"], x["group"]) for x in disagg] != [(x["seed"], x["group"]) for x in dp]:
        raise ValueError("Gate schedules do not match")
    draws = resamples([r["seed"] for r in disagg])
    a, x = gate_arrays(disagg)
    b, y = gate_arrays(dp)
    # Each comparison is made against the best measured real deployment.
    actual = [a, b]
    best = int(np.argmax([z[:, 0].sum()/z[:, 1].sum() for z in actual]))
    return dict(disagg=gate_summary(disagg), dp=gate_summary(dp),
                fastest=["disagg", "dp"][best],
                actual_dp_over_disagg=effect(a, b, draws),
                ideal_disagg_over_best=effect(actual[best], x, draws),
                ideal_dp_over_best=effect(actual[best], y, draws))


def paired_summary(blocks, ref):
    by_name = defaultdict(list)
    expected = {s["variant"] for s in blocks[0]["steps"]} if blocks else set()
    if not expected:
        raise ValueError("Empty paired comparison")
    for block in blocks:
        names = [r["variant"] for r in block["steps"]]
        if (ref not in names or set(names) != expected or len(names) != len(set(names)) or
                len({r["tokens"] for r in block["steps"]}) != 1):
            raise ValueError("Not a valid matched block")
        for rec in block["steps"]:
            if rec["oracle"] or rec["fixed"]:
                raise ValueError("Diagnostic step in real end-to-end data")
            by_name[rec["variant"]].append(rec)
    draws = resamples([b["seed"] for b in blocks])
    z = {k: [[r["tokens"], r["seconds"]] for r in rows] for k, rows in by_name.items()}
    return {name: dict(**effect(z[ref], z[name], draws),
                       trials=len(rows), total_tokens=sum(x["tokens"] for x in rows),
                       median_gain_pct=100 * float(np.median(
                           [a["tps"]/b["tps"] - 1 for a, b in zip(rows, by_name[ref])])),
                       mean_seconds=float(np.mean([x["seconds"] for x in rows])),
                       p95_seconds=float(np.percentile([x["seconds"] for x in rows], 95)),
                       max_peak_mib=[max(x["gpus"][i]["peak_mib"] for x in rows)
                                     for i in range(2)],
                       token_mean_kl=float(np.average([x["kl"] for x in rows],
                                                       weights=[x["tokens"] for x in rows])),
                       max_abs_kl_diff=max(abs(a["kl"]-b["kl"]) for a, b in zip(rows, by_name[ref])))
            for name, rows in by_name.items()}
