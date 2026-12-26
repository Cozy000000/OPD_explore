"""Benchmark only already constructed operands. Keep compilation out of timing."""
import gc
import math
import statistics

import numpy as np
import torch

from .loss import evaluate


def deviation(test, ref):
    a, b = test.flatten().double(), ref.flatten().double()
    err = (a - b).norm()
    norm = b.norm()
    return {"rel_l2": (err / norm.clamp_min(1e-20)).item(),
            "cosine": (torch.dot(a, b) / (norm * a.norm()).clamp_min(1e-30)).item(),
            "max_abs": (a - b).abs().max().item(), "ref_norm": norm.item()}


def op_profile(inputs, method, chunk, *, warmup=4, steps=12):
    xs, xt, ws, wt = inputs
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    current = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        loss, grad = evaluate(xs, xt, ws, wt, 1., method, chunk)
        del loss, grad
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
    start[0].record()
    for i in range(steps):
        loss, grad = evaluate(xs, xt, ws, wt, 1., method, chunk)
        start[i+1].record()
        if i + 1 != steps:
            del loss, grad
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - current
    times = [a.elapsed_time(b) for a, b in zip(start, start[1:])]
    median = statistics.median(times)
    v, ds, dt = len(ws), xs.shape[1], xt.shape[1]
    dims = dt + 2*ds
    if method in ("cov", "fused_cov", "fused_cov_comp"):
        dims += ds
    if method in ("nitro_frozen", "fused_recompute", "fused_recompute_comp", "recompute"):
        dims += ds + dt
    if method.endswith("_comp"):
        dims += ds * (2 if "cov" in method else 1)
    assert torch.isfinite(grad).all() and math.isfinite(loss.item())
    return dict(method=method, chunk=chunk, n=len(xs), v=v, ds=ds, dt=dt,
                mean_kl=loss.item() / len(xs), peak_mib=peak / 2**20,
                ms=median, p95_ms=float(np.percentile(times, 95)), raw_ms=times,
                gemm_tflops=2 * len(xs) * v * dims / (median * 1e9))
