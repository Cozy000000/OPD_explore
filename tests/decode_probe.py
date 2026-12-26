"""Measure the real static-cache decoder before choosing rollout optimizations."""
from collections import defaultdict
from statistics import median
import unittest
import time
import gc

import torch
from torch.profiler import profile, ProfilerActivity

from opd import runtime
from opd.models import GraphSampler, Questions, load_model


def init_gpu():
    torch.cuda.set_device(0)
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 70 * 2**30:
        raise RuntimeError("Device in use")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    runtime.check_space()


@torch.no_grad()
def decode_profile(g, q, n, *, launch_counts=True):
    batch = q.batch(q.order(7, n))
    g.capture()
    limit = g.limit
    samples = []
    for k in range(2):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = g.generate(*batch, 70000)
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*1000)
    lengths = out.response.tolist()
    def start_row():
        g.limit = 16
        g.generate(*batch, 70000)
        g.limit = limit
    start_row()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(17)]
    for i in range(16):
        events[i].record()
        for _ in range(8):
            g.graph.replay()
    events[-1].record()
    torch.cuda.synchronize()
    intervals = [x.elapsed_time(y)/8 for x,y in zip(events, events[1:])]
    report = dict(batch=n, limit=limit, width=batch[0].shape[1], max_cache=g.max_len,
                  response=lengths, wall_ms=samples, decode_ms=median(intervals),
                  intervals_ms=intervals, occupancy=sum(lengths)/n/max(lengths))
    if launch_counts:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            g.graph.replay()
            torch.cuda.synchronize()
        table = defaultdict(lambda: [0,0.])
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                table[e.name][0] += 1
                table[e.name][1] += e.time_range.elapsed_us()
        report["kernel_count"] = sum(x[0] for x in table.values())
        report["total_us"] = sum(x[1] for x in table.values())
        report["kernels"] = sorted([(count,us,name[:300]) for name,(count,us) in table.items()],
                                   key=lambda x:-x[1])
    print("batch", n, "ms", report["decode_ms"], "rollout", samples, "occupancy",
          report["occupancy"], "kernels", report.get("kernel_count"), flush=True)
    return report


class Probe(unittest.TestCase):
    def test_decode(self):
        init_gpu()
        q, model = Questions(), load_model(runtime.STUDENT, True)
        results = []
        for batch in (16, 32, 8, 4):
            s = GraphSampler(model, batch, q.max_prompt)
            results.append(decode_profile(s, q, batch, launch_counts=batch==16))
            del s
            runtime.save("next/probe.json", results)
        self.assertTrue(all(0. < r["occupancy"] <= 1. for r in results))
