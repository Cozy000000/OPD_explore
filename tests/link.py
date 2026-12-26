"""Two-GPU NCCL transfer latency and end-to-end placement equality checks."""
import unittest

import numpy as np
import torch
import torch.distributed as dist

from opd import runtime
from opd.distributed import barrier, gather_records, launch, placed
from opd.loss import evaluate


def _test_link(rank):
    rows = []
    for n in (256, 1024, 2048, 4096, 8192, 16384):
        for route, dim, reverse_type in (("one_way", 4096, None),
                                          ("round_trip", 1024, torch.bfloat16),
                                          ("round_trip_fp32", 1024, torch.float32)):
            sender = 0 if reverse_type is None else 1
            buf = torch.full((n, dim), 1. + rank, device="cuda", dtype=torch.bfloat16)
            if reverse_type is not None:
                back = torch.full_like(buf, 3. + rank, dtype=reverse_type)
            barrier()
            # An iteration is complete when both endpoints have finished; take
            # the slower endpoint of each group of ten transfers.
            timings = []
            for group in range(12):
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                barrier()
                a.record()
                for _ in range(10):
                    (dist.isend if sender == rank else dist.irecv)(buf, 1-rank).wait()
                    if reverse_type is not None:
                        (dist.irecv if sender == rank else dist.isend)(back, 1-rank).wait()
                b.record()
                b.synchronize()
                if group >= 2:
                    timings.append(a.elapsed_time(b)/10)
            assert float(buf[0, 0]) == 1. + sender
            if reverse_type is not None:
                assert float(back[0, 0]) == 4. - sender
            values = np.max(gather_records(timings), axis=0)
            size = n * dim * (2 + (0 if reverse_type is None else back.element_size()))
            rows.append(dict(tokens=n, route=route, bytes=size, raw_ms=values.tolist(),
                             median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                             effective_GB_s=float(size/np.median(values)/1e6)))
    if rank == 0:
        runtime.save("nccl.json", rows)
        print([r for r in rows if r["tokens"] == 8192], flush=True)
    rng = torch.Generator().manual_seed(132)
    def rand(*shape):
        return torch.randn(*shape, generator=rng).to(device="cuda", dtype=torch.bfloat16)
    ws, wt = rand(4159, 128)/128**.5, rand(4159, 256)/256**.5
    hs, ht = rand(2075, 128), rand(2075, 256)
    for method in ("fused_cov", "fused_tokens"):
        for tile in (0, 512):
            for placement in ("student", "teacher"):
                for fp32 in (False, True):
                    loss, grad = placed(ht if not rank else hs, ws, wt, method, 1024,
                                        placement, tile, return_fp32=fp32)
                    if rank == 1:
                        loss_ref, g = evaluate(hs, ht, ws, wt, method="dense")
                        torch.testing.assert_close(loss, loss_ref/len(hs), atol=1e-5, rtol=1e-5)
                        rel = (grad.float()*len(hs) - g).norm()/g.norm()
                        assert rel.item() < .01, (placement, method, tile, fp32, rel)
                    barrier()


class Placement(unittest.TestCase):
    def test_link_and_gradients(self):
        launch(_test_link)
