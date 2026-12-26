"""End-to-end numerical gate under the same 16 + 16 split as the timing leader."""
import json
import os
import unittest

import torch
import torch.distributed as dist

from opd import runtime
from opd.distributed import launch, gather_records
from opd.loss import evaluate
from opd.measure import deviation
from opd.training import Training, Stopwatch
from tests.full_batch import autograd_reference


def _combined(dx, ref):
    a, b = dx.double().flatten(), ref.double().flatten()
    v = torch.stack((a.dot(a), b.dot(b), a.dot(b), (a-b).square().sum()))
    dist.all_reduce(v)
    return dict(rel_l2=float((v[3]/v[1]).sqrt()), cosine=float(v[2]/(v[0]*v[1]).sqrt()))


def _check(rank):
    torch.use_deterministic_algorithms(True)
    trainer = Training(rank, True)
    rows = []
    for seed in (7, 13, 37):
        trainer.reset(seed)
        payload = trainer._rollout(trainer.data.order(seed, 32), seed*10000, None)
        _, xs, xt = trainer._forward(payload, Stopwatch())
        n = sum(gather_records(len(xs)))
        obj, ref = autograd_reference(xs, xt, trainer.ws, trainer.wt)
        dist.all_reduce(obj)
        def vjp(grad):
            parts = torch.autograd.grad(xs, trainer.params, (grad/n).bfloat16(), retain_graph=True)
            v = torch.cat([g.flatten() for g in parts])
            dist.all_reduce(v)
            return v
        reference = vjp(ref)
        torch.testing.assert_close(vjp(ref), reference, atol=0., rtol=0.)
        for method, chunk in [("fused_tokens", 2048), ("fused_cov", 16384), ("liger_fp32", 1)]:
            loss, dx = evaluate(xs, xt, trainer.ws, trainer.wt, method=method, chunk=chunk)
            dist.all_reduce(loss)
            rec = dict(seed=seed, method=method, n=n, mean_abs_delta=abs((obj-loss).item())/n,
                       hidden=_combined(dx, ref), lora=deviation(vjp(dx), reference))
            rows.append(rec)
            if rank == 1:
                print(seed, n, method, rec["hidden"]["rel_l2"], rec["lora"]["rel_l2"], flush=True)
        del xs, xt
        if rank == 1:
            runtime.save("dp_accuracy.json", rows)


class DPAccuracy(unittest.TestCase):
    def test_global_error(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        launch(_check)
        rows = json.loads((runtime.ROOT/"dp_accuracy.json").read_text())
        self.assertEqual(len(rows), 9)
        for row in rows:
            with self.subTest(seed=row["seed"], method=row["method"]):
                self.assertLess(row["mean_abs_delta"], 1e-4)
                for field in ("hidden", "lora"):
                    self.assertLess(row[field]["rel_l2"], .01)
                    self.assertGreater(row[field]["cosine"], .9999)
