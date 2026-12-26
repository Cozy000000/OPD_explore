"""Fixed-shape timing and KL agreement with local Qwen weights, single GPU."""
import math
import statistics
import unittest

import torch

from opd import runtime
from opd.measure import op_profile
from opd.models import Questions, load_model, GraphSampler, hidden


class ProjectionBenchmark(unittest.TestCase):
    @torch.no_grad()
    def test_primary(self):
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        runtime.check_space()
        questions = Questions()
        student = load_model(runtime.STUDENT, True)
        teacher = load_model(runtime.TEACHER)
        sampler = GraphSampler(student, 32, questions.max_prompt)
        sampler.capture()
        xs, xt = [], []
        order = questions.order(7, 32 * 5)
        for i in range(5):
            batch = questions.batch(order[i * 32:(i+1) * 32])
            inputs = sampler.generate(*batch, 2718+i).inputs()
            xs.append(hidden(student, inputs))
            xt.append(hidden(teacher, inputs))
            if sum(map(len, xs)) >= 8192:
                break
        self.assertGreaterEqual(sum(map(len, xs)), 8192)
        xs, xt = torch.cat(xs), torch.cat(xt)
        ws, wt = student.lm_head.weight, teacher.lm_head.weight
        rows = []
        def run(n, method, c, long=False):
            report = op_profile((xs[:n], xt[:n], ws, wt), method, c,
                                warmup=20 if long else 3, steps=100 if long else 8)
            rows.append(report)
            print(n, method, c, "ms", round(report["ms"], 3), "peak MiB",
                  round(report["peak_mib"], 1), "KL", round(report["mean_kl"], 7), flush=True)
            return report
        for n in (2048, 4096, 8192):
            for method in ("fused_tokens", "fused_cov", "fused_recompute"):
                chunks = [128, 256, 512, 1024, 2048] if method == "fused_tokens" else [
                    1024, 2048, 4096, 8192, 16384]
                for chunk in chunks:
                    run(n, method, chunk)
            run(n, "liger_fp32", 1)
            runtime.save("operator_tuning.json", rows)
        # Freeze tuning choices before measuring.
        selected = {}
        for method in ("fused_tokens", "fused_cov", "fused_recompute"):
            options = {r["chunk"] for r in rows if r["method"] == method}
            def total(chunk):
                return sum(r["ms"] for r in rows if r["method"] == method and r["chunk"] == chunk)
            selected[method] = min(options, key=total)
        runtime.save("selected.json", selected)
        summary = []
        for method, chunk in [*selected.items(), ("liger_fp32", 1), ("liger", 1),
                              ("tokens", 1024), ("dense", 1), ("nitro_frozen", 16384)]:
            rec = run(8192, method, chunk, long=True)
            summary.append(rec)
            runtime.save("operator_8192.json", summary)
        ref = next(row["mean_kl"] for row in summary if row["method"] == "dense")
        for row in summary:
            self.assertTrue(all(math.isfinite(v) and v > 0 for v in row["raw_ms"]))
            if row["method"] not in ("liger", "nitro_frozen"):
                self.assertLess(abs(row["mean_kl"]-ref), 1e-4)
