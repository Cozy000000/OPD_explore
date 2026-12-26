"""Validate the generated cross-experiment summary against its raw inputs."""
import json
import math
import unittest

from opd import runtime
from opd.analysis import read
from opd.report import write
from opd.study import decision


class ResultConsistency(unittest.TestCase):
    def test_evidence(self):
        plan = decision()
        self.assertEqual(plan["run_long"], plan["upper_pct"] >= 5. and
                         plan["accuracy"]["fused_cov"] and plan["accuracy"]["fused_tokens"])
        self.assertEqual(len(read("full_batch_accuracy.json")), 15)
        self.assertEqual(len(read("replay.json")), 33)
        for deployment in ("disagg", "dp"):
            data = read(f"paired_{deployment}.json")
            self.assertEqual(len(data), 12)
            for row in data:
                self.assertEqual(len({r["tokens"] for r in row["steps"]}), 1)
                for rec in row["steps"]:
                    self.assertAlmostEqual(rec["tokens"]/rec["seconds"], rec["tps"])
        for op in read("operator_8192.json"):
            self.assertEqual(len(op["raw_ms"]), 100)
        for row in read("memory_controls.json"):
            self.assertLessEqual(row["peak_mib"], row["budget_mib"])
        self.assertLess(runtime.bytes_used(), 9_000_000_000)
        report = write()
        real = [s for block in read("gate_dp.json") for s in block["steps"] if not s["oracle"]]
        wall = sum(s["seconds"] for s in real)
        rollout = sum(max(s["gpus"], key=lambda g: g["wall"])["ms"]["rollout"] for s in real)
        dp = report["gate"]["dp"]
        self.assertAlmostEqual(dp["slower_endpoint_rollout_share"], rollout/(wall*1000))
        self.assertAlmostEqual((dp["baseline_mean_ms"]-dp["mean_ms_needed_for_5pct"])*1.05,
                               1000*wall/len(real))
        self.assertEqual(report["accuracy"], plan["accuracy"])
        for value in report["accuracy"].values():
            self.assertIsInstance(value, bool)
        self.assertEqual(report["gate"], plan["gate"] | {
            k: report["gate"][k] for k in ("dp", "disagg")})
        self.assertIn("paired_dp", report)
        self.assertIn("paired_disagg", report)
        self.assertTrue(math.isfinite(report["upper_pct"]))
        self.assertEqual(json.loads((runtime.ROOT/"summary.json").read_text()), report)
        self.assertGreater((runtime.ROOT/"report.md").stat().st_size, 1000)
