"""Paired real Qwen3 training with a cached-gradient performance ceiling."""
import json
import unittest
from opd import runtime
from opd.distributed import launch
from opd.training import gate_job


class EndToEnd(unittest.TestCase):
    def paired(self, dp, seeds, groups, output):
        launch(gate_job, dp, seeds, groups, output)
        records = json.loads((runtime.ROOT/output).read_text())
        self.assertEqual(len(records), len(seeds)*groups)
        for pair in records:
            steps = pair["steps"]
            self.assertEqual([s["oracle"] for s in steps], [False, True, True, False])
            self.assertEqual(len(set(s["tokens"] for s in steps)), 1)
            self.assertTrue(all(s["tps"] > 0 and s["seconds"] > 0 for s in steps))
            self.assertAlmostEqual(steps[0]["kl"], steps[-1]["kl"], places=5)
            self.assertGreater(steps[0]["tokens"], 0)
            self.assertLessEqual(steps[0]["tokens"], 8192)

    def test_smoke(self):
        for dp in (False, True):
            self.paired(dp, [7], 1, f"gate_smoke_{int(dp)}.json")

    def test_disaggregated(self):
        self.paired(False, [7, 13, 37], 6, "gate_disagg.json")

    def test_colocated(self):
        self.paired(True, [7, 13, 37], 6, "gate_dp.json")
