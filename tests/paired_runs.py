"""End-to-end matched comparisons, distinct from the oracle upper bound."""
import json
import unittest

from opd import runtime
from opd.distributed import launch
from opd.paired import paired_job, replay_job


class PairedRuns(unittest.TestCase):
    def _paired(self, dp, name):
        launch(paired_job, dp, [7, 13, 37], 4, name)
        data = json.loads((runtime.ROOT/name).read_text())
        self.assertEqual(len(data), 12)
        expected = {"DP", "DP_cov"} if dp else set("ABCD")
        for block in data:
            self.assertEqual({r["variant"] for r in block["steps"]}, expected)
            self.assertEqual(len(set(r["tokens"] for r in block["steps"])), 1)
            for r in block["steps"]:
                self.assertFalse(r["fixed"] or r["oracle"])
                self.assertTrue(0 < r["tokens"] <= 8192)
                self.assertTrue(r["tps"] > 0)

    def test_dp(self):
        self._paired(True, "paired_dp.json")

    def test_liger(self):
        output = "paired_liger.json"
        launch(paired_job, True, [7, 13, 37], 3, output, True)
        rows = json.loads((runtime.ROOT/output).read_text())
        self.assertEqual(len(rows), 9)
        for row in rows:
            self.assertEqual({r["variant"] for r in row["steps"]}, {"DP", "DP_cov", "DP_liger"})
            self.assertEqual(len({r["tokens"] for r in row["steps"]}), 1)

    def test_split(self):
        self._paired(False, "paired_disagg.json")

    def test_replay(self):
        launch(replay_job, "replay.json")
        rows = json.loads((runtime.ROOT/"replay.json").read_text())
        self.assertTrue(all(r["fixed"] for r in rows))
        self.assertEqual(len(rows), 33)
        self.assertLess(max(r["kl"] for r in rows)-min(r["kl"] for r in rows), 1e-4)
