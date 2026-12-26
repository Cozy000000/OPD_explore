"""Blockwise LoRA gradient pilot. Seeds are separate from the main comparison."""
import unittest
import os

from opd import runtime
from opd.distributed import launch
from opd.rollout_pilot import run_pilot
from opd.analysis import read


class Pilot(unittest.TestCase):
    def test_pilot(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        file = "next/pilot.json"
        launch(run_pilot, (19, 29, 41), 8, file)
        rows = read(file)
        self.assertEqual(len(rows), 24)
        for row in rows:
            self.assertEqual(sum(row['lengths']), sum(row['counts']))
            self.assertEqual(len(row['gram']), 8)
            self.assertGreater(row["grad_norm"], 0)
