"""CUDAGraph streams preserve original GEMM shapes for the skinny LoRA factors."""
import os
from statistics import median
import unittest
from opd.analysis import read
from opd.distributed import launch
from .join import probe
from .trim import compare


def winner():
    choices=[]
    for name in ("adapter","base"):
        rows=read(f"next/parallel_{name}_probe.json")
        if all(r["same"] and r["mismatch"]==0 for r in rows):
            choices.append((median([r["candidate_s"]/r["baseline_s"] for r in rows]),name))
    return min(choices)[1] if choices else None


class Overlap(unittest.TestCase):
    def test_probe(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        for mode in ("adapter","base"):
            probe(4096,mode)
        self.assertIsNotNone(winner())

    def test_wall(self):
        name=winner()
        if name is None:
            self.skipTest("Both graph schedules changed logits")
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(compare,None,4096,"flash","parallel",name)
        self.assertEqual(read("next/parallel_summary.json")["pairs"],36)
