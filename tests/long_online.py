"""Deliberately opt-in long trials; run on the same two device IDs as calibration."""
import unittest
import os

from opd.analysis import read
from opd.distributed import launch
from opd.long_run import (PRIMARY,EXTRA,SEEDS,longitudinal,evaluate_adapters,
                          controlled,verify_warmup,CONTROLLED_PREFIX)


class Train(unittest.TestCase):
    def _validate(self,methods,prefix=""):
        for seed in SEEDS:
            for arm in methods:
                r=read(f"next/train/{prefix}{arm}-{seed}.json")
                self.assertTrue(r["complete"])
                self.assertEqual(len(r["updates"]),100)
                self.assertEqual([e['step'] for e in r["evals"]],[25,50,75,100])
                self.assertEqual(r["warmup"],10)
                for j,s in enumerate(r["updates"]):
                    self.assertEqual(s["variant"],"full" if j<10 else arm)
                    self.assertFalse(s["fixed"] or s["oracle"])
                    self.assertGreater(s["tokens"],0)
                    self.assertLessEqual(s["tokens"],8192)

    def test_primary(self):
        launch(longitudinal,SEEDS,PRIMARY)
        self._validate(PRIMARY)

    def test_ablations(self):
        launch(longitudinal,SEEDS,EXTRA)
        self._validate(EXTRA)

    def test_controlled(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        methods=PRIMARY+EXTRA
        launch(controlled,SEEDS,methods)
        self._validate(methods,CONTROLLED_PREFIX)
        for seed in SEEDS:
            verify_warmup(methods,seed,CONTROLLED_PREFIX)

    def test_controlled_eval(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        tags=["initial"]+[f"{CONTROLLED_PREFIX}{name}-{seed}" for seed in SEEDS
                            for name in PRIMARY+EXTRA]
        launch(evaluate_adapters,tags)
        for tag in tags:
            result=read(f"next/test/{tag}-256.json")
            self.assertEqual(len(result["rows"]),1319)
            self.assertEqual(sum(r[2] for r in result['rows']),result['correct'])

    def test_testset(self):
        tags=["initial"]+[f"{name}-{seed}" for seed in SEEDS for name in PRIMARY]
        launch(evaluate_adapters,tags)
        for tag in tags:
            result=read(f"next/test/{tag}-256.json")
            self.assertEqual(result["n"],1319)
            self.assertEqual(len(result["rows"]),1319)
            self.assertEqual(sum(r[2] for r in result['rows']),result['correct'])
