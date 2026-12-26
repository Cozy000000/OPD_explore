"""Measure truncation sensitivity at a larger greedy cap on the same GSM8K questions."""
import os
import unittest

import torch

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.next_report import PANELS
from opd.models import load_model,Questions
from opd.long_run import evaluate_adapters
from opd.reference_study import TeacherGreedy
from opd.quality import TEST,greedy_test,TestQuestions


def teacher512(rank):
    torch.use_deterministic_algorithms(True)
    t=load_model(runtime.TEACHER)
    tests=TestQuestions(Questions().tokenizer)
    decoder=TeacherGreedy(t,32,tests.max_prompt,512)
    decoder.capture()
    result=greedy_test(rank,decoder,tests)
    if rank==1:
        result.update(engine="original",limit=512,source=runtime.digest(TEST))
        runtime.save("next/test/teacher-512.json",result)
        print("teacher",result["correct"],result["truncated"],flush=True)


class Sensitivity(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def _check(self,tag):
        r=read(f"next/test/{tag}-512.json")
        prev=read(f"next/test/{tag}-256.json")
        self.assertEqual(r["n"],1319)
        for k in ("adapter","source","engine"):
            self.assertEqual(r.get(k),prev.get(k))
        self.assertEqual(r["correct"],sum(g[2] for g in r["rows"]))
        self.assertEqual(r["truncated"],sum(1-g[4] for g in r["rows"]))
        self.assertEqual(len(r["prefix256"]),r["n"])
        for p,z in zip(r["prefix256"],r["rows"]):
            if p[4]:
                self.assertEqual(p,z)
            self.assertEqual(p[3],min(256,z[3]))
            self.assertEqual(p[4],int(z[4] and z[3]<=256))

    def test_teacher(self):
        if not (runtime.ROOT/"next/test/teacher-512.json").is_file():
            launch(teacher512)
        self._check("teacher")

    def _panel(self,name):
        prefix,arms,seeds=PANELS[name]
        tags=["initial"]+[f"{prefix}{m}-{s}" for s in seeds for m in arms]
        launch(evaluate_adapters,tags,"fast",512)
        for tag in tags:
            self._check(tag)

    def test_exploratory(self):
        self._panel("exploratory")

    def test_controlled(self):
        self._panel("controlled")

    def test_budget(self):
        self._panel("budget")

    def test_guard(self):
        self._panel("guard")

    def test_unit(self):
        self._panel("unit")
