"""Frozen-policy transfer to a local MATH partition with exact literal scores."""
import os
import itertools
import json
import unittest
from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.long_run import verify_warmup
from opd.math_tasks import boxed,last_number,protocol,partition,order,SEEDS,ARMS,PREFIX
from opd.math_run import run,evaluate


class MathTrial(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_protocol(self):
        self.assertEqual(last_number("#### 1 then -23,824.5"),-23824.5)
        self.assertIsNone(last_number("no numbers"))
        for text,expected in [(r"\boxed{ -23 }",-23),(r"1 2 3",None),
                              (r"\boxed{2} and \boxed{+17}",17),
                              (r"\boxed{3+x}",None),(r"\boxed{12,342}",12342),
                              (r"\boxed{2} then \boxed{1/2}",None)]:
            self.assertEqual(boxed(text),expected)
        cfg=protocol()
        groups,_=partition()
        self.assertEqual([len(groups[k]) for k in ("train","validation","test")],[3386,128,1024])
        self.assertEqual(len({v["id"] for k in groups for v in groups[k]}),4538)
        orders=[order(i) for i in range(len(SEEDS))]
        self.assertEqual(set(sum([list(zip(x,x[1:])) for x in orders],[])),
                         set(itertools.permutations(ARMS,2)))
        for row in orders+list(zip(*orders)):
            self.assertEqual(sorted(row),sorted(ARMS))
        path="next/math_protocol.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),json.loads(json.dumps(cfg)))
        else:
            runtime.save(path,cfg)

    def test_train(self):
        self.test_protocol()
        launch(run)
        for s in SEEDS:
            verify_warmup(ARMS,s,PREFIX)
            for m in ARMS:
                r=read(f"next/train/{PREFIX}{m}-{s}.json")
                self.assertEqual(len(r["updates"]),r["steps"])
                self.assertEqual(r["engine"],"flash")
                self.assertTrue(r["complete"])
                cost=sum(x["seconds"] for x in r["updates"])
                self.assertEqual(cost,r["evals"][0]["train_seconds"])
                self.assertLessEqual(cost,150.)
                self.assertGreater(cost+r["lookahead"]["seconds"],150.)

    def _check(self,tag):
        x=read(f"next/math/{tag}-512.json")
        self.assertEqual(len(x["rows"]),1024)
        self.assertEqual(x["correct"],sum(r[2] for r in x["rows"]))
        self.assertEqual(x["complete_correct"],sum(r[2]*r[4] for r in x["rows"]))
        self.assertEqual(x["truncated"],sum(1-r[4] for r in x["rows"]))
        self.assertEqual(x["pre_correct"],sum(r[5] for r in x["rows"]))
        self.assertGreaterEqual(x["loose_correct"],x["correct"])
        self.assertGreaterEqual(x["pre_truncated"],x["truncated"])
        for label,r in zip(partition()[0]["test"],x["rows"]):
            self.assertEqual(r[2],int(r[1]==label["label"]))

    def test_teacher(self):
        launch(evaluate,True)
        self._check("teacher")

    def test_students(self):
        launch(evaluate,False)
        for tag in ["initial"]+[f"{PREFIX}{m}-{s}" for s in SEEDS for m in ARMS]:
            self._check(tag)
