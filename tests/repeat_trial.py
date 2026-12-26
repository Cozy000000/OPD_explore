"""Fixed-update, matched-schedule follow-up with independent seeds."""
from collections import Counter
import itertools
import os
import unittest

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.long_run import evaluate_adapters
from opd.math_run import evaluate
from opd.math_report import validate_item
from opd.math_tasks import partition
from opd.repeat_trial import METHODS,SEEDS,PREFIX,order,run,tags,protocol,verify
from opd.tail_effect import signs,holm
from .length_eval import Sensitivity


class Matched(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_protocol(self):
        plan=protocol()
        rows=plan["orders"]
        self.assertEqual(len(set(sum(plan["seeds"].values(),[]))),24)
        for row in rows:
            self.assertEqual(sorted(row),sorted(METHODS))
        for col in zip(*rows):
            self.assertEqual(Counter(col),{k:3 for k in METHODS})
        pairs=Counter((x,y) for row in rows for x,y in zip(row,row[1:]))
        self.assertEqual(pairs,{k:3 for k in itertools.permutations(METHODS,2)})
        self.assertAlmostEqual(signs([-1.]*12)["p"],2/4096)
        self.assertAlmostEqual(signs([-1.]*11+[1.])["p"],26/4096)
        self.assertEqual(holm(dict(a=.001,b=.004,c=.004,d=.06)),
                         dict(a=.004,b=.012,c=.012,d=.06))
        path="next/confirm_protocol.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),plan)
        else:
            self.assertFalse(any((runtime.ROOT/"next/train").glob("confirm*.json")))
            for y in (runtime.ROOT/"next/train").glob("*.json"):
                self.assertNotIn(int(y.stem.split("-")[-1]),sum(plan["seeds"].values(),[]))
            runtime.save(path,plan)

    def _train(self,task):
        self.test_protocol()
        launch(run,task)
        key=PREFIX[task]
        self.assertEqual(read(f"next/{key}environment.json")["spec"],protocol())
        for seed in SEEDS[task]:
            verify(task,seed)

    def test_train_gsm(self):
        self._train("gsm")

    def test_train_math(self):
        self._train("math")

    def test_gsm_eval(self):
        self.test_protocol()
        names=tags("gsm")
        for cutoff in (256,512):
            launch(evaluate_adapters,names,"fast",cutoff)
        for tag in names:
            Sensitivity()._check(tag)
            test=read(f"next/test/{tag}-256.json")
            self.assertEqual(test["adapter"],read(f"next/train/{tag}.json")["adapter"])
            self.assertEqual(test["correct"],sum(x[2] for x in test["rows"]))

    def test_math_eval(self):
        self.test_protocol()
        names=tags("math")
        launch(evaluate,False,names)
        labels=[r["label"] for r in partition()[0]["test"]]
        for name in names:
            validate_item(name,read("next/math_protocol.json"),labels)
