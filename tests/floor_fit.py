"""Additional matched 100-update fits. The preceding 96-run study stays separate."""
import os
import unittest

from opd import floor_fit as b,runtime
from opd.analysis import read
from opd.distributed import launch
from opd.long_run import evaluate_adapters
from opd.math_run import evaluate
from .length_eval import Sensitivity


class Six(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        path="next/positive_fit_protocol.json"
        if (runtime.ROOT/path).exists():
            self.assertEqual(read(path),b.protocol())
        else:
            for k in b.SEEDS:
                self.assertTrue(all(not (b.ROOT/"train"/(x+".json")).is_file() for x in b.names(k)))
            runtime.save(path,b.protocol())
        self.assertEqual(sum(len(b.names(k)) for k in b.SEEDS),48)

    def train(self,k):
        self.test_0protocol()
        self.assertTrue((b.ROOT/(b.PREFIX[k]+"environment.json")).is_file())
        launch(b.run,k)
        for s in b.SEEDS[k]:
            b.verify(k,s)

    def test_1train_gsm(self):
        self.train("gsm")

    def test_2eval_gsm(self):
        tags=b.names("gsm")
        for end in (256,512):
            launch(evaluate_adapters,tags,"fast",end)
        for x in tags:
            Sensitivity()._check(x)
        self.assertEqual(len(b.group("gsm")["rows"]),24)

    def test_3train_math(self):
        self.train("math")

    def test_4eval_math(self):
        launch(evaluate,False,b.names("math"))
        data=b.snapshot()
        self.assertTrue(data["complete"])
        self.assertEqual(len(data["groups"]["math"]["rows"]),24)
        print({k:v["comparisons"]["posmean"]["sign"] for k,v in data["groups"].items()},flush=True)
        b.export(data)
        runtime.save("next/positive_fit_summary.json",data)
