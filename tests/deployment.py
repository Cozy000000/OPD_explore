"""Full response, equal elapsed time, all models compared from separate restarts."""
from collections import Counter
import os
import unittest

from opd import deployment as d, runtime
from opd.analysis import read
from opd.distributed import launch
from opd.long_run import evaluate_adapters
from opd.math_run import evaluate
from .length_eval import Sensitivity


class Restart(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        p=d.protocol()
        latest=read("next/direct_protocol.json")
        self.assertEqual((latest["decoder"],latest["options"]),(p["config"],p["kernels"]))
        reserved=set(sum(p["seeds"].values(),[]))
        self.assertEqual(len(reserved),24)
        self.assertFalse(reserved.intersection(sum(latest["tasks"].values(),[])))
        for task,seeds in d.SEEDS.items():
            items=d.schedule(task)
            self.assertEqual(len(set(items)),24)
            self.assertEqual({x[0] for x in items},set(seeds))
            self.assertEqual(Counter(k for _,k in items[::2]),dict(flash=6,ordered=6))
            for (i,k),(j,h) in zip(items[::2],items[1::2]):
                self.assertEqual(i,j)
                self.assertNotEqual(k,h)
        if (runtime.ROOT/d.PROTO).exists():
            self.assertEqual(read(d.PROTO),p)
        else:
            for old in (d.ROOT/"train").glob("*.json"):
                self.assertNotIn(int(old.stem.split("-")[-1]),reserved)
            runtime.save(d.PROTO,p)

    def test_0guards(self):
        row=dict(seed=1,tokens=17,kl=.83,state_sha256="abc",gpus=[dict(ids_sha256="a"),dict(ids_sha256="b")])
        a=dict(initial={},seed=0,bank=["a","b"],task="gsm",updates=[row])
        b=dict(a,updates=[dict(row),row])
        self.assertEqual(d.compare(a,b),1)
        for key in ("state_sha256","tokens","kl","seed"):
            with self.assertRaises(ValueError):
                d.compare(a,dict(b,updates=[dict(row,**{key:"x"})]))
        with self.assertRaises(AssertionError):
            d.compare(a,dict(b,bank=["x","b"]))

    def _train(self,task,part):
        self.test_0protocol()
        items=d.schedule(task)
        for i in range(part*6,(part+1)*6):
            seed,arm=items[i]
            if not d.done(task,arm,seed):
                launch(d.run,task,arm,seed)
            self.assertTrue(d.done(task,arm,seed))
            if i%2:
                rows=[read(d.file(task,k,seed)) for k in d.ARMS]
                n=d.compare(*rows)
                print(task,seed,"overlap",n,"steps",[r["steps"] for r in rows],flush=True)

    def test_1gsm_a(self):
        self._train("gsm",0)

    def test_1gsm_b(self):
        self._train("gsm",1)

    def test_1gsm_c(self):
        self._train("gsm",2)

    def test_1gsm_d(self):
        self._train("gsm",3)

    def test_2gsm_eval(self):
        names=[d.tag("gsm",k,s) for s,k in d.schedule("gsm")]
        for n in (256,512):
            launch(evaluate_adapters,names,"fast",n)
        for name in names:
            Sensitivity()._check(name)
        from opd.deployment_report import group
        print(group("gsm")["speed"],flush=True)

    def test_3math_a(self):
        self._train("math",0)

    def test_3math_b(self):
        self._train("math",1)

    def test_3math_c(self):
        self._train("math",2)

    def test_3math_d(self):
        self._train("math",3)

    def test_4math_eval(self):
        names=[d.tag("math",k,s) for s,k in d.schedule("math")]
        launch(evaluate,False,names)
        from opd.deployment_report import group
        print(group("math")["speed"],flush=True)

    def test_5summary(self):
        from opd.deployment_report import snapshot,export
        x=snapshot()
        self.assertTrue(x["complete"])
        for task,v in x["tasks"].items():
            self.assertEqual(len(v["rows"]),24)
            self.assertGreater(v["common"],0)
            print(task,v["speed"],v["sign"],v["accuracy"],flush=True)
        export(x)
