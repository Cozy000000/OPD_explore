"""Post-screen confirmation, comparing the selected exact decoder directly with flash."""
from collections import Counter
import os
import unittest
from opd import direct_trial as b,runtime
from opd.distributed import launch
from opd.analysis import read


class Direct(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0recipe(self):
        from opd.ordered_decode import a800_recipe
        base,kernels=a800_recipe()
        self.assertEqual(base,b.plan()["decoder"])
        self.assertEqual(kernels,b.plan()["options"])
        base.clear()
        kernels["linear"].clear()
        self.assertEqual(a800_recipe(),(b.plan()["decoder"],b.plan()["options"]))

    def test_0spec(self):
        spec=b.plan()
        self.assertTrue(spec["options"])
        seeds=sum(spec["tasks"].values(),[])
        self.assertEqual(len(set(seeds)),12)
        for j in range(b.STEPS):
            self.assertEqual(Counter(tuple(b.order(j,i)) for i in range(6)),Counter(b.ORDERS))
        for key in ("confirm","positive_fit","service","accumulation"):
            record=read(f"next/{key}_protocol.json")
            pre=record.get("seeds",[])
            if isinstance(pre,dict):
                pre=sum(pre.values(),[])
            self.assertFalse(set(seeds)&set(pre))
        for task in b.TASKS:
            self.assertTrue(read("next/order_timing.json")[task]["passes"])
            for seed in b.TASKS[task]:
                self.assertFalse(any((b.ROOT/"train").glob(f"*-{seed}.json")))
        path=b.PREFIX+"protocol.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(spec,read(path))
        else:
            for task in b.TASKS:
                self.assertFalse(any(b.ROOT.glob("direct_"+task+"_*.json")))
            runtime.save(path,spec)

    def _go(self,k):
        self.test_0spec()
        launch(b.run,k)
        x=b.results(k)
        self.assertEqual(x["identical"],600)
        print(k,{j:x[j] for j in ("full","short","joint","gradient")},flush=True)

    def test_1gsm(self):
        self._go("gsm")

    def test_2math(self):
        self._go("math")
        d=b.snapshot()
        self.assertTrue(d["complete"])
        runtime.save(b.PREFIX+"summary.json",d)
