"""Bounded planned rounds at fixed pairwise probabilities."""
from collections import Counter
import unittest
from opd import runtime,accum_plan as a,moment_coupling as laws,moment_design as proof
from opd import cap_plan as p,cap_worker as w
from opd.analysis import read


class Matched(unittest.TestCase):
    def test_0bounds(self):
        result=proof.audit()
        self.assertLess(result["worst_relative"],1.e-10)
        self.assertEqual(len(result["checks"]),384)
        for seed in sum(p.SEEDS.values(),[]):
            routes=p.routes(seed)
            self.assertEqual(set(Counter(routes).values()),{10})
            for j in range(p.STEPS):
                for cap in (*laws.BASIS,0):
                    cuts=a.cuts(laws.draw(seed,j,cap))
                    self.assertLessEqual(sum(cuts),cap or 1024)
        if (runtime.ROOT/p.MATH).exists():
            self.assertEqual(read(p.MATH),result)
        else:
            runtime.save(p.MATH,result)
        print(result["worst_relative"],[(k,x["miss"],x["p95"]) for k,x in result["plans"].items()])

    def test_0spec(self):
        from opd import cap_trial
        if (runtime.ROOT/p.PROTO).exists():
            self.assertEqual(read(p.PROTO),p.protocol())
        else:
            self.assertFalse(any(p.ROOT.glob("run-*.json")))
            runtime.save(p.PROTO,p.protocol())

    def test_1a(self):
        w.launch("gsm",0)

    def test_1b(self):
        w.launch("math",0)

    def test_1c(self):
        w.launch("gsm",1)

    def test_1d(self):
        w.launch("math",1)

    def test_1e(self):
        w.launch("gsm",2)

    def test_1f(self):
        w.launch("math",2)

    def test_1g(self):
        w.launch("gsm",3)

    def test_1h(self):
        w.launch("math",3)

    def test_2results(self):
        from opd import cap_results as r
        data,detail=r.aggregate()
        self.assertEqual(data["states"],1440)
        self.assertEqual(data["trials"],4320)
        self.assertEqual(data["micro"],17280)
        r.export(data,detail)
        for key,x in data["tasks"].items():
            for arm in p.ARMS[1:]:
                print(key,arm,[(f,z["delta"],z["sign"]["holm"]) for f,z in x["contrast"][arm].items()
                                if f in ("maximum","p95")])
