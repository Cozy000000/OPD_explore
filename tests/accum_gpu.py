"""Conditionally unbiased microbatch estimator, 100 actual updates per fresh fit."""
from collections import Counter
import unittest
from opd import accum_plan as p,accum_worker as w,runtime
from opd.analysis import read


class Windows(unittest.TestCase):
    def test_0coupling(self):
        from opd.online import Frontier
        draws=set()
        for key,seeds in p.SEEDS.items():
            self.assertEqual([Counter(p.order(i)[0] for i in range(k,12,3)) for k in range(3)],
                          [Counter({a:2 for a in p.ARMS})]*3)
            for seed in seeds:
                for j in range(p.STEPS):
                    iid,strat=[p.choices(seed,j,a) for a in p.ARMS]
                    for u in (iid,strat):
                        self.assertEqual(p.cuts(u),[Frontier("l2",seed,0,u=x).target for x in u])
                    self.assertIn(sum(p.cuts(strat)),(712,713))
                    self.assertEqual(sorted(int(4*x) for x in strat),[0,1,2,3])
                    for x,y in zip(iid,strat):
                        self.assertLess(abs(x-(4*y-int(4*y))),1.e-14)
                    draws.update(100000*seed+8*j+i for i in range(8))
        self.assertEqual(len(draws),19200)

    def test_0protocol(self):
        from opd import accum_trial
        self.assertTrue(read("next/accumulation_summary.json")["complete"])
        if (runtime.ROOT/p.PROTO).exists():
            self.assertEqual(p.protocol(),read(p.PROTO))
        else:
            self.assertFalse(any(p.ROOT.glob("train/*.json")))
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

    def test_2gsm(self):
        w.launch("gsm",4)

    def test_3math(self):
        w.launch("math",4)

    def test_4results(self):
        from opd import accum_results as a
        result,steps=a.aggregate()
        self.assertEqual(result["runs"],48)
        self.assertEqual(result["updates"],4800)
        self.assertEqual(result["micro"],19200)
        self.assertEqual(result["answers"],24*(1319+1024))
        a.export(result,steps)
        for task,x in result["tasks"].items():
            print(task,[(k,r["delta"],r.get("sign",{}).get("holm")) for k,r in x["contrast"].items()
                    if k in ("cv","p95","mean","accuracy","nll")],flush=True)
