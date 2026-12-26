"""Real vLLM call stability and an independently selected atomic tile configuration."""
from itertools import permutations
import unittest

from opd import atomic_plan as p,atomic_worker as w,runtime
from opd.analysis import read


class Replay(unittest.TestCase):
    def test_0math(self):
        import numpy as np
        # 0 + x = x, then x+y and y+x agree. A third nonzero term need not.
        rng=np.random.default_rng(211141)
        x,y=rng.uniform(-1.e5,1.e5,size=(2,262144)).astype(np.float32)
        zero=np.float32(0.)
        self.assertTrue(np.array_equal(((zero+x)+y).view("u4"),((zero+y)+x).view("u4")))
        self.assertEqual({float(((zero+x)+y)+z) for x,y,z in permutations(
                np.array([2**24,-2**24,1],np.float32))},{0.,1.})
        self.assertEqual(len(p.variants()),48)
        self.assertEqual(p.config("shrink"),read("next/shrink_protocol.json")["config"])
        for i in range(3):
            self.assertEqual({p.phase_order(j)[i] for j in range(4)},set(p.MODES))
        self.assertEqual(len(set(p.permutation("gsm",8))),128)
        # A spurious fastest tile with unstable outputs must be excluded in both buckets.
        grid=p.variants()
        def fake(i,m):
            item=p.candidate_data(i,m)
            item["results"]=[dict(index=j,us=[2. if j==-1 else 1.+j/100.]*p.ROUNDS,
                error=.006 if j==1 and i==3 else 0.,changes=int(j==0 and i==5),
                config=grid[j] if j>=0 else item["default"]) for j in item["order"]]
            return item
        scores=p.choose([dict(device=i,shapes=[fake(i,m) for m in p.SHAPES]) for i in range(6)])
        for cell in scores.values():
            self.assertEqual(cell["index"],2)
            self.assertAlmostEqual(cell["ratio"],.51)
        for mode in p.MODES[1:]:
            cfg=p.config(mode,scores)
            for m in (1,8,16,127,128,256,512,2048,8192):
                for table in cfg["2"].values():
                    row=table[min(table,key=lambda h:abs(int(h)-m))]["1024"]["8"]
                    self.assertEqual(row,scores[p.group(m)]["config"] if mode=="selected" else p.default(m,mode))

    def test_0protocol(self):
        q=p.protocol()
        for task,g in q["students"].items():
            for seed,student in g.items():
                self.assertEqual(runtime.digest(runtime.ROOT/student["path"]),student["sha256"])
                self.assertEqual(sorted(q["assignments"][task][seed]),list(range(128)))
        if not (runtime.ROOT/p.PLAN).is_file():
            runtime.save(p.PLAN,q)
        self.assertEqual(read(p.PLAN),q)

    def test_1calibrate(self):
        w.tune()
        for k,r in p.locked().items():
            print(k,r["index"],r["config"],r["ratio"],flush=True)

    def test_2a(self):
        w.launch(0)

    def test_2b(self):
        w.launch(1)

    def test_2c(self):
        w.launch(2)

    def test_2d(self):
        w.launch(3)

    def test_3summary(self):
        from opd import atomic_report as report
        d=report.summary()
        self.assertEqual(d["updates"],1536)
        self.assertEqual(d["benchmarks"],1176)
        report.export(d)
        for r in report.rows(d):
            print(r,flush=True)
