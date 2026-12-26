"""Exploratory, independently evolving MATH students with an extended training horizon."""
import os
from collections import Counter
import torch
import unittest

from opd import long_math as m,runtime
from opd.distributed import launch
from opd.analysis import read


class Long(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        spec=m.design()
        self.assertEqual(len(set(spec["seeds"])),12)
        for slot in zip(*spec["orders"]):
            self.assertEqual(Counter(slot),dict.fromkeys(m.METHODS,4))
        self.assertEqual(len({tuple(z) for z in spec["orders"]}),6)
        self.assertEqual(len(spec["primary"]),2)
        for fn,field in [("deployment","seeds"),("direct","tasks"),("confirm","seeds")]:
            used=read(f"next/{fn}_protocol.json")[field]
            self.assertFalse(set(m.SEEDS).intersection(sum(used.values(),[])))
        if (runtime.ROOT/m.PROTO).exists():
            self.assertEqual(spec,read(m.PROTO))
        else:
            for old in (m.ROOT/"train").glob("*.json"):
                self.assertNotIn(int(old.stem.split("-")[-1]),m.SEEDS)
            runtime.save(m.PROTO,spec)

    def test_0weights(self):
        law=m.rescale.law(m.HORIZON)
        for seq in ([3,7,4,99],[525,530,734,768,769,1024],[1024]*32,[1,531,1011],[542,542,820]):
            pos=torch.cat([torch.arange(n) for n in seq])
            weighted=torch.zeros(len(pos),dtype=torch.float64)
            acc=0.
            for k,p in law:
                u=acc+p*.5
                acc+=p
                for method in ("unitmean","l2"):
                    policy=m.Policy(method,2,0,None,m.HORIZON,u)
                    self.assertEqual(policy.target,k)
                    self.assertEqual(policy.cuts,(k,) if k<m.HORIZON else ())
                    if k<m.HORIZON:
                        self.assertTrue(policy.visit(k,None,None))
                visible=pos<k
                z=m.rescale.weights(pos[visible],visible.sum(),k,m.HORIZON)
                self.assertAlmostEqual(float(z.sum()),1.,places=13)
                weighted[visible]+=p*z
            torch.testing.assert_close(weighted,torch.full_like(weighted,1./len(pos)),rtol=1.e-11,atol=1.e-13)
        for seed in m.SEEDS:
            for j in range(180):
                a,b=[m.Policy(k,m.draw_id(seed,j),0,None,m.HORIZON,None) for k in ("l2","unitmean")]
                self.assertEqual((a.target,a.u),(b.target,b.u))

    def _part(self,j):
        self.test_0protocol()
        if not all((runtime.ROOT/m.train_path(k,s)).is_file() and read(m.train_path(k,s)).get("complete")
                   for s in m.SEEDS[j*2:j*2+2] for k in m.METHODS) or not (m.ROOT/f"longmath_{j}_environment.json").is_file():
            launch(m.train,j)
        for s in m.SEEDS[j*2:j*2+2]:
            m.verify(s)

    def test_1a(self):
        self._part(0)

    def test_1b(self):
        self._part(1)

    def test_1c(self):
        self._part(2)

    def test_1d(self):
        self._part(3)

    def test_1e(self):
        self._part(4)

    def test_1f(self):
        self._part(5)

    def test_2teacher(self):
        launch(m.evaluate,True)

    def test_3student(self):
        launch(m.evaluate,False)

    def test_4summary(self):
        from opd.long_math_report import snapshot,export
        x=snapshot()
        self.assertTrue(x["complete"])
        self.assertEqual(len(x["rows"]),36)
        export(x)
        print(x["methods"],x["tests"],flush=True)
