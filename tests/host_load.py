"""Six GPUs, three disjoint two-rank groups. Run after all other GPU jobs have stopped."""
import os
import unittest
from collections import Counter
from itertools import product
from opd import host_load as h,runtime
from opd.analysis import read


class Overlap(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        for j,i in product(range(6),repeat=2):
            seq=h.schedule(j,i)
            self.assertEqual(sorted(len(x) for x,y in seq),[1,1,1,3])
            self.assertEqual(Counter(i for x,_ in seq for i in x),{0:2,1:2,2:2})
            self.assertTrue(all(set(a)==set(h.ARMS) for x,a in seq))
            for x,a in seq:
                if len(x)==1:
                    self.assertNotEqual(a,next(b for v,b in seq if len(v)==3))
        for indices in ([(j,i) for i in range(6)] for j in range(6)):
            seq=[h.schedule(*x) for x in indices]
            self.assertEqual(sum(len(a[0][0])==3 for a in seq),3)
            self.assertEqual(sum(next(b[0]=="flash" for v,b in a if len(v)==3) for a in seq),3)
            self.assertEqual(Counter(next(v[0] for v,_ in a if len(v)==1) for a in seq),{0:2,1:2,2:2})
        for i in range(6):
            self.assertEqual(sum(next(b[0]=="flash" for v,b in h.schedule(j,i) if len(v)==3)
                                 for j in range(6)),3)
        def interval(a,b,d):
            return {"bracket_ns":[a*1.e9,b*1.e9],"seconds":d}
        self.assertAlmostEqual(h.overlap([interval(1,4,3),interval(1,4,2.8),interval(.5,3,2.5)]),.72)
        self.assertEqual(h.overlap([interval(0,1,1),interval(1,2,1)]),0.)
        p=h.protocol()
        if (runtime.ROOT/h.PROTO).exists():
            self.assertEqual(read(h.PROTO),p)
        else:
            self.assertFalse(any(h.ROOT.glob("host_*_??.json")))
            runtime.save(h.PROTO,p)

    def _go(self,task):
        self.test_0protocol()
        h.launch(task)
        v=h.group(task)
        self.assertEqual(v["updates"],432)
        print(task,v,flush=True)

    def test_1gsm(self):
        self._go("gsm")

    def test_2math(self):
        self._go("math")

    def test_3summary(self):
        s=h.summary()
        self.assertEqual(sum(v["updates"] for v in s.values()),864)
        runtime.save("next/host_load_summary.json",s)
