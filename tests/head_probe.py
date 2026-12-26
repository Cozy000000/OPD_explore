"""Trace-linked NCCL and head-only benchmark for the exact-coordinate results."""
from collections import Counter
import os
import unittest

from opd import runtime,head_probe as p
from opd.analysis import read


class Heads(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        for arm in p.ARMS:
            self.assertEqual(Counter(p.order(i).index(arm) for i in range(10)),{j:2 for j in range(5)})
        for i,group in enumerate(p.PAIRS):
            self.assertEqual(set(p.rounds(j)[i] for j in range(3)),set(p.RANKS))
        for r in p.RANKS:
            for n in p.SIZES:
                hidden=p.sizes(n,r,"teacher_hidden")
                coded=p.sizes(n,r,"coded32")
                self.assertEqual(min(hidden[0],sum(coded[:2])),p.h.cost(n,p.D,p.T,p.V,r,kl=True))
                self.assertEqual(p.sizes(n,r,"coded16")[2],2*sum(coded[:2])+2)
                self.assertLess(p.sizes(n,r,"coded32")[2],p.sizes(n,r,"plain32")[2])
        spec=p.protocol()
        if (runtime.ROOT/p.PROTO).is_file():
            self.assertEqual(spec,read(p.PROTO))
        else:
            self.assertFalse(any(p.ROOT.glob("headprobe_??.json")))
            runtime.save(p.PROTO,spec)

    def test_1six(self):
        self.test_0protocol()
        p.launch()
        for group in p.PAIRS:
            self.assertTrue(read("next/headprobe_"+group+".json")["complete"])

    def test_2summary(self):
        from opd import head_results as z
        d=z.summary()
        self.assertEqual(d["cases"],72)
        self.assertEqual(d["link"],10800)
        self.assertEqual(d["head"],3600)
        z.export(d)
        print("worst",d["worst"],flush=True)
        for row in d["rows"]:
            if row["n"]==8192:
                print(row,flush=True)
