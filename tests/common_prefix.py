"""Use exactly the same observed positions in the two sources of fixed prefixes."""
import os
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from opd import common_prefix as c,runtime
from opd.analysis import read
from opd.distributed import launch


class Controls(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        n=torch.tensor([2,128,256,257,400,512,381,450])
        lim=torch.tensor([1,128,200,257,388,257,256,430])
        z=torch.randn(int(n.sum()),generator=torch.Generator().manual_seed(411))
        out=c.extract(z,SimpleNamespace(response=n),lim)
        for v,col,l in zip(out,z.split(n.tolist()),lim,strict=True):
            self.assertAlmostEqual(v[0],col[256:l].double().sum(),places=8)
            self.assertAlmostEqual(v[1],col[256:].double().sum(),places=8)
        weights=np.arange(1.,21.)
        s=np.zeros((20,12,2))
        s[:,:,1]=weights[:,None]
        a=c.aggregate(weights,[s,-.2*s])
        self.assertAlmostEqual(a["contrasts"]["difference"]["delta"],-1.2)
        np.testing.assert_allclose(a["contrasts"]["difference"]["ci95"],[-1.2,-1.2])
        for k in c.e.TASKS:
            cuts=c.support(k)
            print(k,"common questions",sum(x>256 for x in cuts),"positions",
                  sum(max(x-256,0) for x in cuts),flush=True)
            self.assertGreater(sum(x>256 for x in cuts),0)
        spec=c.protocol()
        path=c.FILE+"protocol.json"
        if (runtime.ROOT/path).exists():
            self.assertEqual(read(path),spec)
        else:
            self.assertFalse(any(c.ROOT.glob("common_prefix_*.json")))
            runtime.save(path,spec)

    def _go(self,task,src):
        self.assertEqual(read(c.FILE+"protocol.json"),c.protocol())
        launch(c.run,task,src)
        count,a,err=c.verify(task,src)
        self.assertEqual(a.shape,(len(count),12,2))
        print(task,src,len(count),int(count.sum()),"agreement",err,flush=True)

    def test_1gsm_initial(self):
        self._go("gsm","initial")

    def test_2gsm_teacher(self):
        self._go("gsm","teacher")

    def test_3math_initial(self):
        self._go("math","initial")

    def test_4math_teacher(self):
        self._go("math","teacher")

    def test_5summary(self):
        c.save()
        for k,r in c.snapshot().items():
            print(k,r["questions"],r["tokens"],{s:(x["delta"],x["ci95"]) for s,x in
                      r["contrasts"].items()},flush=True)
