"""Run only the sequential dot product identified by the K-reduction screen."""
import os
import unittest

import torch
from torch.nn.functional import linear
from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.thin import ordered
from .decode_probe import init_gpu
from .window_attention import microbench
from .trim import compare
from .join import probe


def select():
    rows=read("next/ordered.json")
    ok=[(r["us"],r["mode"]) for r in rows if r["mismatch"]==0 and r["us"]<r["reference_us"]]
    return min(ok)[1] if ok else None


class Ordered(unittest.TestCase):
    @torch.no_grad()
    def test_1tune(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        init_gpu()
        torch.cuda.manual_seed(487)
        x=torch.randn(256,16,1024,device="cuda")
        x=(x*torch.empty((256,1,1024),device="cuda").uniform_(-6.,6.).exp2()).bfloat16()
        a=torch.empty_like(x,dtype=torch.float32).normal_(0.,.01).bfloat16()
        gold=torch.stack([linear(t,w) for t,w in zip(x,a)])
        baseline=microbench(lambda:linear(x[0],a[0]))
        rows=[]
        for s in (32,64,128,256):
            for warps in (1,2,4):
                for stages in (2,3,4):
                    if s*stages>640:
                        continue
                    mode=[s,warps,stages]
                    candidate=torch.stack([ordered(t,w,mode) for t,w in zip(x,a)])
                    count=int((candidate!=gold).sum())
                    us=microbench(lambda:ordered(x[0],a[0],mode))
                    rows.append(dict(mode=mode,us=us,mismatch=count,reference_us=baseline))
                    print(mode,count,round(us,3),round(baseline,3),flush=True)
        runtime.save("next/ordered.json",rows)
        self.assertGreater(len(rows),20)

    def test_2probe(self):
        mode=select()
        if not mode:
            self.skipTest("No faster bitwise-compatible dot")
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        rows=probe(4096,None,label="thin",thin_mode=mode)
        self.assertTrue(all(x["same"] and x["mismatch"]==0 for x in rows))

    def test_3wall(self):
        mode=select()
        if not mode:
            self.skipTest("No faster bitwise-compatible dot")
        rows=read("next/thin_probe.json")
        if not all(x["same"] and not x["mismatch"] for x in rows):
            self.skipTest("Incompatible logits")
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(compare,None,4096,"flash","thin",None,{"thin_mode":mode})
        self.assertEqual(read("next/thin_summary.json")["pairs"],36)
