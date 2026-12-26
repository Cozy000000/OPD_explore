"""Drop dead sequences from the varlen attention reads without touching live queries."""
import os
from statistics import median
import unittest

import torch

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.window_attention import offsets,ActiveOffsets,attention
from .join import probe
from .trim import compare
from .decode_probe import init_gpu


def parent():
    candidates=[(0.,"base",None,{})]
    for name in ("parallel","thin"):
        if (runtime.ROOT/f"next/{name}_summary.json").is_file():
            x=read(f"next/{name}_summary.json")
            candidates.append((x["gain_pct"],name,x.get("parallel"),x.get("options",{})))
    _,name,branch,opts=max(candidates)
    return name,branch,dict(active=True,**opts)


@torch.no_grad()
def verify(group=False):
    init_gpu()
    torch.cuda.manual_seed(15)
    n=0
    for b,t in ((16,464),(8,720),(32,480)):
        active=ActiveOffsets(b,t,"cuda",group=group)
        q=torch.randn((b,8,2,128),device="cuda",dtype=torch.bfloat16)
        k,v=[torch.randn((b,8,t,128),device="cuda",dtype=q.dtype) for _ in range(2)]
        for last in (0,64,124,t-1):
            for rows in (0,1,b//4,b//2,b):
                mask=torch.randperm(b,device="cuda")<rows
                p=last-torch.randint(0,min(128,last+1),(b,1),device="cuda")
                col=p.new_tensor([last])
                original=offsets(b,t,p,col)
                alt=active(p,col,mask)
                if group:
                    # Every row still occupies its original sixteen queries.
                    assert torch.equal(original[0][::8],alt[0][::8])
                    assert torch.equal(original[0][:-1].reshape(b,8)[mask],
                                       alt[0][:-1].reshape(b,8)[mask])
                    assert (alt[0].diff().reshape(b,8)[~mask,:7]==0).all()
                    assert (alt[0].diff().reshape(b,8)[~mask,7]==16).all()
                else:
                    assert torch.equal(original[0],alt[0])
                assert torch.equal(original[1][:-1].reshape(b,8)[mask],alt[1][:-1].reshape(b,8)[mask])
                assert torch.equal(original[2].reshape(b,8)[mask],alt[2].reshape(b,8)[mask])
                assert torch.all(alt[2].reshape(b,8)[~mask]==1)
                assert alt[1][-1]==b*8*t
                def run(o):
                    return attention("flash",q,k,v,p,col,o)
                ref=run(original)
                out=run(alt)
                assert torch.isfinite(out).all() and torch.equal(out[mask],ref[mask])
                n+=1
    return n


class Cache(unittest.TestCase):
    def test_probe(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        count=verify()
        self.assertEqual(count,60)
        name,parallel,opts=parent()
        rows=probe(4096,parallel,label="active",**opts)
        runtime.save("next/active_selection.json",dict(cases=count,parent=name,options=opts,
                     parallel=parallel,median_ratio=median(r["candidate_s"]/r["baseline_s"] for r in rows)))
        self.assertTrue(all(s["same"] and not s["mismatch"] for s in rows))

    def test_wall(self):
        rows=read("next/active_probe.json")
        opts=read("next/active_selection.json")
        if not all(r["same"] and r["mismatch"]==0 for r in rows):
            self.skipTest("Live attention did not preserve logits")
        if opts["median_ratio"]>=1.:
            self.skipTest("No improvement in calibration")
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(compare,None,4096,"flash","active",opts["parallel"],opts["options"])
        self.assertEqual(read("next/active_summary.json")["pairs"],36)
