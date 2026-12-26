"""The 256/512/1024 experiment. Original graph size fixed across all comparisons."""
from collections import Counter
import os
import unittest

import numpy as np
import torch

from opd import runtime
from opd.analysis import read
from opd import rescale as r
from opd.regret import Law,point
from opd.distributed import launch
from opd.coverage_reference import balanced_positions


class Nested(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0design(self):
        path="next/rescale_protocol.json"
        self.assertTrue(set(r.LIMITS)=={256,512,1024})
        for col in zip(*(r.order(j) for j in range(6))):
            self.assertEqual(Counter(col),{k:1 for k in r.LABELS})
        for seed in r.SEEDS:
            self.assertEqual(sorted(int(x*6) for x in r.slots(seed)),list(range(6)))
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),r.protocol())
        else:
            self.assertFalse(any((r.ROOT/f"rescale_{k}.json").exists() for k in r.TASKS))
            runtime.save(path,r.protocol())

    def test_1weights(self):
        self.test_0design()
        rng=np.random.default_rng(20261225)
        worst=dict(projection=0.,mean=0.,mass=0.,cap=0.,base=0.)
        total=0
        for k in r.LIMITS:
            t=Law(*map(tuple,zip(*r.law(k))),4.)
            self.assertAlmostEqual(sum(h*p for h,p in r.law(k)),k/4*sum(j**-.5 for j in range(1,5)))
            cases=[[j]*32 for h in t.cuts for j in [h-1,h,min(h+1,k)]]
            cases+=[[1]*31+[k],[1,k],[1]]
            cases+=rng.integers(1,k+1,size=(144,32)).tolist()
            cases+=rng.integers(t.cuts[0],k+1,size=(64,32)).tolist()
            for lens in cases:
                N=sum(lens)
                ref=point(t,lens,t.lo)
                pos=torch.arange(k).expand(len(lens),-1)
                live=pos<torch.tensor(lens)[:,None]
                avg=torch.zeros_like(pos,dtype=torch.float64)
                p=0.
                for i,(h,prob) in enumerate(r.law(k)):
                    probe=r.Scheduled("l2",777,0,None,k,p+.5*prob)
                    self.assertEqual(probe.target,h)
                    p+=prob
                    valid=live & (pos<h)
                    j=pos[valid]
                    values=r.weights(j,valid.sum(),h,k)
                    group=torch.bucketize(j,torch.tensor(t.cuts[:-1]),right=True)
                    self.assertGreaterEqual(values.min(),0.)
                    worst["projection"]=max(worst["projection"],float((values-torch.tensor(ref[i])[group]).abs().max()*N))
                    worst["mass"]=max(worst["mass"],abs(float(values.sum())-1.))
                    worst["cap"]=max(worst["cap"],float(N*values.max()-4.))
                    if k==256:
                        old=balanced_positions(j,valid.sum(),h)
                        worst["base"]=max(worst["base"],float(N*(values-old).abs().max()))
                    avg[valid]+=prob*values
                worst["mean"]=max(worst["mean"],float((avg*N-live.double()).abs().max()))
                total+=1
        print(total,worst,flush=True)
        self.assertLess(max(worst.values()),5e-10)
        runtime.save("next/rescale_weights.json",dict(cases=total,branches=4*total,worst=worst))

    def test_2matched(self):
        self.test_0design()
        from opd.rescale_report import summary
        self.assertEqual(read("next/rescale_weights.json")["cases"],669)
        for task in r.TASKS:
            launch(r.worker,task)
        data=summary()
        print({k:v["change"] for k,v in data.items()},flush=True)
        runtime.save("next/rescale_summary.json",data)
