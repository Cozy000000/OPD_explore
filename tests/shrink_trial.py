"""Pre-specified evaluation of a selective reduction change. Never edit vLLM."""
from collections import Counter
import os
from pathlib import Path
import unittest

from opd import runtime,shrink_trial as s
from opd.analysis import read


class Stability(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        p=s.spec()
        for teams in zip(*p["phases"]):
            self.assertEqual(set(teams),set(s.MODES))
        for phase in p["phases"]:
            self.assertEqual(set(phase),set(s.MODES))
        for slot in zip(*p["orders"]):
            self.assertEqual(set(slot),set(s.ARMS))
        for k,adapters in p["students"].items():
            self.assertEqual(len(adapters),12)
            self.assertEqual(Counter(j%3 for j in range(len(adapters))),{0:4,1:4,2:4})
            for record in adapters.values():
                self.assertEqual(runtime.digest(runtime.ROOT/record["path"]),record["sha256"])
        for f,data in [(s.CONFIG,s.config()),(s.SPEC,p)]:
            if (runtime.ROOT/f).is_file():
                self.assertEqual(read(f),data)
            else:
                runtime.save(f,data)
        for m in (1,2,4,8,16,63,64,127,128,256,512,2048,8192):
            for table in s.config()["2"].values():
                v=table[min(table,key=lambda x:abs(int(x)-m))]["1024"]["8"]
                self.assertEqual(v["split_k"],1)
                self.assertEqual(v["block_k"],256 if m<128 else 32)
        for mode in s.MODES:
            env=s.service.environment(0,mode)
            self.assertEqual(env["VLLM_BATCH_INVARIANT"],str(int(mode=="invariant")))
            self.assertEqual("VLLM_TUNED_CONFIG_FOLDER" in env,mode=="shrink")
            self.assertTrue(Path(env["HOME"]).is_relative_to(runtime.ROOT))

    def test_0calculations(self):
        import torch
        from opd.models import Trajectory
        from opd import shrink_report as report
        import numpy as np
        p=torch.tensor([2,3,1,2])
        r=torch.tensor([5,3,2,1])
        ids=torch.arange(32,dtype=torch.int64).view(4,8)
        full=Trajectory(ids,p,r,torch.tensor([False,True,True,True])).pack()
        h=3
        short=Trajectory(ids.clone(),p,r.clamp_max(h),torch.tensor([False,True,True,True])).pack()
        self.assertEqual(s.signature(short,h),s.signature(full,h))
        short[0,5+2]+=9
        short[1,2]=0
        short[2,1]=1
        short[3,3+7]+=3
        bad=s.compare_prefix(short,full,h)
        a,b=s.signature(short,h),s.signature(full,h)
        self.assertEqual([f["index"] for f in bad],[0,1,2])
        self.assertEqual([i for i in range(4) if a[i]!=b[i]],[0,1,2])
        def sample(i):
            def step(sec):
                return dict(seconds=sec,tokens=4096,digest={"256":["1"*64]*32},ids=["2"*64]*2,
                        state="3"*64,kl=.2,call=sec*.95,load=sec*.004)
            return dict(steps=dict(full_a=step(1.),full_b=step(1.)),
                seed=i//4,comparisons={k:dict(rows=[[],[]],grad=dict(rel_l2=0.)) for k in s.ARMS[1:]})
        examples=[sample(i) for i in range(48)]
        examples[5]["steps"]["full_b"]["ids"][0]="4"*64
        examples[5]["comparisons"]["full_b"]["rows"][0].append({"first":4})
        total=report.pool(examples)
        self.assertEqual(total.shape,(12,2))
        totals=dict(standard=total,shrink=total*[1.,.8],invariant=total*[1.,1.25])
        draws=np.random.default_rng(1).integers(12,size=(501,12))
        d=report.describe(examples,examples,totals,"shrink",draws)
        self.assertEqual(d["exact"],47)
        self.assertEqual(d["full_miss"],1)
        self.assertEqual(d["full_pairs"],1536)
        self.assertEqual(d["short_pairs"],3072)
        self.assertAlmostEqual(d["rate"]["gain_pct"],25.)
        self.assertAlmostEqual(d["vs_invariant"]["gain_pct"],56.25)
        self.assertEqual(set(report.rows({"tasks":{"gsm":{"shrink":d}}})[0]),set(report.FIELDS))

    def _round(self,j):
        self.test_0protocol()
        s.launch(j)
        for i,pair in enumerate(s.PAIRS):
            mode=s.MODES[(i+j)%3]
            self.assertEqual(len(read(f"next/shrink_{pair}_{mode}.json")),32)

    def test_1a(self):
        self._round(0)

    def test_1b(self):
        self._round(1)

    def test_1c(self):
        self._round(2)

    def test_2summary(self):
        from opd.shrink_report import summary,export
        d=summary()
        self.assertEqual(d["updates"],1152)
        self.assertEqual(d["blocks"],96)
        export(d)
        for k,x in d["tasks"].items():
            for m,a in x.items():
                print(k,m,a["full_miss"],a["short_miss"],a["rate"],flush=True)
