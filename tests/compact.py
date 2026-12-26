"""Final preregistered holdout for bitwise-preserving decode scheduling."""
import json
import os
import unittest
from statistics import median

import torch

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.engine_study import run_strict
from opd.fast_decode import _commit
from opd.long_run import SEEDS
from .active import verify
from .decode_probe import init_gpu
from .join import probe
from .trim import compare


FRESH=(1301,1303,1307,1319,1321,1327,1361,1367)


def options():
    mode=read("next/thin_summary.json")["options"]["thin_mode"]
    return {
        "account":dict(active=True,commit=True),
        "grouped":dict(active=True,commit=True,group=True),
        "tinygroup":dict(active=True,commit=True,group=True,thin_mode=mode),
        "tinyaux":dict(active=True,commit=True,thin_mode=mode)
    }


@torch.no_grad()
def accounting():
    init_gpu()
    torch.cuda.manual_seed(174)
    total=0
    for first in (0,159,255):
        pos=torch.randint(80,200,(16,1),device="cuda")
        col=pos.new_tensor([first+157])
        step=pos.new_tensor([first])
        count=torch.randint(0,first+1,(16,),device="cuda")
        token=torch.zeros_like(pos)
        generated=torch.full((16,256),151643,device="cuda")
        live0=torch.rand(16,device="cuda")>.3
        for i in range(min(10,256-first)):
            start=first+i
            l=torch.randn(16,151936,device="cuda",dtype=torch.bfloat16)
            noise=torch.empty_like(l,dtype=torch.float32).exponential_().log_()
            assert torch.equal(l.float()-noise,l-noise)
            val=(l-noise).argmax(1)
            val[:2]=151645
            val[2:5]=151643
            new=val.masked_fill(~live0,151643)
            want_count=count+live0
            want_end=live0&(new!=151645)&(new!=151643)
            want_pos=pos+1
            _commit[(1,)](val,live0,count,token,generated,step,col,pos,
                          256,151643,151645,151643,num_warps=1)
            assert torch.equal(token[:,0],new) and torch.equal(generated[:,start],new)
            assert torch.equal(live0,want_end) and torch.equal(count,want_count)
            assert torch.equal(pos,want_pos) and int(step)==start+1 and int(col)==158+start
            total+=1
    return total


class Compact(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_protocol(self):
        record=dict(options=options(),seeds=FRESH,steps=6,parallel="adapter",reference="flash",
            schedule="minimum median ratio over two nonzero LoRA probes, after three exact checks",
            criteria="all matching, gain >= 5 percent, paired 95 percent lower >= 5 percent",
            decisions="a passing choice is checked again over 3 seeds x 100 full updates")
        path="next/compact_protocol.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),json.loads(json.dumps(record)))
        else:
            runtime.save(path,record)

    def test_screen(self):
        self.test_protocol()
        n=verify(group=True)
        count=accounting()
        self.assertEqual(n,60)
        self.assertEqual(count,21)
        choices=[]
        for label,o in options().items():
            r=probe(4096,"adapter",label=label,**o)
            if all(x["same"] and x["mismatch"]==0 for x in r):
                choices.append((median(x["candidate_s"]/x["baseline_s"] for x in r[1:]),label))
        self.assertTrue(choices)
        v,label=min(choices)
        runtime.save("next/compact_selection.json",dict(choice=label,ratio=v,choices=choices,
                     options=options()[label],offset_cases=n,commit_cases=count))

    def test_wall(self):
        x=read("next/compact_selection.json")
        self.assertEqual(x["options"],options()[x["choice"]])
        launch(compare,None,4096,"flash","compact","adapter",x["options"],FRESH)
        r=read("next/compact_summary.json")
        self.assertEqual(r["pairs"],48)
        self.assertEqual(r["max_rel"],0.)
        all_steps=read("next/compact_pairs.json")
        self.assertEqual({x["seed"] for x in all_steps},set(FRESH))
        self.assertTrue(all(x["compact"]["kl"]==x["flash"]["kl"] for x in all_steps))

    def test_strict(self):
        r=read("next/compact_summary.json")
        if min(r["gain_pct"],r["ci95_pct"][0])<5.:
            self.skipTest("Failed holdout speed criterion")
        opts=dict(r["options"],parallel=r["parallel"])
        launch(run_strict,"compact","flash",None,4096,opts)
        for s in SEEDS:
            v=read(f"next/strict/compact-{s}.json")
            self.assertTrue(v["complete"])
            self.assertEqual(len(v["steps"]),100)
            self.assertTrue(all(x["match"] for x in v["steps"]))
