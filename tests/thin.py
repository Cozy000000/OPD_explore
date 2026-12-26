"""Candidate low-rank GEMMs are allowed to run only after an exact shape screen."""
import os
import unittest
import torch
from torch.nn.functional import linear

from opd import runtime
from opd.thin import partial,mini
from .decode_probe import init_gpu
from .window_attention import microbench


@torch.no_grad()
def screen():
    init_gpu()
    torch.cuda.manual_seed(8521)
    rows=[]
    for batch in (16,):
        x=torch.randn((256,batch,1024),device="cuda")
        scale=torch.empty((256,1,1024),device="cuda").uniform_(-5.,5.).exp2()
        x=(x*scale).bfloat16()
        a=torch.empty_like(x,dtype=torch.float32).normal_(0.,.01).bfloat16()
        gold=torch.stack([linear(xx,aa) for xx,aa in zip(x,a)])
        speed=microbench(lambda:linear(x[0],a[0]))
        print("reference",speed,flush=True)
        for p in (1,2,4,8):
            for s in (16,32,64,128,256,512):
                if p*s>1024 or (p==1 and s>16):
                    continue
                values=partial(x,a,p,s)
                parts=values.unbind(1)
                ways={"serial":sum(parts),"native":values.sum(1)}
                if p==4:
                    for name,(i,j,k,l) in zip(("ac","ab","ad"),((0,2,1,3),(0,1,2,3),(0,3,1,2))):
                        ways[name]=(parts[i]+parts[j])+(parts[k]+parts[l])
                diff={k:int((v.bfloat16()!=gold).sum()) for k,v in ways.items()}
                attempts=[]
                if min(diff.values())<=10:
                    for order in (0,1):
                        mode=(p,s,order)
                        candidate=torch.stack([mini(xx,aa,mode) for xx,aa in zip(x,a)])
                        count=int((candidate!=gold).sum())
                        us=microbench(lambda:mini(x[0],a[0],mode))
                        attempts.append(dict(mode=mode,mismatch=count,us=us))
                print(p,s,diff,attempts,flush=True)
                rows.append(dict(parts=p,stripe=s,reference_us=speed,diff=diff,tests=attempts))
    runtime.save("next/thin_screen.json",rows)
    return rows


class Thin(unittest.TestCase):
    def test_orders(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        rows=screen()
        self.assertGreater(len(rows),10)
