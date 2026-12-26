"""Lossless short-cache candidates. Record failures as well as successes."""
import os
import time
import unittest
from statistics import mean

import torch

from opd import runtime
from opd.analysis import read,effect,resamples
from opd.distributed import launch
from opd.long_run import checksum_state
from opd.measure import deviation
from opd.models import Questions,load_model
from opd.online import Online
from opd.online_run import draw_id
from opd.trim import TrimSampler
from opd.fast_decode import FastSampler
from .decode_probe import init_gpu
from .fast_decode import Fast,Logits


class TrimLogits(Logits,TrimSampler):
    pass


@torch.no_grad()
def probe():
    init_gpu()
    q=Questions()
    model=load_model(runtime.STUDENT,True)
    samplers={0:Fast(model,16,q.max_prompt)}
    samplers.update({s:TrimLogits(model,16,q.max_prompt,tile=s) for s in (128,64,32)})
    for x in samplers.values():
        x.logits=torch.empty((16,len(model.lm_head.weight)),device="cuda",dtype=model.dtype)
        x.capture()
    data=[]
    for seed in (19,29,41):
        if seed==29:
            torch.cuda.manual_seed(90013)
            for layer in model.model.layers:
                for a in (layer.self_attn.q_proj,layer.self_attn.v_proj):
                    a.b.normal_(0.,.005)
        inputs=q.batch(q.order(seed,16))
        results={}
        baseline=None
        for tile,g in samplers.items():
            torch.cuda.synchronize()
            start=time.perf_counter()
            packet=g.generate(*inputs,seed).pack()
            torch.cuda.synchronize()
            ms=(time.perf_counter()-start)*1.e3
            if tile==0:
                baseline=packet
            results[tile]=dict(ms=ms,same=bool(torch.equal(packet,baseline)))
        for g in samplers.values():
            g.limit=1
            g.generate(*inputs,seed)
            g.limit=256
        a=samplers[0]
        differences=[]
        for j in range(1,256):
            alive=a.alive.clone()
            token=a.token.clone()
            for g in samplers.values():
                g.token.copy_(token)
                g.alive.copy_(alive)
                g.replay(inputs[0].shape[1],j)
            diff=[((g.logits!=a.logits)&alive[:,None]).sum() for g in samplers.values()]
            differences.append(torch.stack([alive.sum()]+diff))
        diff=torch.stack(differences).cpu()
        for k,x in enumerate(results.values()):
            x.update(mismatches=int(diff[:,k+1].sum()),active_positions=int(diff[:,0].sum()))
        print("trim",seed,results,flush=True)
        data.append(results)
    runtime.save("next/trim.json",data)


def selection():
    rows=read("next/trim.json")
    valid=[int(k) for k in rows[0] if int(k) and
           all(r[k]["same"] and r[k]["mismatches"]==0 for r in rows)]
    if valid:
        return min(valid,key=lambda v:mean(x[str(v)]["ms"] for x in rows))
    return None


def compare(rank,tile,join=4096,engine="fast",label="trim",parallel=None,options=None,
            seeds=(601,607,613,617,631,641)):
    torch.use_deterministic_algorithms(True)
    t=Online(rank,engine,"packed")
    a=t.sampler
    b=(TrimSampler(t.student,16,t.data.max_prompt,tile=tile,join_width=join) if tile else
       FastSampler(t.student,16,t.data.max_prompt,engine=engine,join_width=join,parallel=parallel,
                   **(options or {})))
    b.capture()
    for j,g in enumerate((a,b)):
        t.update("full",t.data.heldout[j*32:j*32+32],33002+2*j,graph=g)
    results=[]
    for i,seed in enumerate(seeds):
        t.reset(seed)
        prompts=t.data.order(seed,6*32)
        for j in range(6):
            state=t.snapshot()
            row=dict(seed=seed,group=j,tile=tile,order=[engine,label][::(1 if (i+j)%2==0 else -1)])
            for idx,name in enumerate(row["order"]):
                if idx:
                    t.restore(state)
                rec,packet=t.update("full",prompts[j*32:j*32+32],draw_id(seed,j),
                                    graph=a if name==engine else b)
                g=torch.cat([p.grad.flatten() for p in t.params])
                rec['state_sha256']=checksum_state(t)
                if not idx:
                    base,ids=g,packet
                else:
                    row["grad"]=deviation(g,base)
                    row["match"]=bool(torch.equal(ids,packet))
                row[name]=rec
            results.append(row)
            if rank==1:
                runtime.save(f"next/{label}_pairs.json",results)
            if row[engine]["state_sha256"]!=row[label]["state_sha256"]:
                raise AssertionError("The optimizer inputs or output states differ")
            if not row["match"] or row["grad"]["rel_l2"]!=0.:
                raise AssertionError("The student trajectories or gradients differ")
    if rank==1:
        def values(key):
            return [[v[key]["tokens"],v[key]["seconds"]] for v in results]
        d=effect(values(engine),values(label),resamples([v["seed"] for v in results]))
        d.update(tile=tile,pairs=len(results),max_rel=max(r["grad"]["rel_l2"] for r in results),
                 engine=engine,width=join,parallel=parallel,options=options or {})
        print("full comparison",label,d,flush=True)
        runtime.save(f"next/{label}_summary.json",d)


class Trim(unittest.TestCase):
    def test_probe(self):
        probe()
        self.assertEqual(len(read("next/trim.json")),3)

    def test_wall(self):
        tile=selection()
        if tile is None:
            self.skipTest("No exact tile size")
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(compare,tile)
        self.assertEqual(read("next/trim_summary.json")["pairs"],36)
