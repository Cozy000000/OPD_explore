"""Paired, live-logit and full training checks of the ordered kernels."""
from statistics import median
from itertools import permutations
import os
import time
import unittest

import torch
from opd import runtime
from opd.analysis import read,effect
from opd.distributed import launch,gather_records,barrier
from opd.fast_decode import FastSampler
from opd.online import Online
from opd.online_run import draw_id
from opd.online_stats import exact_draws
from opd.math_run import trainer
from opd.long_run import checksum_state
from opd.models import Questions,load_model
from opd.ordered_decode import (PROBE,HELD,PAIRS,STEPS,ROOT,options,design,chosen_ops,
                                alternatives,OrderedSampler,wall_stats)
from .fast_decode import Fast,Logits
from .order_screen import hardware


LONG=(3821,3823,3833)
MODES=("flash","compact","ordered")


class Recorder(Logits,OrderedSampler):
    pass


def proof_plan():
    return dict(protocol=design(),continuation=list(LONG),continuation_length=100,
        prefill="unchanged, included in sampled trajectory comparison",
        checks="all live BF16 words at every forced-prefix decode, unconstrained sampling, both-rank state hash",
        accounting="three graphs resident for the paired wall test, persistent device allocations reported separately",
        screening="best median ratio across four calibration seeds, no speed comparison against held-out rows",
        order="all six permutations for each seed on consecutive common batches")


def stamp():
    assert read("next/order_protocol.json")==design()
    name="next/order_holdout_protocol.json"
    if (runtime.ROOT/name).exists():
        assert proof_plan()==read(name)
    else:
        assert not (ROOT/"order_selected.json").exists()
        runtime.save(name,proof_plan())


@torch.no_grad()
def forced():
    hardware()
    q=Questions()
    m=load_model(runtime.STUDENT,True)
    candidates=alternatives(chosen_ops())
    samplers={"compact":Fast(m,16,q.max_prompt,engine="flash",**options())}
    for k,v in candidates.items():
        samplers[k]=Recorder(m,16,q.max_prompt,v)
    for g in samplers.values():
        g.logits=torch.empty((16,m.config.vocab_size),device="cuda",dtype=m.dtype)
        g.capture()
    a=samplers["compact"]
    data=[]
    for j,seed in enumerate(PROBE):
        if j:
            torch.cuda.manual_seed(seed+9000)
            for layer in m.model.layers:
                for p in (layer.self_attn.q_proj,layer.self_attn.v_proj):
                    p.a.normal_(0.,.01)
                    p.b.normal_(0.,.005)
        args=q.batch(q.order(seed,16))
        # Warm up prefill and every graph before the first recorded generate call.
        if not j:
            for g in samplers.values():
                g.generate(*args,80113)
        runs={}
        names=list(samplers)
        for name in (names if j%2==0 else names[::-1]):
            g=samplers[name]
            torch.cuda.synchronize()
            start=time.perf_counter()
            packet=g.generate(*args,seed).pack()
            torch.cuda.synchronize()
            runs[name]=dict(packet=packet,seconds=time.perf_counter()-start)
        ref=runs["compact"]["packet"]
        for name,g in samplers.items():
            r=runs[name]
            r["match"]=torch.equal(r.pop("packet"),ref)
            g.limit=1
            g.generate(*args,seed)
            g.limit=256
        records=[]
        for i in range(1,256):
            live=a.alive.clone()
            token=a.token.clone()
            for g in samplers.values():
                g.alive.copy_(live)
                g.token.copy_(token)
                g.graph.replay()
            mismatches=[((a.logits.view(torch.int16)!=g.logits.view(torch.int16))
                         &live[:,None]).sum() for g in samplers.values()]
            records.append(torch.stack([live.sum()]+mismatches))
        rec=torch.stack(records).sum(0).tolist()
        for k,count in zip(samplers,rec[1:]):
            runs[k]["mismatch"]=count
            runs[k]["words"]=m.config.vocab_size*rec[0]
        data.append(dict(seed=seed,active=rec[0],order=names if j%2==0 else names[::-1],cases=runs))
        print(seed,{k:(v["mismatch"],v["match"],round(v["seconds"],3)) for k,v in runs.items()},flush=True)
    valid=[k for k in candidates if all(r["cases"][k]["match"] and not r["cases"][k]["mismatch"]
                                       for r in data)]
    speed={k:median(r["cases"][k]["seconds"]/r["cases"]["compact"]["seconds"] for r in data)
            for k in valid}
    name=min(speed,key=speed.get) if valid else None
    out=dict(alternatives=candidates,records=data,ratios=speed,
             name=name,options=candidates.get(name),protocol=proof_plan())
    runtime.save("next/order_selected.json",out)
    return out


def extract(t,rec):
    both=gather_records(checksum_state(t))
    assert both[0]==both[1]
    return dict(seconds=rec["seconds"],kl=rec["kl"],tokens=rec["tokens"],
                peak_mib=max(g["peak_mib"] for g in rec["gpus"]),state=both[0],
                ids=[g["ids_sha256"] for g in rec["gpus"]],
                rollout_ms=max(g["ms"]["rollout"] for g in rec["gpus"]))


def attach(t,mode):
    torch.cuda.synchronize()
    started=time.perf_counter()
    size=torch.cuda.memory_allocated()
    g=(FastSampler(t.student,16,t.data.max_prompt,engine="flash",**options()) if mode=="compact"
       else OrderedSampler(t.student,16,t.data.max_prompt,read("next/order_selected.json")["options"]))
    g.capture()
    torch.cuda.synchronize()
    ms=(time.perf_counter()-started)*1e3
    return g,gather_records(dict(new_mib=(torch.cuda.memory_allocated()-size)/2**20,init_ms=ms))


def run(rank,task,long=False):
    torch.use_deterministic_algorithms(True)
    t=trainer(rank) if task=="math" else Online(rank,"flash","packed")
    samplers={"flash":t.sampler}
    setup={}
    for name in MODES[1:]:
        samplers[name],setup[name]=attach(t,name)
    for j,name in enumerate(MODES):
        t.update("full",t.data.heldout[j*32:j*32+32],39002+2*j,graph=samplers[name])
    prefix="order_long" if long else "order_"+task
    path=f"next/{prefix}.json"
    original=read(path) if (runtime.ROOT/path).exists() else []
    sizes=100 if long else STEPS
    rows=[]
    for j,seed in enumerate(LONG if long else HELD):
        ready=[r for r in original if r["seed"]==seed]
        if [r["index"] for r in ready]==list(range(sizes)):
            rows+=ready
            continue
        t.reset(seed)
        prompts=t.data.order(seed,sizes*32)
        for i in range(sizes):
            order=(["compact","ordered"][::1 if (i+j)%2==0 else -1] if long
                   else list(list(permutations(MODES))[(i+j)%6]))
            rec=dict(seed=seed,index=i,order=order)
            before=t.snapshot()
            keep=order[0] if long else "flash"
            for idx,tag in enumerate(order):
                if idx:
                    t.restore(before)
                step,_=t.update("full",prompts[i*32:i*32+32],draw_id(seed,i),graph=samplers[tag])
                rec[tag]=extract(t,step)
                if tag==keep:
                    after=t.snapshot()
            rec["equal"]=all(all(rec[name][k]==rec[keep][k] for k in ("kl","tokens","state","ids"))
                              for name in order)
            t.restore(after)
            t.verify_update(before)
            rows.append(rec)
            if rank==1 and (not rec["equal"] or not long or (i+1)%25==0):
                runtime.save(path,rows)
                print(prefix,seed,i,"match",rec["equal"],[round(rec[x]["seconds"],4) for x in order],
                      flush=True)
            if not rec["equal"]:
                raise ArithmeticError(f"Rejected trajectory or state difference in {prefix} {seed}, step {i}")
        t.check_replica()
        barrier()
    if rank==1:
        runtime.save("next/"+prefix+"_environment.json",
             dict(**runtime.manifest(),task=task,selection=read("next/order_selected.json")["options"],
                  setup=setup,spec=proof_plan()))


def long_stats(rows):
    assert [(r["seed"],r["index"]) for r in rows]==[(s,j) for s in LONG for j in range(100)]
    assert sum(r["order"][0]=="compact" for r in rows)==150
    assert all(r["compact"][k]==r["ordered"][k] for r in rows for k in ("state","ids","kl","tokens"))
    def totals(k):
        return [[sum(r[k][z] for r in rows if r["seed"]==seed) for z in ("tokens","seconds")] for seed in LONG]
    a,b=totals("compact"),totals("ordered")
    return dict(**effect(a,b,exact_draws(3)),base=a,candidate=b,pairs=len(rows),
            tokens=sum(x[0] for x in a),saved=sum(x[1]-y[1] for x,y in zip(a,b)))


class Ordered(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        stamp()

    def test_0stamp(self):
        self.assertEqual(set(HELD)&set(PROBE+LONG),set())

    def test_1probe(self):
        outcome=forced()
        self.assertTrue(all(r["cases"]["compact"]["mismatch"]==0 for r in outcome["records"]))

    def test_2timing(self):
        if not read("next/order_selected.json")["name"]:
            self.skipTest("No candidate passed the full vocabulary checks")
        result={}
        for task in PAIRS:
            launch(run,task)
            result[task]=wall_stats(read(f"next/order_{task}.json"))
            print(task,result[task],flush=True)
            self.assertEqual(result[task]["identical"],48)
        runtime.save("next/order_timing.json",result)

    def test_3long(self):
        if not (ROOT/"order_timing.json").exists():
            self.skipTest("No exact selections")
        if read("next/order_timing.json")["gsm"]["ordered_vs_compact"]["ci95_pct"][0]<=0:
            self.skipTest("No positive lower bound for a longer check")
        launch(run,"gsm",True)
        result=long_stats(read("next/order_long.json"))
        print(result,flush=True)
        runtime.save("next/order_long_summary.json",result)
