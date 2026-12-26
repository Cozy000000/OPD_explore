"""Matched prefix experiments at three training horizons on the same full rollout.

Only the 256-position full update advances the state. Longer trajectories
come from the same prefill and CUDA graph, eliminating a cache-shape change.
"""
import math
import random

import torch
import torch.distributed as dist
from . import runtime
from .analysis import read
from .online import Frontier,Online,check_nested
from .online_run import draw_id
from .fast_decode import FastSampler
from .ordered_decode import options
from .math_run import IntegerQuestions
from .measure import deviation
from .distributed import barrier

ROOT=runtime.ROOT/"next"
LIMITS=(256,512,1024)
SEEDS=(4001,4003,4007,4013,4021,4027,4049,4051,4057,4073,4079,4091)
TASKS=("gsm","math")
LABELS=tuple(f"{a}{k}" for k in LIMITS for a in ("full","l2"))
BLOCKS=6


def law(k):
    if k not in LIMITS:
        raise ValueError(k)
    d=k//4
    mu=d*sum(1./math.sqrt(i) for i in range(1,5))
    cut=2*d+2.*(mu-2.75*d)
    s=math.floor(cut)
    b=.5*(cut-s)
    return ((s,.5-b),(s+1,b),(3*d,.25),(k,.25))


def slots(seed):
    rng=random.Random(f"scale-prefix-{seed}")
    values=[(i+rng.random())/BLOCKS for i in range(BLOCKS)]
    rng.shuffle(values)
    return values


def order(j):
    return [LABELS[(j+i)%BLOCKS] for i in (0,1,-1,2,-2,3)]


def protocol():
    return dict(seeds=list(SEEDS),tasks=list(TASKS),limits=list(LIMITS),orders=[order(i) for i in range(6)],
       schedule={str(k):[list(x) for x in law(k)] for k in LIMITS},
       observations="one common potential trajectory to 1024; verify all nested token and EOS identities",
       selection="after five workload trials began, exploratory follow-up, fixed before new duration trials",
       objective="How does changing the supervised horizon change the speed benefit on the same questions?",
       primary="per-seed change in supervised throughput gain of projected vs full, limit 1024 minus 256",
       family="one two-sided exact sign test in each task; omit ties, Holm across two tests, alpha 0.05",
       checks="compare every projected update with its own length-matched full gradient, no accuracy inference",
       common="one 1024-capacity graph at every horizon; same prefills, backend, prompts and independent noise",
       design="12 new seeds per task, six states each in six-period balanced order, advance only full 256",
       sampling="one uniform draw per stratum of six, randomly assigned to states per seed and shared across limits",
       uncertainty="paired bootstrap of 20000 whole seed clusters to keep stratified draws together",
       decoder=options(),batch=32,cap=4)


@torch.no_grad()
def weights(pos,total,h,k,group=None):
    """Equivalent three-group projection using the remaining simplex mass."""
    (s,a),(t,b),(m,_),_=law(k)
    if h not in (s,t,m,k):
        raise ValueError("cutoff")
    ones=torch.ones_like(pos,dtype=torch.float64)
    if h==s:
        return ones/total
    cuts=[s] if h==t else [s,t,m-1,m]
    count=(pos[:,None]<torch.as_tensor(cuts,device=pos.device)).sum(0)
    if group is not None:
        dist.all_reduce(count,group=group)
    x=count[0].double()
    if h==t:
        return (ones/total-(pos<s).double()*(a/x))/(1.-a)
    y,prior,n=count[1:].double().unbind()
    U=n+(k-m)*(n-prior)
    A1=b/((1.-a)*y)
    A0=A1+.5*a/((1.-a)*x)
    v0=torch.minimum(2./n,4./U-2.*A0)
    v1=torch.minimum((2.-x*v0)/(n-x).clamp_min(1.),4./U-2.*A1)
    v2=(2.-x*v0-(y-x)*v1)/(n-y).clamp_min(1.)
    none=torch.zeros_like(v0)
    z=torch.stack([v0-2.*A0,v1-2.*A1,v2,none])
    if h==k:
        z=4./total.double()-4.*torch.stack([A0,A1,none,none])-z
    g=(pos>=s).long()+(pos>=t).long()+(pos>=m).long()
    return z[g].clamp_min_(0.)


class Scheduled(Frontier):
    def __init__(self,name,seed,rank,previous,limit,u):
        super().__init__("full",seed,rank,previous,limit,u)
        if name=="full":
            return
        assert name=="l2"
        self.name=self.kind=name
        accum=0.
        for h,p in law(limit):
            accum+=p
            if self.u<accum:
                break
        self.target=h
        self.cuts=(h,) if h<limit else ()

    def weights(self,pos,n):
        if self.kind=="full":
            return super().weights(pos,n)
        return weights(pos,n,self.target,self.limit,dist.group.WORLD).float(),n.float()


def worker(rank,task):
    torch.use_deterministic_algorithms(True)
    assert read("next/rescale_protocol.json")==protocol()
    t=Online(rank,"original","packed")
    if task=="math":
        t.data=IntegerQuestions(t.data.tokenizer)
    t.engine="flash"
    t.sampler=FastSampler(t.student,16,t.data.max_prompt,limit=1024,engine="flash",**options())
    t.sampler.capture()
    t.max_len=t.sampler.max_len
    def step(label,batch,seed,u):
        kind="full" if label.startswith("full") else "l2"
        t.sampler.limit=int(label[len(kind):])
        rec,tokens=t.update(kind,batch,seed,u=u,frontier_type=Scheduled)
        rec["label"]=label
        return rec,tokens
    for j,label in enumerate(LABELS):
        ix=32*(j%4)
        step(label,t.data.heldout[ix:ix+32],43800+2*j,.63)
    path=f"next/rescale_{task}.json"
    prior=read(path) if (runtime.ROOT/path).exists() else []
    rows=[]
    for i,seed in enumerate(SEEDS):
        ready=[r for r in prior if r["seed"]==seed]
        if [r["group"] for r in ready]==list(range(BLOCKS)):
            rows.extend(ready)
            continue
        t.reset(seed)
        ids=t.data.order(seed,(BLOCKS+1)*32)
        step("full256",ids[:32],draw_id(seed,0),.5)
        for j,u in enumerate(slots(seed)):
            state=t.snapshot()
            stats={}
            packets={}
            gradients={}
            for ix,label in enumerate(order(i+j)):
                if ix:
                    t.restore(state)
                rec,pack=step(label,ids[(j+1)*32:(j+2)*32],draw_id(seed,j+1),u)
                stats[label]=rec
                packets[label]=pack
                gradients[label]=torch.cat([p.grad.flatten() for p in t.params])
                if label=="full256":
                    after=t.snapshot()
            for label in LABELS:
                check_nested(packets[label],packets["full1024"])
            errors={}
            for k in LIMITS:
                a,b="full"+str(k),"l2"+str(k)
                check_nested(packets[b],packets[a])
                errors[str(k)]=deviation(gradients[b],gradients[a])
            t.restore(after)
            t.verify_update(state)
            rows.append(dict(seed=seed,group=j,u=u,order=order(i+j),steps=stats,
                             nested=True,grad=errors))
            if rank==1:
                runtime.save(path,rows)
                print("scale",task,seed,j,[round(stats[l]["seconds"],3) for l in LABELS],flush=True)
        barrier()
    if rank==1:
        runtime.save(path[:-5]+"_environment.json",dict(**runtime.manifest(),spec=protocol(),
                        task=task,capacity=t.sampler.max_len))
