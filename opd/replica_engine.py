"""Cost of keeping a second gradient and optimizer replica on the teacher."""
import copy
import time

import torch

from . import runtime, replica_plan as p, dual_engine as dual, head_probe as h
from .analysis import read
from .distributed import barrier, gather_records
from .online import prompt_hash
from .stream_model import Engine, state_digest, head_packet, unpack


def send(x,source,field,count):
    assert x.is_contiguous()
    count[field]+=x.nbytes
    h.transfer(x,source)


@torch.no_grad()
def deliver(rank,local,args,mode):
    w,wf,t,a,b=args
    d,r,v,u=w.shape[1],len(a),len(b),t.shape[1]
    n=len(local)
    count=dict(forward=0,reply=0,refresh=0)
    loss=gh=ga=gb=None
    if mode in ("serial","dual"):
        z=dual.distribute(rank,local,args,mode=="serial",count)
        if rank:
            gh,ga,gb,loss=z
    elif mode=="remote":
        hs=local if rank else local.new_empty(n,d)
        send(hs,1,"forward",count)
        if rank:
            packet=local.new_empty(2*n*d+4*(r*(v+d)+1),dtype=torch.uint8)
        else:
            z=h.compute(hs,local,*args)
            packet=head_packet(z)
            ga,gb=z.a,z.b
        send(packet,0,"reply",count)
        if rank:
            gh,ga,gb,loss=unpack(packet,n,d,r,v)
    else:
        assert mode in ("single","repeat","refresh")
        if mode=="repeat":
            hs=local if rank else local.new_empty(n,d)
            send(hs,1,"forward",count)
        else:
            hs=local
        ht=local.new_empty(n,u) if rank else local
        send(ht,0,"reply",count)
        if rank or mode=="repeat":
            z=h.compute(hs,ht,*args)
            gh,ga,gb,loss=z.h.bfloat16(),z.a,z.b,z.loss
    if mode in ("refresh","dual","serial"):
        if not rank:
            ga,gb=torch.empty_like(a),torch.empty_like(b)
        send(ga,1,"refresh",count)
        send(gb,1,"refresh",count)
    return gh,ga,gb,loss,count


@torch.no_grad()
def restore(t,snap):
    params,state=snap
    for dst,src in zip(t.head,params,strict=True):
        dst.copy_(src)
    t.head_opt.load_state_dict(copy.deepcopy(state))


@torch.no_grad()
def step(t,snap,local,mode):
    restore(t,snap)
    barrier()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter_ns()
    t.head_opt.zero_grad(set_to_none=True)
    gh,ga,gb,loss,count=deliver(t.rank,local,t.args,mode)
    if ga is not None:
        t.a.grad,t.b.grad=ga,gb
        t.head_opt.step()
    torch.cuda.synchronize()
    ms=(time.perf_counter_ns()-start)*1.e-6
    rec=dict(ms=ms,peak_mib=torch.cuda.max_memory_allocated()/2**20,
             count=count,head=None if ga is None else state_digest(t.head,t.head_opt))
    if t.rank:
        rec.update(gradient=prompt_hash(gh),kl=float(loss))
    a,b=gather_records(rec)
    assert a["count"]==b["count"]==p.fields(len(local),mode)
    return dict(mode=mode,ms=max(a["ms"],b["ms"]),ranks=[a["ms"],b["ms"]],
                peak_mib=[a["peak_mib"],b["peak_mib"]],count=count,head_bytes=sum(count.values()),
                mirror=a["head"],head=b["head"],gradient=b["gradient"],kl=b["kl"])


def launch_seed(t,i,pair,gate):
    seed=p.SEEDS[i]
    digest=runtime.digest(runtime.ROOT/p.PROTO)
    gate.wait()
    if (runtime.ROOT/p.path(i)).is_file():
        old=read(p.path(i))
        assert old["complete"] and old["spec"]==digest
        return
    t.reset(seed)
    prompts=t.data.order(seed,p.s.BATCH)
    batch=t.data.batch(prompts) if t.rank else None
    warm,_=t.update("stream_remote",batch,seed*10000,p.protocol()["cuts"])
    assert warm["mirror"]==warm["head"]
    snap=([v.detach().clone() for v in t.head],copy.deepcopy(t.head_opt.state_dict()))
    assert all(float(t.head_opt.state[v]["step"])==1 for v in t.head)
    local,batches=h.activations(t.sampler if t.rank else t.net,t.rank,t.data,seed,max(p.SIZES))
    lhs,rhs=gather_records(batches)
    assert lhs==rhs
    inputs=gather_records(prompt_hash(local))
    cases=[]
    for at,n in enumerate(p.sizes(i)):
        q=local[:n].contiguous()
        for mode in p.order(i+at,-1):
            step(t,snap,q,mode)
        rows=[]
        for j in range(p.REPS):
            for mode in p.order(i+at,j):
                z=step(t,snap,q,mode)
                rows.append(dict(repeat=j,**z))
        cases.append(dict(n=n,rows=rows))
        if t.rank and (at+1)%4==0:
            print("replicated",pair,seed,at+1,n,[(x["mode"],round(x["ms"],3)) for x in rows[:6]],flush=True)
    if t.rank:
        runtime.save(p.path(i),dict(seed=seed,idx=i,pair=pair,spec=digest,complete=True,warm=warm,inputs=inputs,
                           batches=batches,cases=cases,metadata=runtime.manifest()))
    barrier()


def execute(rank,k,gate):
    torch.use_deterministic_algorithms(True)
    t=Engine(rank,"gsm")
    for i in range(k,len(p.SEEDS),3):
        launch_seed(t,i,p.s.PAIRS[k],gate)
    gate.wait()
