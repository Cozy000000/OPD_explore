"""Concurrent full-vocabulary projection. Keep the same 1024-row contractions and dB order."""
import time
from types import SimpleNamespace

import torch

from . import dual_plan as p,stream_plan as s,head_probe as h,stream_trial as trial
from . import runtime
from .distributed import barrier,gather_records
from .online import prompt_hash
from .stream_model import Engine,state_digest


def transfer_count(t,source,counter,key):
    assert t.is_contiguous()
    counter[key]+=t.nbytes
    h.transfer(t,source)


def allocate(n,b):
    return SimpleNamespace(loss=b.new_empty(n),vb=b.new_empty((n,s.R)),
                  gh=b.new_empty((n,s.D)),gb=torch.zeros_like(b))


def process(out,hs,ht,ha,args,first,defer):
    """All row operations have the same input sizes and strides as head_probe.compute."""
    w,wfloat,t,a,b=args
    pending=[]
    for i in range(0,len(hs),p.BLOCK):
        q=slice(i,i+p.BLOCK)
        dst=slice(first+i,first+i+p.BLOCK)
        z=h.product(hs[q],w,transpose=True)
        z.addmm_(ha[q],b.T)
        zt=h.product(ht[q],t,transpose=True)
        grad=torch.empty_like(z)
        h._row_stats[(len(z),)](z,zt,out.loss[dst],grad,len(z),len(w),1.,0,4096,num_warps=8)
        out.vb[dst]=grad@b
        out.gh[dst]=grad@wfloat
        if defer:
            pending.append((grad,ha[q]))
        else:
            out.gb.addmm_(grad.T,ha[q])
        del grad,z,zt
    return pending


def partial(z,m,count):
    for field in (z.loss[:m],z.vb[:m],z.gh[:m],z.gb):
        transfer_count(field,0,count,"reply")


@torch.no_grad()
def distribute(rank,local,args,serial,count):
    n=len(local)
    m=p.split(n)
    w,_,_,a,b=args
    assert h.BLOCK==p.BLOCK and w.shape==(s.V,s.D) and a.shape==(s.R,s.D)
    if m==0:
        ht=local.new_empty((n,s.T)) if rank else local
        transfer_count(ht,0,count,"reply")
        if not rank:
            return None
        z=h.compute(local,ht,*args)
        return z.h.bfloat16(),z.a,z.b,z.loss
    if rank:
        x=local.float()
        ha=x@a.T
        ht=local.new_empty((n-m,s.T))
        hs=local
    else:
        ht=local[m:]
        hs=local.new_empty((m,s.D))
        ha=a.new_empty((m,s.R))
    transfer_count(hs[:m],1,count,"forward")
    transfer_count(ha[:m],1,count,"forward")
    transfer_count(ht,0,count,"reply")
    if not rank:
        pre=allocate(m,b)
        process(pre,hs,local[:m],ha,args,0,False)
        partial(pre,m,count)
        return None
    z=allocate(n,b)
    if serial:
        partial(z,m,count)
    queue=process(z,hs[m:],ht,ha[m:],args,m,True)
    if not serial:
        partial(z,m,count)
    for grad,features in queue:
        z.gb.addmm_(grad.T,features)
    z.gh.addmm_(z.vb,a)
    return (z.gh/n).bfloat16(),(z.vb.T@x)/n,z.gb/n,z.loss.sum()/n


def partitioned(t,mode,inputs,seed,plan):
    cuts=p.cuts(mode,plan)
    count=dict(forward=0,reply=0,refresh=0)
    clock=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    barrier()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter_ns()
    for _,op in t.opts:
        op.zero_grad(set_to_none=True)
    if t.rank:
        tr,wire,local=t.learner(inputs,seed,cuts,False)
    else:
        local,wire=t.teacher(cuts)
    n=len(local)
    assert 1<=n<=s.LIMIT*s.BATCH and local.dtype==torch.bfloat16
    clock[0].record()
    pkt=distribute(t.rank,local.detach(),t.args,mode=="serial",count)
    if t.rank:
        gh,ga,gb,loss=pkt
    else:
        ga,gb=torch.empty_like(t.a),torch.empty_like(t.b)
    transfer_count(ga,1,count,"refresh")
    transfer_count(gb,1,count,"refresh")
    clock[1].record()
    t.a.grad,t.b.grad=ga,gb
    t.head_opt.step()
    if t.rank:
        local.backward(gh)
        t.body_opt.step()
    torch.cuda.synchronize()
    elapsed=(time.perf_counter_ns()-start)*1.e-9
    peak=torch.cuda.max_memory_allocated()/2**20
    rec=dict(seconds=elapsed,peak_mib=peak,tokens=n,inputs=wire,hidden=prompt_hash(local.detach()),
             head=state_digest(t.head,t.head_opt),projection_ms=clock[0].elapsed_time(clock[1]),count=count)
    if t.rank:
        rec.update(packet=prompt_hash(tr.pack()),kl=float(loss),gradient=prompt_hash(gh),
                   body=state_digest(t.parameters,t.body_opt),responses=tr.response.tolist())
    a,b=gather_records(rec)
    assert a["tokens"]==b["tokens"] and a["inputs"]==b["inputs"]
    assert a["head"]==b["head"] and a["count"]==b["count"]==p.fields(n,mode)
    return dict(mode=mode,cuts=cuts,tokens=n,seconds=max(a["seconds"],b["seconds"]),
                wall=[a["seconds"],b["seconds"]],peak_mib=[a["peak_mib"],b["peak_mib"]],
                head_bytes=sum(count.values()),token_bytes=wire,mirror=a["head"],
                teacher=a["hidden"],student=b["hidden"],count=count,prefix=p.split(n),
                projection_ms=[a["projection_ms"],b["projection_ms"]],
                **{k:b[k] for k in ("packet","kl","gradient","head","body","responses")})


def invoke(t,name,inputs,draw,plan):
    if name in p.DUAL:
        return partitioned(t,name,inputs,draw,plan)
    out,_=t.update(name,inputs,draw,plan)
    out["count"]=p.fields(out["tokens"],name)
    return out


def run(t,task,idx,pair):
    from .analysis import read
    seed=p.SEEDS[task][idx]
    plan=p.protocol()["cuts"][task]
    name=p.path(task,idx)
    spec=runtime.digest(runtime.ROOT/p.PROTO)
    if (runtime.ROOT/name).is_file():
        old=read(name)
        assert old["spec"]==spec and old["complete"]
        return
    t.reset(seed)
    prompts=t.data.order(seed,p.STEPS*s.BATCH)
    out=[]
    for j in range(p.STEPS):
        batch=trial.full_input(t,prompts[j*s.BATCH:(j+1)*s.BATCH])
        origin=t.copy()
        draw=seed*10000+j
        rows=[]
        for mode in p.order(idx,j):
            t.restore(origin)
            result=invoke(t,mode,batch,draw,plan)
            rows.append(result)
            if mode=="dual":
                after=t.copy()
        t.restore(after)
        assert len({x["packet"] for x in rows})==len({x["student"] for x in rows})==1
        out.append(dict(index=j,seed=draw,rows=rows))
        if t.rank and (j+1)%6==0:
            print("parallel positions",task,seed,j+1,[(r["mode"],round(r["seconds"],4)) for r in rows],flush=True)
    if t.rank:
        runtime.save(name,dict(spec=spec,pair=pair,seed=seed,idx=idx,task=task,complete=True,
                             metadata=runtime.manifest(),observations=out))
    barrier()


def execute(rank,k,task,phase,gate):
    torch.use_deterministic_algorithms(True)
    t=Engine(rank,task)
    pair=s.PAIRS[k]
    plan=p.protocol()["cuts"][task]
    gate.wait()
    for j,mode in enumerate(p.ARMS):
        t.reset(9007+j)
        ids=t.data.order(2452+j,s.BATCH)
        invoke(t,mode,trial.full_input(t,ids),5027210+j,plan)
    gate.wait()
    run(t,task,k+3*phase,pair)
    gate.wait()
