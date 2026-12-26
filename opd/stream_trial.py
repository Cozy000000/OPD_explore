"""Out-of-sample schedule transfer and real output-adapter OPD training."""
from statistics import median
import random
import time

import torch
import torch.distributed as dist

from . import runtime,stream_plan as p,stream_teacher as tape
from .analysis import read
from .distributed import barrier,gather_records
from .measure import deviation
from .models import Trajectory
from .online import prompt_hash
from .packed import compact,packed_hidden
from .stream_model import Engine,Delivery


def full_input(t,ids):
    return t.data.batch(ids) if t.rank else None


def time_call(fn):
    torch.cuda.synchronize()
    stamp=time.perf_counter_ns()
    y=fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns()-stamp)/1.e6,y


@torch.no_grad()
def pilot_teacher(t,seed,tr,header):
    cache=t.tape
    words=tape.trajectory_words(tr)
    reference=packed_hidden(t.net,compact(tr),False)
    def packet(u,v):
        return tape.offline_message(tr,words,u,v)
    def step(u,v,previous,msg):
        if u==-1:
            cache.reset(header)
        return cache.step(u,v,previous,msg)
    def route(cuts):
        k=None
        for u,v in zip((-1,*cuts),cuts):
            k,states=step(u,v,k,packet(u,v))
        return states
    checks={}
    for name,cuts in (("post",[p.LIMIT]),("regular",p.REGULAR),("all",p.NODES)):
        ht=route(cuts)
        assert ht.shape==reference.shape and torch.isfinite(ht).all()
        checks[name]=dict(**deviation(ht,reference),hash=prompt_hash(ht),
                         differing=int((ht!=reference).sum()))
    assert checks["post"]["differing"]==0
    service={}
    timings={}
    rng=random.Random(seed)
    order=list((-1,*p.NODES[:-1]))
    rng.shuffle(order)
    for u in order:
        prev=None
        if u>=0:
            prev,_=step(-1,u,None,packet(-1,u))
        after=[v for v in p.NODES if v>u]
        rng.shuffle(after)
        for v in after:
            msg=packet(u,v)
            samples=[time_call(lambda:step(u,v,prev,msg))[0] for _ in range(2)]
            timings[f"{u}/{v}"]=samples
            service[f"{u}/{v}"]=median(samples)
    return dict(service_ms=service,clock_ms=timings,checks=checks,kv_bytes=cache.kv.nbytes)


def pilot(t,seed):
    t.reset(seed)
    inputs=full_input(t,t.data.order(seed,p.BATCH))
    barrier()
    if t.rank:
        cb=Delivery(t.sampler,p.NODES,profile=True)
        header=tape.prompt_message(inputs,t.width)
        begin=torch.cuda.Event(enable_timing=True)
        finish=torch.cuda.Event(enable_timing=True)
        begin.record()
        tr=t.sampler.generate(*inputs,seed*100,frontier=cb)
        finish.record()
        finish.synchronize()
        ready={"0":0.,**{k:begin.elapsed_time(v) for k,v in cb.events.items()},
               str(p.LIMIT):begin.elapsed_time(finish)}
        assert set(ready)==set(map(str,p.NODES))
        raw=tr.pack()
    else:
        header=torch.empty((p.BATCH,t.width+1),dtype=torch.int32,device="cuda")
        raw=torch.empty((p.BATCH,(t.width+p.LIMIT+15)//16*16+3),dtype=torch.long,device="cuda")
    dist.broadcast(header,1)
    dist.broadcast(raw,1)
    if t.rank:
        times=[]
        for _ in range(3):
            elapsed,z=time_call(lambda:packed_hidden(t.net,compact(tr),True))
            times.append(elapsed)
            del z
        data=dict(ready_ms=ready,student_ms=median(times[1:]),forward_ms=times,
                  seed=seed,packet=prompt_hash(raw),responses=tr.response.tolist())
    else:
        data=pilot_teacher(t,seed,Trajectory.unpack(raw),header)
    a,b=gather_records(data)
    return {**a,**b}


def diff(current,ref,names):
    return {k:deviation(a,b) for k,a,b in zip(names,current,ref,strict=True)}


def replay(t,inputs,seed,index,step,plan):
    base=t.copy()
    rows=[]
    keep={}
    selected=None
    for name in p.arms(step,index):
        t.restore(base)
        report,fields=t.update(name,inputs,seed,plan,keep=name in ("post_local","stream_remote"))
        rows.append(report)
        if fields is not None:
            keep[name]=fields
        if name=="stream_remote":
            selected=t.copy()
    t.restore(selected)
    assert len({r["packet"] for r in rows})==1 and len({r["student"] for r in rows})==1
    names=("hidden_gradient","a","b","backbone") if t.rank else ("teacher",)
    a,b=gather_records(diff(keep["stream_remote"],keep["post_local"],names))
    return rows,{**a,**b}


def follow(t,method,seed,index,plan,bank,order):
    t.reset(seed)
    out=dict(method=method,seed=seed,updates=[],paired=[],checkpoints=[])
    def check(j):
        barrier()
        result=t.validate(bank)
        barrier()
        if t.rank:
            out["checkpoints"].append(dict(step=j,**result))
    check(0)
    begin=time.monotonic_ns()
    for i in range(p.STEPS):
        ids=order[i*p.BATCH:(i+1)*p.BATCH]
        inputs=full_input(t,ids)
        draw=seed*10000+i
        if method=="stream_remote" and i<p.HOLD:
            rows,err=replay(t,inputs,draw,index,i,plan)
            report=next(x for x in rows if x["mode"]==method)
            out["paired"].append(dict(index=i,routes=rows,errors=err))
        else:
            report,_=t.update(method,inputs,draw,plan)
        out["updates"].append(report)
        if i+1 in p.CHECKS:
            check(i+1)
        if t.rank and (i+1 in p.CHECKS or (i+1)%25==0 or i in (5,11,17)):
            print("live",t.task,seed,method,i+1,round(report["kl"],6),
                  round(report["seconds"],4),flush=True)
    out["bracket_ns"]=[begin,time.monotonic_ns()]
    return out


def warm(t,plan):
    # Use throwaway models for procedure warmup and reset before collecting data.
    for i,mode in enumerate(p.ARMS):
        t.reset(7699)
        ids=t.data.order(7619+i,p.BATCH)
        t.update(mode,full_input(t,ids),721100+i,plan)
    barrier()


def run(t,task,k,pair,phase,spec,gate):
    idx=2*k+phase
    seed=p.SEEDS[task][idx]
    design=read(p.DESIGN)
    assert design["spec"]==spec
    plan=design["tasks"][task]["cuts"]
    tag=f"next/stream/run_{task}_{pair}_{seed}.json"
    if (runtime.ROOT/tag).is_file():
        old=read(tag)
        assert old["spec"]==spec and old["design"]==runtime.digest(runtime.ROOT/p.DESIGN)
        if old["complete"]:
            print("Retaining completed stream seed",seed,flush=True)
            return
    warm(t,plan)
    t.reset(seed)
    bank=t.bank(seed)
    order=t.data.order(seed,p.BATCH*p.STEPS)
    trials=[]
    barrier()
    for name in p.run_order(idx):
        trials.append(follow(t,name,seed,idx,plan,bank,order))
    if t.rank:
        record=dict(complete=True,spec=spec,design=runtime.digest(runtime.ROOT/p.DESIGN),task=task,
                    pair=pair,seed=seed,idx=idx,cuts=plan,trials=trials,metadata=runtime.manifest())
        runtime.save(tag,record)
    barrier()


def perform(rank,k,task,phase,gate):
    torch.use_deterministic_algorithms(True)
    t=Engine(rank,task)
    spec=runtime.digest(runtime.ROOT/p.PROTO)
    pair=p.PAIRS[k]
    gate.wait()
    if phase==-1:
        pilot(t,7801+k)
        rows=[]
        for seed in p.PILOTS[task][2*k:2*k+2]:
            rows.append(pilot(t,seed))
            if rank:
                print("calibrate",pair,task,seed,rows[-1]["checks"],flush=True)
        if rank:
            runtime.save(f"next/stream/pilot_{pair}_{task}.json",
                         dict(spec=spec,records=rows,metadata=runtime.manifest()))
    else:
        run(t,task,k,pair,phase,spec,gate)
    gate.wait()
