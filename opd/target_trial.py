"""Paired full OPD calls for the forward KL with a trainable head."""
import time

import torch

from . import target_plan as p,target_engine as e,runtime
from .analysis import read
from .distributed import barrier,gather_records
from .head_probe import transfer
from .measure import deviation
from .online import prompt_hash
from .stream_model import Engine,state_digest
from .stream_trial import full_input


def step(t,inputs,draw,cuts,head,arm):
    both=head=="both"
    mirror=arm=="teacher"
    moments=arm not in ("student","teacher")
    barrier()
    torch.cuda.reset_peak_memory_stats()
    floor=torch.cuda.memory_allocated()
    start=time.perf_counter_ns()
    for _,op in t.opts:
        op.zero_grad(set_to_none=True)
    groups=None
    if t.rank:
        tr,tokens,local=t.learner(inputs,draw,cuts,False)
    elif moments:
        local,tokens,groups=e.ingest(t,cuts,arm,both)
    else:
        local,tokens=t.teacher(cuts)
    n=len(local)
    assert 1<=n<=p.s.BATCH*p.s.LIMIT and local.dtype==torch.bfloat16
    result,count=e.exchange(t,local.detach(),groups,head,arm)
    if result is not None:
        loss,dh,t.a.grad,t.b.grad=result
        t.head_opt.step()
    if both and moments:
        # The teacher needs the new B and never the new A in the moment paths.
        e.transmit(t.b.detach(),1,count,"refresh")
    if t.rank:
        local.backward(dh)
        t.body_opt.step()
    torch.cuda.synchronize()
    seconds=(time.perf_counter_ns()-start)*1.e-9
    peak=torch.cuda.max_memory_allocated()
    cache=0
    if groups is not None:
        cache=sum(q.nbytes for _,v in groups if v is not None for q in v[1])
    rec=dict(tokens=n,seconds=seconds,inputs=tokens,count=count,cache=cache,
             peak=peak/2**20,extra=(peak-floor)/2**20,hidden=prompt_hash(local.detach()),
             B=prompt_hash(t.b.detach()))
    if t.rank or mirror:
        rec["head"]=state_digest(t.head if both else [t.a],t.head_opt)
    probe=None
    if t.rank:
        rec.update(packet=prompt_hash(tr.pack()),responses=tr.response.tolist(),kl=float(loss),
                  gradient=prompt_hash(dh),body=state_digest(t.parameters,t.body_opt))
        # Store only the small, detached fields outside timing. Loading them on
        # the host avoids a slot-dependent persistent allocation on the next GPU call.
        probe=tuple(x.detach().cpu() for x in (dh,t.a.grad,t.b.grad) if x is not None)
    a,b=gather_records(rec)
    assert a["tokens"]==b["tokens"] and a["inputs"]==b["inputs"]
    assert a["count"]==b["count"]==p.payload(n,head,arm)
    if mirror:
        assert a["head"]==b["head"]
    if arm!="student" or not both:
        assert a["B"]==b["B"]
    row=dict(arm=arm,seconds=max(a["seconds"],b["seconds"]),wall=[a["seconds"],b["seconds"]],
             n=n,token_bytes=tokens,count=count,cache=a["cache"],peak=[a["peak"],b["peak"]],
             extra=[a["extra"],b["extra"]],teacher=a["hidden"],student=b["hidden"],mirror=a["B"],
             **{k:b[k] for k in ("packet","responses","gradient","kl","head","body","B")})
    return row,probe,local.detach()


def reference(h,y,args,both):
    # No derivative from a custom kernel is used to evaluate the error.
    _,wf,teacher,a,b=args
    a=a.detach().requires_grad_()
    b=b.detach().requires_grad_()
    tf=teacher.float()
    h=h.detach().float().requires_grad_()
    tot=h.new_zeros(())
    for i in range(0,len(h),512):
        sl=slice(i,i+512)
        z=(h[sl]@wf.T+(h[sl]@a.T)@b.T).log_softmax(1)
        q=(y[sl].float()@tf.T).log_softmax(1)
        loss=(q.exp()*(q-z)).sum()/len(h)
        loss.backward()
        tot+=loss.detach()
        del z,q,loss
    return float(tot),[g.detach().cpu() for g in ((h.grad,a.grad,b.grad) if both else (h.grad,a.grad))]


def fit(t,task,head,idx,pair,cuts):
    seed=p.SEEDS[task][idx]
    name=p.path(task,idx,head)
    spec=runtime.digest(runtime.ROOT/p.PROTO)
    if (runtime.ROOT/name).is_file():
        old=read(name)
        assert old["spec"]==spec and old["complete"]
        return
    t.reset(seed)
    ids=t.data.order(seed,p.STEPS*p.s.BATCH)
    records=[]
    for j in range(p.STEPS):
        inputs=full_input(t,ids[j*p.s.BATCH:(j+1)*p.s.BATCH])
        original=t.copy()
        draw=seed*10000+j
        rows=[]
        probes=[]
        for arm in p.order(head,idx,j):
            t.restore(original)
            rec,probe,local=step(t,inputs,draw,cuts,head,arm)
            rows.append(rec)
            probes.append(probe)
            if arm=="teacher":
                follow=t.copy()
        assert all(len({x[key] for x in rows})==1 for key in ("packet","student","teacher","n","token_bytes"))
        t.restore(original)
        y=local.new_empty(len(local),p.s.T) if t.rank else local
        transfer(y,0)
        if t.rank:
            truth,grads=reference(local,y,t.args,head=="both")
            keys=("dh","da","db") if head=="both" else ("dh","da")
            for rec,probe in zip(rows,probes,strict=True):
                err={k:deviation(a,b)["rel_l2"] for k,a,b in zip(keys,probe,grads,strict=True)}
                rec["error"]=dict(kl=abs(truth-rec["kl"]),**err)
            records.append(dict(index=j,draw=draw,reference=truth,rows=rows))
            if (j+1)%6==0:
                print("forward",task,head,seed,j+1,
                      [(r["arm"],round(r["seconds"],4),round(r["error"]["dh"],5)) for r in rows],flush=True)
        del y,local,original
        t.restore(follow)
        del follow
    if t.rank:
        runtime.save(name,dict(seed=seed,idx=idx,pair=pair,head=head,task=task,spec=spec,
                      complete=True,observations=records,metadata=runtime.manifest()))
    barrier()


def execute(rank,k,task,phase,gate):
    torch.use_deterministic_algorithms(True)
    t=Engine(rank,task)
    cuts=p.protocol()["cuts"][task]
    assert len(cuts)>1
    gate.wait()
    heads=p.BOTH if (k+phase)%2==0 else p.BOTH[::-1]
    for head in heads:
        for j,arm in enumerate(p.modes(head)):
            t.reset(9751+j)
            ids=t.data.order(6721+j,p.s.BATCH)
            step(t,full_input(t,ids),132210+j,cuts,head,arm)
        gate.wait()
        fit(t,task,head,k+3*phase,p.s.PAIRS[k],cuts)
        gate.wait()
