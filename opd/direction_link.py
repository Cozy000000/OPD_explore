"""Frozen-head forward KL via sufficient statistics, measured on two real A800s."""
import time
import torch

from . import runtime,direction_plan as p,direction_kernel as kl
from .deployment import prepare
from .distributed import barrier,gather_records
from .head_probe import activations,transfer
from .measure import deviation
from .rollout_pilot import per_token
from .online import prompt_hash


@torch.no_grad()
def invoke(t,x,name):
    student=t.rank==1
    n=len(x)
    if name=="hidden":
        ht=x.new_empty(n,p.T) if student else x
        transfer(ht,0)
        if student:
            losses,g=kl.mixture(x,ht,t.ws,t.wt,0.)
            return losses[:,1].mean(),(g/n).bfloat16()
    elif name=="roundtrip":
        hs=x if student else x.new_empty(n,p.D)
        transfer(hs,1)
        if student:
            message=x.new_empty(2*n*p.D+4,dtype=torch.uint8)
        else:
            losses,g=kl.mixture(hs,x,t.ws,t.wt,0.)
            message=kl.packet(g/n,losses[:,1].mean(),True)
        transfer(message,0)
        assert message.nbytes+hs.nbytes==p.payload(n,name)
        if student:
            return message[:4].view(torch.float32).reshape(()),message[4:].view(torch.bfloat16).reshape_as(hs)
    else:
        assert name in ("moment32","moment16")
        half=name=="moment16"
        if student:
            data=kl.moment(x,t.ws,t.ws,False)
            message=x.new_empty(p.payload(n,name),dtype=torch.uint8)
        else:
            target,ent=kl.moment(x,t.wt,t.ws,True)
            message=kl.packet(target,ent,half)
        assert message.nbytes==p.payload(n,name)
        transfer(message,0)
        if student:
            loss,g=kl.finish(x,data,message,half)
            return loss,g.bfloat16()


def reference(t,x):
    # Send the teacher input once outside the clock. The timed moment routes
    # receive only a moment and entropy, and never read this validation buffer.
    n=len(x)
    ht=x.new_empty(n,p.T) if t.rank else x
    transfer(ht,0)
    if not t.rank:
        return None
    losses,grads=kl.baseline(x,ht,t.ws,t.wt)
    orig,old=per_token(x,ht,t.ws,t.wt)
    agreement={}
    for name,a in p.ALPHA.items():
        y,g=kl.mixture(x,ht,t.ws,t.wt,a)
        diff=deviation(g,grads[0]*a+grads[1]*(1.-a))
        diff.update(loss_max=float((y-losses).abs().max()),loss_mean=float((y-losses).mean(0).abs().max()))
        if name=="reverse":
            diff.update(legacy_gradient=deviation(g,old)["rel_l2"],
                        legacy_loss=float((orig-y[:,0]).abs().max()))
        agreement[name]=diff
    return losses[:,1].double().mean(),grads[1]/n,agreement


def group(t,x):
    ref=reference(t,x)
    errors={}
    clocks=[]
    reference_hashes={}
    for j in range(-2,p.REPEATS):
        row=[]
        for name in p.order(j):
            barrier()
            torch.cuda.reset_peak_memory_stats()
            before=torch.cuda.memory_allocated()
            start=time.perf_counter_ns()
            v=invoke(t,x,name)
            torch.cuda.synchronize()
            ms=(time.perf_counter_ns()-start)/1.e6
            peak=torch.cuda.max_memory_allocated()-before
            times=gather_records([ms,peak])
            if j>=0:
                row.append(dict(route=name,ms=max(z[0] for z in times),raw=times))
            if t.rank:
                loss,g=v
                signature=(float(loss),prompt_hash(g))
                if j==-2:
                    reference_hashes[name]=signature
                    errors[name]=dict(loss=float(loss),difference=abs(float(loss)-float(ref[0])),
                                      gradient=deviation(g,ref[1]),hash=signature[1],
                                      bytes=p.payload(len(x),name))
                else:
                    assert reference_hashes[name]==signature,(name,len(x),j)
            del v
        if j>=0:
            clocks.append(row)
    if t.rank:
        assert reference_hashes["hidden"]==reference_hashes["roundtrip"]
        return dict(n=len(x),gold=float(ref[0]),directions=ref[2],errors=errors,times=clocks)


def run(rank,k,task,gate):
    t,_=prepare(rank,task,"ordered")
    seed=p.PILOT_SEED+k+(3 if task=="math" else 0)
    t.reset(seed)
    side=t.sampler if rank else t.teacher
    local,source=activations(side,rank,t.data,seed,max(p.SIZES))
    gate.wait()
    rows=[]
    for n in p.SIZES:
        data=group(t,local[:n])
        if rank:
            print(task,p.PAIRS[k],n,[(name,round(item["gradient"]["rel_l2"],6))
                    for name,item in data["errors"].items()],flush=True)
            rows.append(data)
    if rank:
        runtime.save("next/directions/link_"+task+"_"+p.PAIRS[k]+".json",
             dict(task=task,pair=p.PAIRS[k],seed=seed,source=source,cases=rows,
                  metadata=runtime.manifest(),spec=runtime.digest(runtime.ROOT/p.PROTO)))
    gate.wait()
