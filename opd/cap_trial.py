"""Measured optimizer updates from matched checkpoints with paired sampling noise."""
import hashlib
import time
import torch
from . import runtime,cap_plan as p,accum_plan as a,accum_trial,moment_coupling as law
from .analysis import read
from .distributed import barrier,gather_records
from .deployment import prepare


def state_hash(t):
    digest=hashlib.sha256()
    for par in t.params:
        z=t.optimizer.state.get(par,{})
        for v in [par]+[z[k] for k in sorted(z)]:
            digest.update(v.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def run(rank,k,task,part,gate):
    idx=3*part+k
    seed=p.SEEDS[task][idx]
    label=p.path(task,idx)
    signature=runtime.digest(runtime.ROOT/p.PROTO)
    t,_=prepare(rank,task,"ordered")
    assert all(par.dtype==torch.float32 for par in t.params)
    probe=accum_trial.control(t,8603+idx+12*a.TASKS.index(task))
    t.reset(seed)
    ids=a.prompts(t.data,seed)
    gate.wait()
    if (runtime.ROOT/label).is_file():
        result=read(label)
        assert result["complete"] and result["spec"]==signature
        gate.wait()
        return
    start=time.monotonic_ns()
    rows=[]
    prev=state_hash(t)
    hits=0
    for j,order in enumerate(p.routes(seed)):
        origin=t.snapshot()
        data={}
        controls={}
        for m in order:
            uu=law.draw(seed,j,p.CUT[m])
            t.restore(origin)
            assert state_hash(t)==prev
            trial=accum_trial.update(t,ids[j],seed,j,m,uu)
            if m=="iid":
                next_state=t.snapshot()
                future=state_hash(t)
            for i,q in enumerate(trial["micro"]):
                key=(i,q["cut"])
                if key in controls:
                    hits+=1
                    assert q==controls[key],(task,seed,j,i,q,controls[key])
                controls[key]=q
            data[m]=trial
        t.restore(next_state)
        assert state_hash(t)==future
        state=gather_records([prev,future])
        assert state[0]==state[1]
        rows.append(dict(step=j+1,before=prev,after=future,order=list(order),arms=data))
        prev=future
        if rank and (j+1)%15==0:
            print(label,j+1,hits,round((time.monotonic_ns()-start)*1.e-9,1),flush=True)
    finish=time.monotonic_ns()
    t.check_replica()
    if rank:
        runtime.save(label,dict(spec=signature,task=task,idx=idx,seed=seed,pair=p.PAIRS[k],
               checks=probe,windows=rows,hits=hits,complete=True,start_ns=start,finish_ns=finish,
               metadata=runtime.manifest()))
    barrier()
    gate.wait()
