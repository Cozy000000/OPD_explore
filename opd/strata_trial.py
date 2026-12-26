"""Controlled integration of independent and stratified draws on real accumulated gradients."""
import hashlib
from . import runtime,strata
from .analysis import read
from .repeat_trial import SEEDS,PREFIX

BASE=runtime.ROOT/"next"
TASKS=("gsm","math")
STATES=("initial","trained")
GROUPS=12
COUNT=4
NAMES=("l2","unitmean")
FILE="next/accumulation_"


def seeds(task,group):
    first=4801+TASKS.index(task)*100+group*COUNT
    return list(range(first,first+COUNT))


def anchor(task):
    return f"{PREFIX[task]}full-{SEEDS[task][0]}"


def protocol():
    return dict(tasks=list(TASKS),stages=list(STATES),groups=GROUPS,count=COUNT,
        models={k:anchor(k) for k in TASKS},arms=list(NAMES),ends=list(strata.ENDS),p=list(strata.MASS),
        random={k:[seeds(k,i) for i in range(GROUPS)] for k in TASKS},
        samples="32 training prompts from an independent shuffle per microbatch. Same draws at both model states",
        model="initialize with the first repeat seed for the task, then reload that full arm after 100 updates",
        design="exploratory after four-stop repeats began. No checkpoint or method selection based on this outcome",
        method="One iid uniform variate in each quarter, uniformly permuted across four microbatches",
        target="unweighted mean of four complete microbatch token-mean gradients at one common frozen student state",
        primary="reduction in summed squared error of four-stop projection under stratification vs independent draws",
        units="twelve independent sets of four prompt/noise draws for each task and state. Not model replicates",
        descriptive="direct averaging, relative MSE with sum of squared reference norms, squared bias, number improving",
        uncertainty="20000 paired bootstrap draws of whole groups within each task and state. No significance tests",
        measurement="enumerate every stop and compute Gram matrices of global LoRA gradient errors after both ranks sum",
        checks="exact prefix equality and per-batch count at each horizon, independent dense full-vocabulary autograd",
        interpretation="no optimizer updates. No speed or quality assertion. Planned rounds are not elapsed time",
        parent=runtime.digest(BASE/"confirm_protocol.json"),
        decoder=read("next/challenge_selection.json")["options"])


def state_id(t):
    h=hashlib.sha256()
    for p in t.params:
        h.update(p.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def _micro(t,seed):
    import torch
    import torch.distributed as dist
    from .online import Frontier,check_nested,prompt_hash
    from .online_run import draw_id
    from .training import Stopwatch
    from .rollout_pilot import per_token,position
    from .distributed import gather_records
    from tests.conditional import _grad
    from tests.full_batch import autograd_reference
    from .measure import deviation
    draw=draw_id(seed,0)
    ids=t.data.order(seed,32)
    args=t.local_batch_inputs(ids)
    ref=None
    errors={k:{} for k in NAMES}
    notes=[]
    metadata={}
    for j in range(len(strata.ENDS)-1,-1,-1):
        cut=strata.ENDS[j]
        u=sum(strata.MASS[:j])+.5*strata.MASS[j]
        rule=Frontier("l2",draw,t.rank,u=u)
        assert rule.target==cut
        packet=t.sampler.generate(*args,draw+t.rank,frontier=rule if rule.cuts else None).pack()
        if ref is None:
            full=packet
        check_nested(packet,full)
        tr,x,y=t.train_forward(packet,Stopwatch())
        loss,dx=per_token(x,y,t.ws,t.wt)
        pos=position(tr)
        count=torch.tensor(len(x),device="cuda",dtype=torch.long)
        dist.all_reduce(count)
        n=int(count)
        if ref is None:
            val,dh=autograd_reference(x,y,t.ws,t.wt)
            dist.all_reduce(val)
            ref=_grad(t,x,dh/n)
            metadata=dict(seed=seed,draw=draw,full=n,kl=float(val)/n,
                rank_ids=gather_records(prompt_hash(packet)),lengths=sum(gather_records(tr.response.tolist()),[]))
        assert n==sum(min(cut,a) for a in metadata["lengths"])
        note=dict(end=cut,n=n)
        for k in NAMES:
            w,_=Frontier(k,draw,t.rank,u=u).weights(pos,count)
            v=torch.stack([w.double().sum(),loss.double()@w.double()])
            dist.all_reduce(v)
            mass,kl=v.tolist()
            assert abs(mass-1)<1.e-6 and float(w.min())>=0. and float(w.max())*metadata["full"]<4.00001
            g=_grad(t,x,dx*w[:,None])
            errors[k][cut]=(g.double()-ref.double()).detach()
            note[k]=dict(kl=kl,relative=deviation(g,ref)["rel_l2"])
        notes.append(note)
        del tr,x,y,dx,loss
    metadata["outcomes"]=notes[::-1]
    return metadata,ref,errors


def _gram(v):
    import torch
    x=torch.stack(v,dim=0).double()
    return (x@x.T).cpu().tolist()


def run(rank,task):
    import torch
    from .distributed import barrier
    from .long_run import load_lora
    from .unit_trial import dataset
    torch.use_deterministic_algorithms(True)
    spec=read(FILE+"protocol.json")
    assert spec==protocol()
    path=FILE+task+".json"
    prior=read(path) if (runtime.ROOT/path).exists() else []
    prior={(q["stage"],q["group"]):q for q in prior}
    t=dataset(rank,task=="math")
    trained=read("next/train/"+anchor(task)+".json")
    assert trained["complete"] and trained["steps"]==100 and trained["method"]=="full"
    t.reset(SEEDS[task][0])
    rows=[]
    for stage in STATES:
        if stage=="trained":
            load_lora(t.student,trained["adapter"])
        t.check_replica()
        signature=state_id(t)
        for i in range(GROUPS):
            item=prior.get((stage,i))
            if item:
                assert item["model"]==signature and item["seeds"]==seeds(task,i)
            else:
                batch=[_micro(t,seed) for seed in seeds(task,i)]
                grams={k:_gram([q[2][k][h] for q in batch for h in strata.ENDS]) for k in NAMES}
                result={k:strata.risks(v) for k,v in grams.items()}
                item=dict(stage=stage,group=i,model=signature,seeds=seeds(task,i),micro=[q[0] for q in batch],
                           full_gram=_gram([q[1] for q in batch]),grams=grams,risks=result)
                del batch
                assert state_id(t)==signature
            rows.append(item)
            if rank==1:
                if (stage,i) not in prior:
                    runtime.save(path,rows)
                print(task,stage,i,{k:round(100.*(1.-v["stratified"]/v["iid"]),3)
                                    for k,v in item["risks"].items()},flush=True)
            barrier()
    if rank==1:
        runtime.save(FILE+task+"_environment.json",dict(**runtime.manifest(),spec=spec,task=task,
                     trained=trained["adapter"]))
