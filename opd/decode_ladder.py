"""Isolate the contributions to full-trajectory speed on the same starting states."""
from statistics import mean
import torch

from . import runtime
from .analysis import read,resamples,effect
from .online import Online
from .fast_decode import FastSampler
from .online_run import draw_id
from .long_run import checksum_state
from .math_run import trainer as math_trainer


SEEDS=(2243,2267,2287,2309,2333,2351)
MODES=("flash","parallel","active","account","grouped","tinygroup")
TASKS=("gsm","math")


def order(i):
    return [MODES[(i+j)%6] for j in (0,1,-1,2,-2,3)]


def settings():
    x=read("next/compact_selection.json")
    assert x["choice"]=="tinygroup"
    opts=dict(flash={})
    for j,k in enumerate(MODES[1:]):
        data=dict(opts[MODES[j]])
        flag=("parallel","active","commit","group","thin_mode")[j]
        data[flag]="adapter" if flag=="parallel" else x["options"][flag]
        opts[k]=data
    return opts


def protocol():
    return dict(seeds=SEEDS,orders=[order(j) for j in range(6)],options=settings(),tasks=TASKS,
      training="same-state repeated full generation and real updates, only flash advances",
      measurements="paired two-rank wall per step, max GPU rollout time, no calibration step",
      comparison="each against unmodified flash and immediate previous row on same blocks",
      note="pre-committed conditional attribution after choice on separate calibration cases")


def run(rank,task):
    torch.use_deterministic_algorithms(True)
    t=math_trainer(rank) if task=="math" else Online(rank,"flash","packed")
    graphs={"flash":t.sampler}
    for mode,opts in list(settings().items())[1:]:
        g=FastSampler(t.student,t.local_batch,t.data.max_prompt,engine="flash",**opts)
        g.capture()
        graphs[mode]=g
    for i,mode in enumerate(MODES):
        t.reset(123)
        start=32*(i%4)
        t.update("full",t.data.heldout[start:start+32],56000+2*i,graph=graphs[mode])
    path=f"next/ladder_{task}.json"
    prior=read(path) if (runtime.ROOT/path).is_file() else []
    rows=[]
    for a,s in enumerate(SEEDS):
        part=[r for r in prior if r["seed"]==s]
        if [r["group"] for r in part]==list(range(6)):
            rows+=part
            continue
        t.reset(s)
        ids=t.data.order(s,7*32)
        t.update("full",ids[:32],draw_id(s,0))
        for i in range(6):
            before=t.snapshot()
            batch=ids[32*(i+1):32*(i+2)]
            modes=order(i+a)
            stats={}
            for j,mode in enumerate(modes):
                if j:
                    t.restore(before)
                rec,_=t.update("full",batch,draw_id(s,i+1),graph=graphs[mode])
                stats[mode]=dict(tokens=rec["tokens"],seconds=rec["seconds"],
                   rollout_ms=max(g["ms"]["rollout"] for g in rec["gpus"]),
                   ids=[g["ids_sha256"] for g in rec["gpus"]],kl=rec["kl"],
                   state=checksum_state(t))
                if mode=="flash":
                    after=t.snapshot()
            t.restore(after)
            t.verify_update(before)
            rows.append(dict(seed=s,group=i,order=modes,stats=stats))
            if rank==1:
                runtime.save(path,rows)
                print(task,s,i," ".join(f"{k}={stats[k]['seconds']:.4f}" for k in MODES),flush=True)
    if rank==1:
        runtime.save(path.replace(".json","_environment.json"),dict(**runtime.manifest(),spec=protocol()))


def summarize(rows):
    assert [(r["seed"],r["group"]) for r in rows]==[(s,j) for s in SEEDS for j in range(6)]
    draws=resamples([r["seed"] for r in rows])
    result={}
    for i,k in enumerate(MODES):
        val=[r["stats"][k] for r in rows]
        assert [sum(r["order"][j]==k for r in rows) for j in range(6)]==[6]*6
        def pair(name):
            return [[r["stats"][name][z] for z in ("tokens","seconds")] for r in rows]
        def equal(r):
            return all(r["stats"][k][z]==r["stats"]["flash"][z] for z in ("tokens","ids","state","kl"))
        r=dict(matched=sum(map(equal,rows)),pairs=len(rows),
               rollout_ms=mean(x["rollout_ms"] for x in val),
               mean_wall_ms=mean(x["seconds"]*1000 for x in val))
        if r["matched"]==r["pairs"]:
            r["overall"]=effect(pair("flash"),pair(k),draws)
            prev=MODES[max(0,i-1)]
            if all(all(x["stats"]["flash"][v]==x["stats"][prev][v]
                   for v in ("tokens","ids","state","kl")) for x in rows):
                r["incremental"]=effect(pair(prev),pair(k),draws)
        result[k]=r
    return result
