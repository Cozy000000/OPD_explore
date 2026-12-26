"""Validate numerical identity, throughput, projection wait and traffic for each placement."""
from collections import Counter
from statistics import mean
import csv
import io

import numpy as np

from . import runtime,dual_plan as p,stream_results as sr
from .analysis import effect,read
from .online_stats import serialize_records
from .tail_effect import holm,signs


def inspect(task,i):
    raw=read(p.path(task,i))
    seed=p.SEEDS[task][i]
    pair=p.s.PAIRS[i%3]
    spec=p.protocol()
    assert raw["complete"] and raw["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    assert (raw["idx"],raw["pair"],raw["seed"],raw["task"])==(i,pair,seed,task)
    meta=raw["metadata"]
    assert all(meta["sources"][fn]==sig for fn,sig in spec["sources"].items())
    assert meta["physical_devices"]==list(map(int,pair))
    assert [d["uuid"] for d in meta["gpus"]]==spec["physical"][pair]
    assert len(raw["observations"])==p.STEPS
    match=Counter()
    clocks=[]
    for j,point in enumerate(raw["observations"]):
        assert (point["index"],point["seed"])==(j,seed*10000+j)
        steps=point["rows"]
        assert [x["mode"] for x in steps]==p.order(i,j)
        lookup={x["mode"]:x for x in steps}
        assert len({x["packet"] for x in steps})==len({x["student"] for x in steps})==1
        n=lookup["dual"]["tokens"]
        for key,arms in dict(post=("post_local","post_dual"),live=("stream_local","stream_remote","serial","dual"),
                             old=("stream_local","stream_remote"),parallel=("stream_local","dual"),
                             sequence=("serial","dual"),across=("post_local","dual")).items():
            match[key]+=int(sr.same([lookup[a] for a in arms]))
        match["fallback"]+=int(p.split(n)==0)
        for loc,x in enumerate(steps):
            m=x["mode"]
            assert x["tokens"]==sum(x["responses"])==n and x["token_bytes"]>0
            assert x["cuts"]==p.cuts(m,spec["cuts"][task])
            assert x["count"]==p.fields(n,m) and sum(x["count"].values())==x["head_bytes"]
            if m not in p.DUAL:
                sr.checked(x,m,spec["cuts"][task])
            else:
                assert x["seconds"]==max(x["wall"]) and len(x["wall"])==len(x["peak_mib"])==2
                assert min(x["wall"])>0 and min(x["peak_mib"])>0 and 0<=x["kl"]<1.e5
                assert len(x["projection_ms"])==2 and min(x["projection_ms"])>0
                assert all(len(x[k])==64 for k in sr.HASHES)
                assert x["mirror"]==x["head"] and x["prefix"]==p.split(n)
            clocks.append(dict(task=task,seed=seed,pair=pair,step=j+1,slot=loc,mode=m,tokens=n,
                   seconds=x["seconds"],teacher_peak=x["peak_mib"][0],student_peak=x["peak_mib"][1],
                   head_bytes=x["head_bytes"],rollout_bytes=x["token_bytes"],**x["count"],
                   prefix=x.get("prefix",0),stage_ms=max(x.get("projection_ms",[0.])),
                   same_schedule=int(sr.equal(x,lookup["post_local" if m.startswith("post") else "stream_local"]))))
    return match,clocks


def task_summary(task):
    match=Counter()
    seeds=[]
    clocks=[]
    for i,seed in enumerate(p.SEEDS[task]):
        hits,rows=inspect(task,i)
        match.update(hits)
        clocks.extend(rows)
        for m in p.ARMS:
            block=[z for z in rows if z["mode"]==m]
            assert len(block)==p.STEPS and all(sum(y["slot"]==k for y in block)==4 for k in range(6))
            seconds=sum(x["seconds"] for x in block)
            tokens=sum(x["tokens"] for x in block)
            seeds.append(dict(task=task,seed=seed,pair=p.s.PAIRS[i%3],mode=m,seconds=seconds,tokens=tokens,
                     tps=tokens/seconds,same=sum(x["same_schedule"] for x in block),
                     teacher_peak=max(y["teacher_peak"] for y in block),student_peak=max(y["student_peak"] for y in block),
                     **{k:mean(x[k] for x in block) for k in ("stage_ms","prefix","head_bytes","forward",
                                                                "reply","refresh","rollout_bytes")}))
    totals={}
    metrics={}
    for m in p.ARMS:
        block=[x for x in seeds if x["mode"]==m]
        totals[m]=np.array([[v["tokens"],v["seconds"]] for v in block])
        tokens,seconds=totals[m].sum(0)
        metrics[m]=dict(tps=tokens/seconds,tokens=int(tokens),seconds=seconds,
             mean_ms=1000*seconds/(12*p.STEPS),same=sum(x["same"] for x in block),
             teacher_peak=max(y["teacher_peak"] for y in block),student_peak=max(y["student_peak"] for y in block),
             **{k:mean(x[k] for x in block) for k in ("stage_ms","prefix","head_bytes","forward","reply","refresh","rollout_bytes")})
    draws=(np.random.default_rng(26123017).integers(4,size=(20000,3,4))*3+
           np.arange(3)[None,:,None]).reshape(20000,12)
    contrasts={}
    for j,(a,b) in enumerate(p.CONTRASTS):
        left,right=totals[a],totals[b]
        x=effect(left,right,draws)
        assert (left[:,0]==right[:,0]).all()
        ds=100*(left[:,1]/right[:,1]-1)
        x["seeds"]=ds.tolist()
        x["delta_ms"]=metrics[b]["mean_ms"]-metrics[a]["mean_ms"]
        x["delta_mib"]=(metrics[b]["head_bytes"]-metrics[a]["head_bytes"])/2**20
        x["pairs"]={pair:100*(left[k::3,1].sum()/right[k::3,1].sum()-1)
                    for k,pair in enumerate(p.s.PAIRS)}
        if j<4:
            x["sign"]=signs(ds.tolist())
        contrasts[b+"-vs-"+a]=x
    return dict(match=dict(match),metrics=metrics,seeds=seeds,contrasts=contrasts),clocks


def analyze():
    assert p.protocol()==read(p.PROTO)
    tasks={}
    steps=[]
    for k in p.TASKS:
        tasks[k],rows=task_summary(k)
        steps.extend(rows)
    adjusted=holm({(k,label):v["sign"]["p"] for k,g in tasks.items() for label,v in g["contrasts"].items()
                   if "sign" in v})
    assert len(adjusted)==8
    for (k,label),q in adjusted.items():
        tasks[k]["contrasts"][label]["sign"]["holm"]=q
    return serialize_records(dict(tasks=tasks,states=len(steps)//6,calls=len(steps),
          spec=runtime.digest(runtime.ROOT/p.PROTO),design=p.protocol()["design"])),steps


def export(d,steps):
    from .dual_notes import article
    for base,values in (("calls",steps),("seeds",[q for g in d["tasks"].values() for q in g["seeds"]])):
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(values)
        runtime.save_text("next/dual/"+base+".csv",f.getvalue())
    runtime.save_text("next/dual_training.md",article(d))
    runtime.save(p.SUMMARY,d)


def snapshot():
    if not (runtime.ROOT/p.SUMMARY).is_file():
        return {}
    out=read(p.SUMMARY)
    assert read(p.PROTO)==p.protocol() and out["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    return out
