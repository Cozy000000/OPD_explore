"""Timing comparison with common proposed histories and optimizer snapshots."""
import io
import csv
from statistics import mean,stdev

import numpy as np
from . import runtime,cap_plan as p,accum_plan as a,moment_coupling as law
from .analysis import read
from .online_stats import serialize_records,scalar_panel
from .tail_effect import signs,holm

SUMMARY="next/caps/summary.json"


def unpack(task,i):
    run=read(p.path(task,i))
    seed=p.SEEDS[task][i]
    pair=p.PAIRS[i%3]
    spec=runtime.digest(runtime.ROOT/p.PROTO)
    assert run["spec"]==spec and run["pair"]==pair and run["seed"]==seed
    assert run["idx"]==i and run["task"]==task and run["complete"]
    assert run["checks"]["relative"]<1.e-5 and len(run["windows"])==p.STEPS
    meta=run["metadata"]
    assert meta["physical_devices"]==list(map(int,pair))
    assert [z["uuid"] for z in meta["gpus"]]==p.protocol()["physical"][pair]
    assert all(meta["sources"]["opd/"+k+".py"]==v for k,v in p.protocol()["code"].items())
    prior=None
    hits=0
    details=[]
    for j,(order,window) in enumerate(zip(p.routes(seed),run["windows"])):
        assert window["step"]==j+1 and window["order"]==list(order)
        assert prior is None or prior==window["before"]
        prior=window["after"]
        assert len(prior)==64 and prior!=window["before"]
        assert len(set(z["ids"] for z in window["arms"].values()))==1
        seen={}
        for loc,m in enumerate(order):
            z=window["arms"][m]
            assert z["step"]==j+1 and len(z["state"])==64 and len(z["wall"])==2
            assert z["seconds"]==max(z["wall"])>0 and min(z["wall"])>0
            cuts=a.cuts(law.draw(seed,j,p.CUT[m]))
            assert sum(cuts)<=(p.CUT[m] or 1024)
            assert cuts==[b["cut"] for b in z["micro"]]
            for b,row in enumerate(z["micro"]):
                assert row["draw"]==100000*seed+2*(4*j+b)
                assert 0<row["max_length"]<=cuts[b] and 32<=row["tokens"]<=32*row["max_length"]
                assert abs(row["mass"]-1.)<1.e-6 and 0<row["kl"]<1.e4
                key=(b,row["cut"])
                if key in seen:
                    hits+=1
                    assert seen[key]==row
                seen[key]=row
            details.append(dict(task=task,seed=seed,step=j+1,method=m,pair=pair,slot=loc,
                seconds=z["seconds"],planned=sum(cuts),full=cuts.count(256),
                tokens=sum(v["tokens"] for v in z["micro"]),
                length=sum(v["max_length"] for v in z["micro"]),norm=z["norm"],peak=z["peak_mib"]))
    assert len(details)==p.STEPS*3 and hits==run["hits"]
    rows=[]
    for m in p.ARMS:
        block=[v for v in details if v["method"]==m]
        assert all(sum(z["slot"]==k for z in block)==20 for k in range(3))
        dt=[v["seconds"] for v in block]
        plans=[v["planned"] for v in block]
        nt=sum(v["tokens"] for v in block)
        rows.append(dict(task=task,seed=seed,method=m,pair=pair,
             mean=mean(dt),maximum=max(dt),p95=sorted(dt)[56],sd=stdev(dt),cv=stdev(dt)/mean(dt),
             peak_mib=max(v["peak"] for v in block),tps=nt/sum(dt),tokens=nt/p.STEPS,
             mean_plan=mean(plans),max_plan=max(plans),miss=mean(int(v["full"]==0) for v in block),
             observed=mean(v["length"] for v in block)))
    return rows,details,hits


def evaluate(task):
    rows,detail=[],[]
    total=0
    for i in range(len(p.SEEDS[task])):
        z,v,hits=unpack(task,i)
        rows.extend(z)
        detail.extend(v)
        total+=hits
    grouped={k:[x for x in rows if x["method"]==k] for k in p.ARMS}
    keys=[k for k in rows[0] if k not in ("task","method","pair","seed")]
    means={k:{j:mean(z[j] for z in v) for j in keys} for k,v in grouped.items()}
    draws=np.random.default_rng(26122121).integers(12,size=(20000,12))
    contrast={}
    for m in p.ARMS[1:]:
        res={}
        for key in keys:
            x,y=[[z[key] for z in grouped[k]] for k in ("iid",m)]
            c=scalar_panel(x,y,draws)
            if key in ("p95","maximum"):
                c["sign"]=signs(c["delta_per_seed"])
            res[key]=c
        contrast[m]=res
    return dict(means=means,contrast=contrast,seeds=rows,agreements=total),detail


def aggregate():
    assert read(p.PROTO)==p.protocol()
    tasks={}
    clocks=[]
    for task in p.SEEDS:
        x,z=evaluate(task)
        tasks[task]=x
        clocks.extend(z)
    adj=holm({(k,m,v):x["contrast"][m][v]["sign"]["p"] for k,x in tasks.items()
                for m in p.ARMS[1:] for v in ("p95","maximum")})
    assert len(adj)==8
    for (k,m,v),value in adj.items():
        tasks[k]["contrast"][m][v]["sign"]["holm"]=value
    cert=read(p.MATH)
    summary=dict(spec=runtime.digest(runtime.ROOT/p.PROTO),tasks=tasks,
                 trials=len(clocks),micro=len(clocks)*4,states=len(clocks)//3,
                 agreements=sum(x["agreements"] for x in tasks.values()),
                 law=cert["plans"],max_relative=cert["worst_relative"])
    return serialize_records(summary),clocks


def snapshot():
    if not (runtime.ROOT/SUMMARY).is_file():
        return {}
    data=read(SUMMARY)
    assert read(p.PROTO)==p.protocol() and data["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    return data


def export(d,steps):
    from .cap_notes import article
    for name,rows in (("updates",steps),("seeds",[z for x in d["tasks"].values() for z in x["seeds"]])):
        s=io.StringIO()
        writer=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        runtime.save_text("next/caps/"+name+".csv",s.getvalue())
    runtime.save(SUMMARY,d)
    runtime.save_text("next/cap_training.md",article(d))
