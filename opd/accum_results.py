"""Check every optimizer boundary and compute paired differences in variability."""
from statistics import mean,stdev
import csv
import io
import json

import numpy as np
from . import accum_plan as p,runtime
from .analysis import read
from .direction_results import score
from .math_tasks import partition
from .online_stats import serialize_records,paired_questions,scalar_panel
from .quality import answer,TEST
from .tail_effect import signs,holm

SUMMARY="next/accum_train/summary.json"


def measure(row):
    window=row["updates"]
    dt=[y["seconds"] for y in window]
    plans=[sum(z["cut"] for z in y["micro"]) for y in window]
    lengths=[sum(z["max_length"] for z in y["micro"]) for y in window]
    work=[sum(z["tokens"] for z in y["micro"]) for y in window]
    return dict(mean=mean(dt),p95=sorted(dt)[94],cv=stdev(dt)/mean(dt),sd=stdev(dt),
        mean_plan=mean(plans),sd_plan=stdev(plans),sd_max_length=stdev(lengths),
        mean_max_length=mean(lengths),mean_tokens=mean(work),sd_tokens=stdev(work),
        omitted=mean(int(not any(z["cut"]==256 for z in y["micro"])) for y in window),
        actual256=mean(int(any(z["max_length"]==256 for z in y["micro"])) for y in window),
        seconds=sum(dt),tps=sum(work)/sum(dt),peak_mib=max(y["peak_mib"] for y in window),
        fixed=row["final"]["fixed_kl"],fresh=row["final"]["kl"],tail=row["final"]["tail_kl"],
        nll=row["final"]["answer_nll"],control=row["checks"]["relative"])


def check_one(task,i,arm,ids):
    x,y=[read(p.path(task,i,arm,kind)) for kind in ("train","score")]
    pair=p.PAIRS[i%3]
    spec=runtime.digest(runtime.ROOT/p.PROTO)
    for d in (x,y):
        assert d["spec"]==spec and d["pair"]==pair and d["idx"]==i
        assert d["seed"]==p.SEEDS[task][i] and d["task"]==task and d["method"]==arm and d["complete"]
        meta=d["metadata"]
        assert meta["physical_devices"]==list(map(int,pair))
        assert [z["uuid"] for z in meta["gpus"]]==p.protocol()["physical"][pair]
        assert all(meta["sources"]["opd/"+k+".py"]==v for k,v in p.protocol()["code"].items())
    assert x["adapter"]==y["adapter"]
    assert runtime.digest(runtime.ROOT/x["adapter"]["path"])==x["adapter"]["sha256"]
    assert x["order"]==list(p.order(i))
    assert len(x["updates"])==p.STEPS and x["checks"]["relative"]<1.e-5
    assert x["initial"]["fixed_tokens"]==x["final"]["fixed_tokens"]
    assert x["initial"]["tail_tokens"]==x["final"]["tail_tokens"]
    assert x["initial"]["prompts"]==x["final"]["prompts"]==128
    for j,r in enumerate(x["updates"]):
        assert r["step"]==j+1 and len(r["state"])==64 and len(r["wall"])==2
        assert r["seconds"]==max(r["wall"])>0 and min(r["wall"])>0
        assert r["ids"]==p.signature(ids[j])
        cuts=p.cuts(p.choices(x["seed"],j,arm))
        assert cuts==[z["cut"] for z in r["micro"]]
        if arm=="stratified":
            assert sum(cuts) in (712,713) and cuts.count(256)==1
        for b,m in enumerate(r["micro"]):
            assert m["draw"]==100000*x["seed"]+2*(4*j+b)
            assert len(m["ids"])==2 and min(map(len,m["ids"]))==64
            assert 0<m["max_length"]<=m["cut"] and 0<=m["truncated"]<=32
            assert 32<=m["tokens"]<=32*m["max_length"]
            assert abs(m["mass"]-1)<1.e-6 and 0<m["kl"]<1.e4
    return x,y


def task_table(task):
    gsm=task=="gsm"
    labels=([answer(z["answer"]) for z in map(json.loads,TEST.read_text().splitlines())]
            if gsm else [z["label"] for z in partition()[0]["test"]])
    assert all(z is not None for z in labels)
    n_train=(len(runtime.DATASET.read_text().splitlines())-128 if gsm else len(partition()[0]["train"]))
    data=type("Prompts",(),{"train":list(range(n_train))})
    rows=[]
    dt=[]
    pred={a:[] for a in p.ARMS}
    for i,seed in enumerate(p.SEEDS[task]):
        ids=p.prompts(data,seed)
        left=None
        for arm in p.ARMS:
            x,y=check_one(task,i,arm,ids)
            start=(x["initial"],x["initial_sha"])
            if left is None:
                left=start
            assert start==left
            binary,extras=score(task,y,labels)
            pred[arm].append(binary)
            meta=dict(task=task,seed=seed,method=arm,pair=x["pair"],first=int(arm==p.order(i)[0]))
            rows.append(dict(**meta,**measure(x),accuracy=mean(binary),**extras))
            dt.extend(dict(**meta,step=z["step"],seconds=z["seconds"],grad_norm=z["norm"],
                        planned=sum(v["cut"] for v in z["micro"]),
                        tokens=sum(v["tokens"] for v in z["micro"]),
                        full=sum(v["cut"]==256 for v in z["micro"]),
                        max_length_sum=sum(v["max_length"] for v in z["micro"])) for z in x["updates"])
    main={a:[z for z in rows if z["method"]==a] for a in p.ARMS}
    means={}
    keys=[z for z in rows[0] if z not in meta]
    for arm,block in main.items():
        means[arm]={k:mean(z[k] for z in block) for k in keys}
    draws=np.random.default_rng(26122119).integers(12,size=(20000,12))
    contrast={}
    for key in keys:
        a,b=[[z[key] for z in main[m]] for m in p.ARMS]
        c=scalar_panel(a,b,draws)
        if key in ("cv","p95"):
            c["sign"]=signs(c["delta_per_seed"])
        if key=="accuracy":
            panel=paired_questions(*(pred[m] for m in p.ARMS))
            assert abs(panel["delta"]-c["delta"])<1.e-12
            c["ci95"]=panel["ci95"]
            c["switches"]=[panel["wins"],panel["losses"]]
        contrast[key]=c
    return dict(items=len(labels),seeds=rows,means=means,contrast=contrast,
               max_error=max(r["control"] for r in rows)),dt


def aggregate():
    assert read(p.PROTO)==p.protocol()
    tasks={}
    upd=[]
    for task in p.TASKS:
        tasks[task],dt=task_table(task)
        upd.extend(dt)
    adjusted=holm({(k,m):x["contrast"][m]["sign"]["p"] for k,x in tasks.items() for m in ("cv","p95")})
    for (k,m),q in adjusted.items():
        tasks[k]["contrast"][m]["sign"]["holm"]=q
    fits=sum(len(x["seeds"]) for x in tasks.values())
    return serialize_records(dict(spec=runtime.digest(runtime.ROOT/p.PROTO),runs=fits,
         updates=len(upd),micro=p.COUNT*len(upd),tasks=tasks,
         answers=sum(x["items"]*len(x["seeds"]) for x in tasks.values()))),upd


def snapshot():
    if not (runtime.ROOT/SUMMARY).is_file():
        return {}
    d=read(SUMMARY)
    assert d["spec"]==runtime.digest(runtime.ROOT/p.PROTO) and p.protocol()==read(p.PROTO)
    return d


def export(d,steps):
    from .accum_notes import article
    for name,rows in (("updates",steps),("seeds",[z for x in d["tasks"].values() for z in x["seeds"]])):
        s=io.StringIO()
        writer=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        runtime.save_text("next/accum_train/"+name+".csv",s.getvalue())
    runtime.save(SUMMARY,d)
    runtime.save_text("next/accum_training.md",article(d))
