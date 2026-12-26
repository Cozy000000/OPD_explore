"""Measure the price of a faster single-device control and numerical changes across training."""
import csv
import io
import json
from collections import Counter
from statistics import mean,median
import numpy as np

from . import runtime, contract_plan as p, stream_results as sr, direction_results as dr
from .analysis import read,effect
from .online_stats import paired_questions,serialize_records,scalar_panel
from .tail_effect import signs,holm


def meta(z,task,i,seed):
    pair=p.s.PAIRS[i%3]
    assert z["spec"]==runtime.digest(runtime.ROOT/p.PROTO) and z["complete"]
    assert (z["task"],z["idx"],z["pair"],z["seed"])==(task,i,pair,seed)
    meta=z["metadata"]
    assert meta["physical_devices"]==list(map(int,pair))
    assert [x["uuid"] for x in meta["gpus"]]==p.protocol()["physical"][pair]
    assert all(meta["sources"][k]==v for k,v in p.protocol()["sources"].items())


def checked(z,mode,plan):
    assert z["mode"]==mode and z["cuts"]==plan and z["tokens"]==sum(z["responses"])
    assert len(z["responses"])==p.s.BATCH and 1<=min(z["responses"])<=max(z["responses"])<=p.s.LIMIT
    assert z["seconds"]==max(z["wall"]) and min(z["wall"])>0 and len(z["wall"])==2
    assert len(z["peak_mib"])==2 and min(z["peak_mib"])>0 and 0<=z["kl"]<1.e5
    assert z["token_bytes"]>0 and all(len(z[h])==64 for h in sr.HASHES)
    if mode.endswith("dual"):
        assert z["mirror"]==z["head"] and z["count"]==p.dual.fields(z["tokens"],"dual")
        assert z["prefix"]==p.dual.split(z["tokens"]) and z["head_bytes"]==sum(z["count"].values())
    else:
        assert z["mirror"] is None and z["head_bytes"]==p.s.bytes_head(z["tokens"],False)


def draws():
    return (np.random.default_rng(4126229).integers(4,size=(20000,3,4))*3+
            np.arange(3)[None,:,None]).reshape(20000,12)


def paired(task):
    clocks=[]
    deltas=[]
    seeds=[]
    counts=Counter()
    for i,seed in enumerate(p.PAIRED[task]):
        src=read(p.path(task,i,None,"paired"))
        meta(src,task,i,seed)
        assert len(src["records"])==p.TRIALS
        start=dict(task=task,pair=src["pair"],seed=seed)
        begin=len(clocks)
        for j,point in enumerate(src["records"]):
            assert point["index"]==j and point["seed"]==seed*10000+j
            rows=point["rows"]
            assert [x["mode"] for x in rows]==p.order(i,j)
            by={x["mode"]:x for x in rows}
            a=by["full_local"]
            assert all(z["packet"]==a["packet"] and z["student"]==a["student"] for z in rows)
            for prec in p.PRECISIONS:
                counts[prec]+=int(sr.equal(by[prec+"_local"],by[prec+"_dual"]))
            counts["common_head"]+=int(all(all(a[field]==z[field] for field in
                                        ("teacher","tokens","kl","head")) for z in rows))
            for k,z in enumerate(rows):
                checked(z,z["mode"],p.protocol()["cuts"][task])
                clocks.append(dict(**start,step=j+1,slot=k,mode=z["mode"],tokens=z["tokens"],seconds=z["seconds"],
                       head_bytes=z["head_bytes"],teacher_peak=z["peak_mib"][0],student_peak=z["peak_mib"][1],
                       matched=int(sr.equal(z,a))))
            for m in ("two","one"):
                q=point["errors"][m]
                assert q["elements"]==a["tokens"]*p.s.D and 0<=q["different"]<=q["elements"]
                row=dict(**start,step=j+1,precision=m,different=q["different"],elements=q["elements"])
                for name in ("hidden","body","step"):
                    detail=q[name]
                    assert detail["rel_l2"]>=0 and abs(detail["cosine"])<=1.0000001 and detail["ref_norm"]>0
                    row[name+"_rel"]=detail["rel_l2"]
                    row[name+"_cos"]=detail["cosine"]
                deltas.append(row)
        for mode in p.MODES:
            block=[z for z in clocks[begin:] if z["mode"]==mode]
            assert len(block)==p.TRIALS and Counter(z["slot"] for z in block)=={j:4 for j in range(6)}
            seeds.append(dict(**start,mode=mode,tokens=sum(x["tokens"] for x in block),
                              seconds=sum(x["seconds"] for x in block),matched=sum(x["matched"] for x in block)))
    metrics={}
    numerics={}
    totals={}
    for m in p.MODES:
        rows=[x for x in seeds if x["mode"]==m]
        totals[m]=np.array([[x["tokens"],x["seconds"]] for x in rows])
        n,sec=totals[m].sum(0)
        metrics[m]=dict(tps=n/sec,tokens=int(n),seconds=sec,mean_ms=sec*1.e3/(12*p.TRIALS),
                       matches=sum(x["matched"] for x in rows),
                       peak_mib=max(max(z["teacher_peak"],z["student_peak"]) for z in clocks if z["mode"]==m))
    for m in ("one","two"):
        block=[z for z in deltas if z["precision"]==m]
        numerics[m]=dict(different=sum(z["different"] for z in block),elements=sum(z["elements"] for z in block))
        for key in ("hidden","body","step"):
            x=[z[key+"_rel"] for z in block]
            numerics[m][key]=dict(median=median(x),p95=float(np.percentile(x,95)),max=max(x),
                                   min_cos=min(z[key+"_cos"] for z in block))
    contrasts={}
    indices=draws()
    for j,(a,b) in enumerate(p.CONTRASTS):
        left,right=totals[a],totals[b]
        assert (left[:,0]==right[:,0]).all()
        z=effect(left,right,indices)
        z["delta_ms"]=metrics[b]["mean_ms"]-metrics[a]["mean_ms"]
        z["seeds"]=(100*(left[:,1]/right[:,1]-1)).tolist()
        if j<p.PRIMARY:
            z["sign"]=signs(z["seeds"])
        contrasts[b+"-vs-"+a]=z
    return dict(equal=dict(counts),numerics=numerics,metrics=metrics,contrasts=contrasts,seeds=seeds),clocks,deltas


def evaluate(task):
    table=[]
    y={m:[] for m in p.FITS}
    labels=([dr.answer(r["answer"]) for r in map(json.loads,dr.TEST.read_text().splitlines())]
             if task=="gsm" else [r["label"] for r in dr.partition()[0]["test"]])
    for i,seed in enumerate(p.SEEDS[task]):
        base=None
        for m in p.FITS:
            a,b=[read(p.path(task,i,m,k)) for k in ("train","score")]
            for z in (a,b):
                meta(z,task,i,seed)
                assert z["method"]==m
            assert a["order"]==list(p.route(i)) and a["adapter"]==b["adapter"]
            assert runtime.digest(runtime.ROOT/a["adapter"]["path"])==a["adapter"]["sha256"]
            hist=a["updates"]
            assert len(hist)==p.STEPS
            for row in hist:
                checked(row,m,p.protocol()["cuts"][task])
            first=a["initial"],hist[0]["packet"],hist[0]["student"],hist[0]["teacher"],hist[0]["kl"]
            if base is None:
                base=first
            assert base==first
            for field in ("prompts","n","reference"):
                assert a["initial"][field]==a["final"][field]
            ok,detail=dr.score(task,b,labels)
            y[m].append(ok)
            nt=sum(x["tokens"] for x in hist)
            elapsed=sum(x["seconds"] for x in hist)
            table.append(dict(task=task,method=m,seed=seed,pair=a["pair"],tokens=nt,seconds=elapsed,tps=nt/elapsed,
              fixed=a["final"]["kl"],nll=a["final"]["nll"],initial_kl=a["initial"]["kl"],
              initial_nll=a["initial"]["nll"],accuracy=mean(ok),**detail))
    means={}
    comp={}
    indices=draws()
    for m in p.FITS:
        rows=[x for x in table if x["method"]==m]
        means[m]={k:mean(z[k] for z in rows) for k in rows[0] if k not in ("task","method","seed","pair")}
        means[m]["pooled_tps"]=sum(x["tokens"] for x in rows)/sum(x["seconds"] for x in rows)
    for m in p.FITS[1:]:
        panel={}
        for name in ("fixed","nll","accuracy"):
            a,b=[[x[name] for x in table if x["method"]==mode] for mode in (p.FITS[0],m)]
            z=scalar_panel(a,b,indices)
            if name=="accuracy":
                q=paired_questions(y[p.FITS[0]],y[m])
                assert abs(q["delta"]-z["delta"])<1.e-12
                z["ci95"]=q["ci95"]
                z["switches"]=[q["wins"],q["losses"]]
            z["sign"]=signs(z["delta_per_seed"])
            panel[name]=z
        comp[m]=panel
    return dict(items=len(labels),rows=table,means=means,comparisons=comp)


def analyze():
    assert p.protocol()==read(p.PROTO)
    tasks={}
    detail=dict(calls=[],errors=[],seeds=[],fits=[])
    perf={}
    end={}
    for k in p.TASKS:
        a,times,delta=paired(k)
        b=evaluate(k)
        tasks[k]=dict(paired=a,fits=b)
        detail["calls"].extend(times)
        detail["seeds"].extend(a["seeds"])
        detail["errors"].extend(delta)
        detail["fits"].extend(b["rows"])
        for name,x in a["contrasts"].items():
            if "sign" in x:
                perf[k,name]=x["sign"]
        for m,v in b["comparisons"].items():
            for name,q in v.items():
                end[k,m,name]=q["sign"]
    for family in (perf,end):
        assert len(family)==12
        for key,z in holm({k:v["p"] for k,v in family.items()}).items():
            family[key]["holm"]=z
    count=len(detail["fits"])
    return serialize_records(dict(spec=runtime.digest(runtime.ROOT/p.PROTO),tasks=tasks,
          calls=len(detail["calls"]),states=len(detail["calls"])//6,fits=count,updates=count*p.STEPS,
          answers=sum(len(q["fits"]["rows"])*q["fits"]["items"] for q in tasks.values()))),detail


def export(d,rows):
    from .contract_notes import article
    for name,values in rows.items():
        f=io.StringIO()
        writer=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)
        runtime.save_text("next/contraction/"+name+".csv",f.getvalue())
    runtime.save_text("next/contraction_training.md",article(d))
    runtime.save(p.SUMMARY,d)


def snapshot():
    if not (runtime.ROOT/p.SUMMARY).is_file():
        return {}
    d=read(p.SUMMARY)
    assert read(p.PROTO)==p.protocol() and d["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    return d
