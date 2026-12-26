"""Validate every replica and aggregate matched calls, without censoring any time."""
import csv
import io
from statistics import mean
import numpy as np

from . import runtime, replica_plan as p, mirrored
from .analysis import read, effect
from .online_stats import serialize_records
from .tail_effect import signs, holm


def inspect(i):
    raw=read(p.path(i))
    cfg=p.protocol()
    pair=p.s.PAIRS[i%3]
    seed=p.SEEDS[i]
    assert raw["complete"] and raw["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    assert (raw["idx"],raw["pair"],raw["seed"])==(i,pair,seed)
    meta=raw["metadata"]
    assert meta["physical_devices"]==list(map(int,pair))
    assert [x["uuid"] for x in meta["gpus"]]==cfg["physical"][pair]
    assert all(meta["sources"][k]==v for k,v in cfg["sources"].items())
    warm=raw["warm"]
    assert warm["head"]==warm["mirror"] and warm["mode"]=="stream_remote" and warm["cuts"]==cfg["cuts"]
    assert all(len(x)==64 for x in (*raw["inputs"],warm["head"],warm["packet"]))
    assert sum(x["tokens"] for x in raw["batches"])>=max(p.SIZES)
    assert [x["n"] for x in raw["cases"]]==p.sizes(i)
    trace=[]
    for j,case in enumerate(raw["cases"]):
        n=case["n"]
        rows=case["rows"]
        base=next(x for x in rows if x["mode"]=="single")
        assert len(rows)==p.REPS*len(p.MODES)
        for k,z in enumerate(rows):
            h,r=divmod(k,len(p.MODES))
            m=z["mode"]
            assert (h,m)==(z["repeat"],p.order(i+j,h)[r])
            assert z["count"]==p.fields(n,m) and z["head_bytes"]==sum(z["count"].values())
            assert z["ms"]==max(z["ranks"]) and len(z["ranks"])==2 and min(z["ranks"])>0
            assert len(z["peak_mib"])==2 and min(z["peak_mib"])>0
            assert 0<=z["kl"]<1.e5 and len(z["head"])==len(z["gradient"])==64
            assert (z["mirror"] is None if m=="single" else len(z["mirror"])==64)
            same=all(z[key]==base[key] for key in ("head","gradient","kl"))
            match=int(z["mirror"]==z["head"]) if m!="single" else -1
            trace.append(dict(seed=seed,pair=pair,n=n,mode=m,repeat=h,slot=r,ms=z["ms"],
                      head_bytes=z["head_bytes"],**z["count"],kl=z["kl"],max_diff=abs(z["kl"]-base["kl"]),
                      student=int(same),replica=match,teacher_peak=z["peak_mib"][0],student_peak=z["peak_mib"][1]))
    return trace


def analyze():
    assert p.protocol()==read(p.PROTO)
    rows=[z for i in range(12) for z in inspect(i)]
    draws=(np.random.default_rng(26120309).integers(4,size=(20000,3,4))*3+
           np.arange(3)[None,:,None]).reshape(20000,12)
    groups={}
    seeds=[]
    tests={}
    for n in p.SIZES:
        records=[z for z in rows if z["n"]==n]
        assert len(records)==12*len(p.MODES)*p.REPS
        totals={}
        metrics={}
        tests_here={}
        for m in p.MODES:
            values=[z for z in records if z["mode"]==m]
            by=[]
            for seed in p.SEEDS:
                block=[z for z in values if z["seed"]==seed]
                assert len(block)==p.REPS and sorted(z["slot"] for z in block)==list(range(len(p.MODES)))
                sec=sum(z["ms"] for z in block)/1.e3
                by.append((n*p.REPS,sec))
                seeds.append(dict(seed=seed,pair=block[0]["pair"],n=n,mode=m,seconds=sec,
                                  head_bytes=block[0]["head_bytes"],tps=n*p.REPS/sec,
                                  matched=sum(z["student"] for z in block)))
            totals[m]=np.array(by)
            metrics[m]=dict(head_bytes=values[0]["head_bytes"],mean_ms=mean(z["ms"] for z in values),
                         matched=sum(z["student"] for z in values),
                         mirrored=sum(z["replica"]==1 for z in values),
                         max_kl=max(z["max_diff"] for z in values),
                         teacher_peak=max(z["teacher_peak"] for z in values),
                         student_peak=max(z["student_peak"] for z in values))
        for j,(a,b) in enumerate(p.CONTRASTS):
            label=b+"-vs-"+a
            left,right=totals[a],totals[b]
            x=effect(left,right,draws)
            x["delta_ms"]=metrics[b]["mean_ms"]-metrics[a]["mean_ms"]
            x["payload_pct"]=100*(metrics[b]["head_bytes"]/metrics[a]["head_bytes"]-1)
            x["seeds"]=(100*(left[:,1]/right[:,1]-1.)).tolist()
            if n in p.PRIMARY and j<p.PAIRWISE:
                x["sign"]=signs(x["seeds"])
                tests[n,label]=x["sign"]["p"]
            tests_here[label]=x
        args=n,p.s.D,p.s.T,p.s.V,p.s.R
        groups[str(n)]=dict(metrics=metrics,contrasts=tests_here,
              matched=sum(x["student"] for x in records),mirrored=sum(x["replica"]==1 for x in records),
              joint=mirrored.price(*args),ordinary=mirrored.price(*args,mirror="frozen"))
    assert len(tests)==16
    for (n,k),v in holm(tests).items():
        groups[str(n)]["contrasts"][k]["sign"]["holm"]=v
    return serialize_records(dict(sizes=groups,spec=runtime.digest(runtime.ROOT/p.PROTO),
              cases=len(p.SIZES)*len(p.SEEDS),calls=len(rows),matched=sum(z["student"] for z in rows),
              mirrored=sum(z["replica"]==1 for z in rows),expected=sum(z["mode"]!="single" for z in rows),
              seeds=seeds)),rows


def export(d,trace):
    from .replica_notes import article
    for name,rows in (("calls",trace),("seeds",d["seeds"])):
        f=io.StringIO()
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        runtime.save_text("next/replica/"+name+".csv",f.getvalue())
    runtime.save_text("next/replica_training.md",article(d))
    runtime.save(p.SUMMARY,d)


def snapshot():
    if not (runtime.ROOT/p.SUMMARY).is_file():
        return {}
    d=read(p.SUMMARY)
    assert read(p.PROTO)==p.protocol() and d["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    return d
