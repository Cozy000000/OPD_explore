"""Compare two response caps on each single greedy trajectory. Never drop a mismatch."""
from collections import Counter
from statistics import mean
import csv
import io

import numpy as np

from . import runtime,answer_length as cfg,direction_plan as plan
from .analysis import read
from .math_tasks import partition
from .online_stats import paired_questions,serialize_records
from .tail_effect import signs,holm


def scores(i,method,old,labels):
    x=read(cfg.name(i,method))
    pair=plan.PAIRS[i%3]
    assert x["spec"]==runtime.digest(runtime.ROOT/cfg.PROTOCOL)
    assert x["complete"] and x["idx"]==i and x["method"]==method and x["pair"]==pair
    assert x["adapter"]==old["adapter"] and x["source"]==old["source"] and x["seed"]==old["seed"]
    assert x["metadata"]["physical_devices"]==list(map(int,pair))
    assert [k["uuid"] for k in x["metadata"]["gpus"]]==cfg.protocol()["physical"][pair]
    assert all(x["metadata"]["sources"][k]==v for k,v in cfg.protocol()["source"].items())
    assert len(x["rows"])==len(old["rows"])==len(labels)==1024
    cols=[]
    c=Counter()
    for j,(r,v) in enumerate(zip(old["rows"],x["rows"],strict=True)):
        key,a,n,e,b,l,m,ended,d,s,u,rep=v
        assert key==j==r[0] and (0<n<=512 and (e or n==512)) and (0<m<=1024 and (ended or m==1024))
        assert s==int(b==labels[j]) and u==int(l==labels[j]) and rep==int(a==labels[j])
        assert 0<=d<=512 and (m>512 or l==b)
        done=int(ended and m<=512)
        if not d:
            assert (n,e,a)==(min(512,m),done,b)
        c["rows"]+=1
        c["full_slot_mismatch"]+=int(d>0)
        c["replay_fields_mismatch"]+=int([a,rep,n,e]!=r[1:5])
        c["prefix_fields_mismatch"]+=int([b,s,min(512,m),done]!=r[1:5])
        c["prefix_hit_mismatch"]+=int(s!=r[2])
        c["first_256"]+=int(0<d<=256)
        cols.append([s,u,done,ended,m,r[2]])
    return np.asarray(cols,dtype=int),c


def series(task,method,labels):
    counts=Counter()
    seeds=[]
    tables=[]
    for i,seed in enumerate(plan.SEEDS[task]):
        x=read(plan.path(task,i,method,"score"))
        assert x["seed"]==seed and x["method"]==method
        if task=="gsm":
            rows=np.asarray([[y[2],z[2],y[4],z[4],z[3],y[2]]
                   for y,z in zip(x["prefix256"],x["rows"],strict=True)],dtype=int)
            assert len(rows)==1319
        else:
            rows,c=scores(i,method,x,labels)
            counts.update(c)
        short,long,early,done,length,original=rows.T
        loss=int((long<short).sum())
        gain=int((long>short).sum())
        assert np.logical_or(early==0,long==short).all()
        assert gain-loss==long.sum()-short.sum()
        seeds.append(dict(task=task,method=method,seed=seed,n=len(rows),
                 short_hits=short.sum(),long_hits=long.sum(),gain=gain,loss=loss,
                 archive=original.mean(),short=short.mean(),long=long.mean(),net=(long-short).mean(),
                 capped_short=1-early.mean(),capped_long=1-done.mean(),mean_length=length.mean(),
                 strict_short=(short*early).mean(),strict_long=(long*done).mean()))
        tables.append(rows)
    mean_data={k:mean(float(row[k]) for row in seeds) for k in seeds[0]
               if k not in ("task","method","seed","n")}
    return np.stack(tables),counts,seeds,mean_data


def analyze():
    assert read(cfg.PROTOCOL)==cfg.protocol()
    prior=read("next/directions/summary.json")
    labels=[r["label"] for r in partition()[0]["test"]]
    anchors={}
    for name in ("initial","teacher"):
        x=read(f"next/math/{name}-1024.json")
        assert x["source"]==read("next/math_protocol.json")["splits"]["test"]["digest"]
        anchors[name]=dict(short=x["correct_512"]/1024,long=x["correct"]/1024,capped_long=x["truncated"]/1024)
    tasks={}
    family={}
    checks=Counter()
    examples=0
    for task,(lo,hi) in cfg.CUTS.items():
        means={}
        rows=[]
        arrays={}
        for m in plan.ARMS:
            data,count,seed_values,avg=series(task,m,labels)
            checks.update(count)
            rows+=seed_values
            means[m]=avg
            examples+=data.shape[0]*data.shape[1]
            a,b,e,f,_,orig=data.transpose(2,0,1)
            arrays[m]=dict(archive=orig,short=a,long=b,net=b-a,strict=a*e,strict_long=b*f,
                         strict_net=b*f-a*e,censor=1-e,censor_long=1-f)
        base=arrays["reverse"]
        effects={}
        for m in ("mixed","forward"):
            records={}
            for metric,v in arrays[m].items():
                z=paired_questions(base[metric],v)
                if metric=="net" or (task=="math" and metric=="long"):
                    z["sign"]=signs(z["per_seed"])
                    family[f"{task}-{m}-{metric}"]=z["sign"]
                records[metric]=z
            assert abs(records["archive"]["delta"]-
                       prior["tasks"][task]["primary"][m+"_accuracy"]["delta"])<1.e-12
            assert abs(records["long"]["delta"]-records["short"]["delta"]-records["net"]["delta"])<1.e-12
            effects[m]=records
        tasks[task]=dict(cuts=[lo,hi],seeds=rows,means=means,contrasts=effects)
    adjusted=holm({k:z["p"] for k,z in family.items()})
    for k,z in family.items():
        z["holm"]=adjusted[k]
    assert checks["rows"]==36864
    return serialize_records(dict(checked=dict(checks),new_answers=checks["rows"]*2,pairs=examples,
                                  tasks=tasks,adjusted=adjusted,anchors=anchors,
                                  spec=runtime.digest(runtime.ROOT/cfg.PROTOCOL)))


def export(x):
    from .answer_notes import article
    rows=[r for v in x["tasks"].values() for r in v["seeds"]]
    buff=io.StringIO()
    writer=csv.DictWriter(buff,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    runtime.save_text(cfg.ROOT+"/seeds.csv",buff.getvalue())
    runtime.save_text("next/length_sensitivity.md",article(x))
    runtime.save(cfg.SUMMARY,x)


def snapshot():
    if not (runtime.ROOT/cfg.SUMMARY).is_file():
        return {}
    x=read(cfg.SUMMARY)
    assert read(cfg.PROTOCOL)==cfg.protocol() and x["spec"]==runtime.digest(runtime.ROOT/cfg.PROTOCOL)
    return x
