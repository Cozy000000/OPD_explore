"""Validate paired timing records and independent training across both placements."""
from itertools import product
from statistics import mean, median
import csv
import io
import math

import numpy as np

from . import runtime,stream_plan as p
from .analysis import read


PATH="next/stream/summary.json"
NAMES=dict(gsm="GSM8K",math="MATH 整数")
ROUTES=dict(post_local="整段学生算",post_remote="整段教师算",replay_remote="分块结束后算",
    stream_local="流水学生算",stream_remote="流水教师算",regular_remote="固定间隔教师算")
HASHES=("packet","student","teacher","gradient","head","body")
FIELDS=(*HASHES,"kl","tokens")


def equal(a,b):
    return all(a[k]==b[k] for k in FIELDS)


def same(items):
    return all(equal(v,items[0]) for v in items)


def checked(row,mode,plan):
    n=row["tokens"]
    assert row["mode"]==mode and row["cuts"]==list(p.path(mode,plan))
    assert row["seconds"]==max(row["wall"]) and min(row["wall"])>0
    assert len(row["wall"])==len(row["peak_mib"])==2 and min(row["peak_mib"])>0
    assert len(row["responses"])==p.BATCH and sum(row["responses"])==n
    assert 1<=min(row["responses"])<=max(row["responses"])<=p.LIMIT
    assert all(len(row[k])==64 for k in HASHES)
    assert row["token_bytes"]>0 and row["kl"]>0 and math.isfinite(row["kl"])
    remote=mode.endswith("remote")
    assert row["head_bytes"]==p.bytes_head(n,remote)
    assert row["mirror"]==(row["head"] if remote else None)


def metadata(rec,task,pair):
    meta=rec["metadata"]
    spec=p.protocol()
    assert rec["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    assert meta["physical_devices"]==list(map(int,pair))
    assert [g["uuid"] for g in meta["gpus"]]==spec["physical"][pair]
    assert all(meta["sources"][k]==v for k,v in spec["code"].items())
    if "trials" in rec:
        assert rec["task"]==task and rec["pair"]==pair and rec["complete"]
        assert rec["design"]==runtime.digest(runtime.ROOT/p.DESIGN)


def seed_summary(task,idx,design):
    seed=p.SEEDS[task][idx]
    pair=p.PAIRS[idx//2]
    plan=design["tasks"][task]["cuts"]
    rec=read(p.ROOT/f"run_{task}_{pair}_{seed}.json")
    metadata(rec,task,pair)
    assert rec["seed"]==seed and rec["idx"]==idx and rec["cuts"]==plan
    assert [x["method"] for x in rec["trials"]]==p.run_order(idx)
    follow={x["method"]:x for x in rec["trials"]}
    valid={}
    bank=None
    for mode,x in follow.items():
        assert len(x["updates"])==p.STEPS and x["seed"]==seed
        assert [s["step"] for s in x["checkpoints"]]==list(p.CHECKS)
        assert x["bracket_ns"][0]<x["bracket_ns"][1]
        for r in x["updates"]:
            checked(r,mode,plan)
        for a in x["checkpoints"]:
            if bank is None:
                bank=(a["prompts"],a["n"])
            assert (a["prompts"],a["n"])==bank and a["n"]>=p.FIXED
        valid[mode]=[a["kl"] for a in x["checkpoints"]]
    assert len({v[0] for v in valid.values()})==1
    a,b,c=[follow[k]["updates"] for k in p.FOLLOW]
    checks=dict(mirrors=sum(r["mirror"]==r["head"] for r in a),
          stable=sum(equal(x,y) for x,y in zip(a,b)),
          full_stable=sum(equal(x,y) for x,y in zip(a,c)),
          first_full_change=next((j for j,(x,y) in enumerate(zip(a,c),1) if not equal(x,y)),0),
          paired=0,full_match=0,teacher_match=0,backbone_match=0,packet_match=0)
    if checks["stable"]==p.STEPS:
        assert valid[p.FOLLOW[0]]==valid[p.FOLLOW[1]]
    grouped={k:[] for k in p.ARMS}
    errors=[]
    paired=follow["stream_remote"]["paired"]
    assert len(paired)==p.HOLD
    for j,z in enumerate(paired):
        assert j==z["index"] and [r["mode"] for r in z["routes"]]==p.arms(j,idx)
        steps={r["mode"]:r for r in z["routes"]}
        assert len({r["packet"] for r in steps.values()})==1
        assert len({r["student"] for r in steps.values()})==1
        assert steps["stream_remote"]==a[j]
        for name,r in steps.items():
            checked(r,name,plan)
            grouped[name].append(r)
        base,remote,offline,local,stream,regular=[steps[k] for k in p.ARMS]
        checks["paired"]+=int(equal(base,remote) and same([offline,local,stream]))
        checks["full_match"]+=int(equal(base,stream))
        checks["teacher_match"]+=int(base["teacher"]==stream["teacher"])
        checks["backbone_match"]+=int(base["body"]==stream["body"])
        checks["packet_match"]+=int(len({r["packet"] for r in z["routes"]})==1)
        assert set(z["errors"])=={"teacher","hidden_gradient","a","b","backbone"}
        assert all(v["rel_l2"]>=0 and v["ref_norm"]>0 for v in z["errors"].values())
        errors.append({k:v["rel_l2"] for k,v in z["errors"].items()})
    stats={}
    for mode,values in grouped.items():
        total=sum(x["seconds"] for x in values)
        tokens=sum(x["tokens"] for x in values)
        stats[mode]=dict(seconds=total,tokens=tokens,rate=tokens/total,
            head=sum(x["head_bytes"] for x in values),inputs=sum(x["token_bytes"] for x in values),
            peak=max(max(x["peak_mib"]) for x in values),
            smaller=sum(x["head_bytes"]<p.bytes_head(x["tokens"],False) for x in values))
    return dict(pair=pair,seed=seed,checks=checks,validation=valid,paired=stats,
        max_error={k:max(x[k] for x in errors) for k in errors[0]},
        mean_error={k:mean(x[k] for x in errors) for k in errors[0]})


def ci(x):
    return list(map(float,np.percentile(x,[2.5,97.5])))


def task_summary(task,design):
    spec=p.protocol()
    seeds=[seed_summary(task,i,design) for i in range(len(spec["seeds"][task]))]
    counts={k:sum(x["checks"][k] for x in seeds)
            for k in seeds[0]["checks"] if k!="first_full_change"}
    route={}
    N=len(seeds)*p.HOLD
    for m in p.ARMS:
        z=[x["paired"][m] for x in seeds]
        time=sum(r["seconds"] for r in z)
        words=sum(r["tokens"] for r in z)
        head=sum(r["head"] for r in z)
        messages=sum(r["inputs"] for r in z)
        route[m]=dict(seconds=time,tokens=words,tps=words/time,ms=1000*time/N,
                   head_mib=head/N/2**20,input_kib=messages/N/2**10,total_bytes=head+messages,
                   smaller=sum(r["smaller"] for r in z),peak_mib=max(r["peak"] for r in z))
    assert len({z["tokens"] for z in route.values()})==1
    draws=np.asarray(list(product(range(len(seeds)),repeat=len(seeds))))
    comparisons=[]
    for cand,base in spec["comparisons"]:
        a,b=[np.asarray([z["paired"][k]["seconds"] for z in seeds]) for k in (cand,base)]
        bounds=ci(100*(b[draws].sum(1)/a[draws].sum(1)-1))
        comparisons.append(dict(candidate=cand,reference=base,gain=100*(b.sum()/a.sum()-1),
             ci=bounds,above_five=bounds[0]>5.,wins=int((a<b).sum()),by_seed=list(100*(b/a-1)),
             byte_change=100*(route[cand]["total_bytes"]/route[base]["total_bytes"]-1),
             head_change=100*(route[cand]["head_mib"]/route[base]["head_mib"]-1)))
    vals={k:[mean(s["validation"][k][i] for s in seeds) for i in range(len(p.CHECKS))] for k in p.FOLLOW}
    d=np.array([x["validation"]["stream_remote"][-1]-x["validation"]["post_local"][-1] for x in seeds])
    validation=dict(paths=vals,delta=float(d.mean()),ci=ci(d[draws].mean(1)),lower=int(sum(d<0)))
    pilot=[read(p.ROOT/f"pilot_{k}_{task}.json") for k in p.PAIRS]
    for k,group in zip(p.PAIRS,pilot):
        metadata(group,task,k)
        for trial in group["records"]:
            assert all(median(v)==trial["service_ms"][name] and len(v)==2
                       for name,v in trial["clock_ms"].items())
    return dict(seeds=seeds,checks=counts,steps=N,draws=len(draws),route=route,
                comparisons=comparisons,validation=validation,
                max_error={k:max(s["max_error"][k] for s in seeds) for k in seeds[0]["max_error"]},
                mean_error={k:mean(s["mean_error"][k] for s in seeds) for k in seeds[0]["mean_error"]},
                cache_mib=max(x["kv_bytes"] for trial in pilot for x in trial["records"])/2**20)


def summary():
    assert read(p.PROTO)==p.protocol()
    design=read(p.DESIGN)
    assert design==p.select()
    tasks={task:task_summary(task,design) for task in p.SEEDS}
    fits=sum(len(x["seeds"]) for x in tasks.values())*len(p.FOLLOW)
    paired=sum(x["steps"] for x in tasks.values())
    return dict(design=design,tasks=tasks,complete=True,fits=fits,steps=fits*p.STEPS,
               paired=paired,calls=fits*p.STEPS+paired*(len(p.ARMS)-1),
               matched=sum(x["checks"]["stable"] for x in tasks.values()),
               mirror=sum(x["checks"]["mirrors"] for x in tasks.values())+paired*3,
               verified=sum(x["checks"]["paired"] for x in tasks.values()))


def export(d):
    from .stream_notes import section
    from .next_report import mdtable
    rows=[]
    for k,v in d["tasks"].items():
        for s in v["seeds"]:
            for name,row in s["paired"].items():
                rows.append(dict(task=k,seed=s["seed"],pair=s["pair"],route=name,**row,**s["checks"]))
    stream=io.StringIO()
    out=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    runtime.save_text("next/stream/seeds.csv",stream.getvalue())
    runtime.save(PATH,d)
    parts=section(d,mdtable)
    parts[0]="# 在生成完成前启动教师，跨步训练可更新的输出头"
    runtime.save_text("next/stream_training.md","\n\n".join(parts)+"\n")


def snapshot():
    if not (runtime.ROOT/PATH).is_file():
        return {}
    result=read(PATH)
    assert result==summary()
    return result
