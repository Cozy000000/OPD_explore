"""Paired, unfiltered inference for the frozen-head width control."""
from collections import Counter
import csv
import io
from statistics import mean, median

import numpy as np

from . import runtime, width_plan as p
from .analysis import read, effect
from .online_stats import serialize_records
from .tail_effect import holm, signs


def equal(a,b):
    return all(a[k]==b[k] for k in p.CHECKS)


def paired_time(row):
    assert len(row["ranks"])==2 and min(row["ranks"])>0
    assert row["ms"]==max(row["ranks"])
    return row["ms"]


def inspect(task,i):
    x = read(p.path(task,i))
    spec = p.protocol()
    seed = p.SEEDS[task][i]
    pair = p.s.PAIRS[i%3]
    _,_,d,t = p.MODELS[task]
    assert x["complete"] and x["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    assert (x["seed"],x["idx"],x["pair"],x["task"])==(seed,i,pair,task)
    meta = x["metadata"]
    assert [g["uuid"] for g in meta["gpus"]]==spec["physical"][pair]
    assert all(meta["sources"][fn]==sig for fn,sig in spec["source"].items())
    assert meta["physical_devices"]==list(map(int,pair))
    assert len(x["observations"])==p.STEPS
    rows = dict(calls=[], probes=[], links=[], seeds=[])
    start = dict(task=task,seed=seed,pair=pair)
    links = iter(x["links"])
    for n in p.SIZES:
        for k in range(p.LINK_REP):
            for j,m in enumerate(p.link_order(i,k)):
                r = next(links)
                assert (r["n"],r["index"],r["mode"])==(n,k,m)
                assert r["total"]==sum(p.fields(n,m,d,t).values())
                rows["links"].append(dict(**start,n=n,index=k,slot=j,mode=m,ms=paired_time(r),head_bytes=r["total"]))
    assert next(links,None) is None
    hits = Counter()
    for j,point in enumerate(x["observations"]):
        assert (point["index"],point["seed"])==(j,seed*10000+j)
        steps = point["rows"]
        assert [r["mode"] for r in steps]==p.order(i,j)
        by = {r["mode"]:r for r in steps}
        base = by["local"]
        n = base["tokens"]
        assert len({x["packet"] for x in steps})==len({x["student"] for x in steps})==1
        assert p.s.BATCH<=n<=p.s.LIMIT*p.s.BATCH
        hits["fallback"] += int(p.prefix(n,"dual")==0)
        hits["same_tile"] += int(all(equal(base,by[m]) for m in p.ARMS[:4]))
        hits["all"] += int(all(equal(base,v) for v in steps))
        for a,b in p.CONTRASTS:
            hits[b+"-vs-"+a] += int(equal(by[a],by[b]))
        for k,z in enumerate(steps):
            m = z["mode"]
            assert z["tokens"]==sum(z["responses"])==n and len(z["responses"])==p.s.BATCH
            assert z["prefix"]==p.prefix(n,m) and z["token_bytes"]==base["token_bytes"]>0
            assert z["count"]==p.fields(n,m,d,t) and z["head_bytes"]==sum(z["count"].values())
            assert len(z["wall"])==len(z["peak_mib"])==2 and z["seconds"]==max(z["wall"])
            assert min(z["wall"])>0 and min(z["peak_mib"])>0 and 0<=z["kl"]<1.e5
            assert all(len(z[key])==64 for key in p.HASHES)
            rows["calls"].append(dict(**start,step=j+1,slot=k,mode=m,tokens=n,seconds=z["seconds"],
                       prefix=z["prefix"],head_bytes=z["head_bytes"],token_bytes=z["token_bytes"],**z["count"],
                       teacher_peak=z["peak_mib"][0],student_peak=z["peak_mib"][1],kl=z["kl"],
                       matches=int(equal(base,z)),kl_abs=abs(z["kl"]-base["kl"])))
        probes = iter(point["probe"])
        if j in p.PROBES:
            for repeat in range(p.REPEAT):
                for k,m in enumerate(p.order(i+j//6,repeat)):
                    r = next(probes)
                    assert (r["mode"],r["index"],r["head_bytes"])==(m,repeat,by[m]["head_bytes"])
                    same = all(r[field]==by[m][field] for field in ("kl","gradient"))
                    hits["replayed"] += int(same)
                    rows["probes"].append(dict(**start,step=j+1,index=repeat,slot=k,mode=m,tokens=n,
                               ms=paired_time(r),head_bytes=r["head_bytes"],matches=int(same)))
        assert next(probes,None) is None
    for mode in p.ARMS:
        group = [z for z in rows["calls"] if z["mode"]==mode]
        assert Counter(z["slot"] for z in group)=={j:4 for j in range(6)}
        seconds = sum(z["seconds"] for z in group)
        tokens = sum(z["tokens"] for z in group)
        rows["seeds"].append(dict(**start,mode=mode,tokens=tokens,seconds=seconds,tps=tokens/seconds,
                matches=sum(z["matches"] for z in group),max_kl_abs=max(z["kl_abs"] for z in group),
                probe_ms=mean(z["ms"] for z in rows["probes"] if z["mode"]==mode),
                **{key:max(z[key] for z in group) for key in ("teacher_peak","student_peak")},
                **{key:mean(z[key] for z in group) for key in ("head_bytes","token_bytes","prefix")}))
    return hits,rows


def summarize(task,rows,hits):
    _,_,d,t = p.MODELS[task]
    metrics,totals,contrasts,links = {},{},{},{}
    for mode in p.ARMS:
        block = [z for z in rows["seeds"] if z["mode"]==mode]
        totals[mode] = np.array([[z["tokens"],z["seconds"]] for z in block])
        tokens,seconds = totals[mode].sum(0)
        metrics[mode] = dict(tokens=int(tokens),seconds=float(seconds),tps=float(tokens/seconds),
              mean_ms=seconds*1.e3/(len(block)*p.STEPS),matches=sum(z["matches"] for z in block),
              **{key:mean(z[key] for z in block) for key in ("head_bytes","token_bytes","prefix","probe_ms")},
              **{key:max(z[key] for z in block) for key in ("teacher_peak","student_peak","max_kl_abs")})
    draws = (np.random.default_rng(278313).integers(4,size=(20000,3,4))*3+
             np.arange(3)[None,:,None]).reshape(20000,12)
    for j,(a,b) in enumerate(p.CONTRASTS):
        left,right = totals[a],totals[b]
        assert (left[:,0]==right[:,0]).all()
        q = effect(left,right,draws)
        delta = 100*(left[:,1]/right[:,1]-1.)
        q.update(seeds=delta.tolist(),matches=hits[b+"-vs-"+a],
             delta_ms=metrics[b]["mean_ms"]-metrics[a]["mean_ms"],
             delta_probe_ms=metrics[b]["probe_ms"]-metrics[a]["probe_ms"],
             delta_bytes=100*(metrics[b]["head_bytes"]/metrics[a]["head_bytes"]-1.),
             pairs={pair:100*(left[k::3,1].sum()/right[k::3,1].sum()-1.) for k,pair in enumerate(p.s.PAIRS)})
        if j<p.PRIMARY:
            q["sign"] = signs(q["seeds"])
        contrasts[b+"-vs-"+a] = q
    for n in p.SIZES:
        by = {}
        for mode in p.LINK:
            ms = [z["ms"] for z in rows["links"] if z["mode"]==mode and z["n"]==n]
            assert len(ms)==12*p.LINK_REP
            by[mode] = dict(median_ms=median(ms),p95_ms=float(np.percentile(ms,95)),n=len(ms),
                            head_bytes=sum(p.fields(n,mode,d,t).values()))
        links[str(n)] = by
    return dict(match=dict(hits),links=links,contrasts=contrasts,metrics=metrics,
                seeds=rows["seeds"],d=d,t=t,vector_pct=100*(2*d/t-1))


def analyze():
    assert p.protocol()==read(p.PROTO)
    groups = {}
    all_rows = dict(calls=[],probes=[],links=[],seeds=[])
    for task in p.MODELS:
        hits = Counter()
        rows = {key:[] for key in all_rows}
        for i in range(12):
            g,out = inspect(task,i)
            hits.update(g)
            for key,items in out.items():
                rows[key].extend(items)
                all_rows[key].extend(items)
        groups[task] = summarize(task,rows,hits)
    family = holm({(task,name):z["sign"]["p"] for task,g in groups.items()
                   for name,z in g["contrasts"].items() if "sign" in z})
    assert len(family)==16
    for (task,name),val in family.items():
        groups[task]["contrasts"][name]["sign"]["holm"] = val
    return serialize_records(dict(tasks=groups,states=len(all_rows["calls"])//len(p.ARMS),
        calls=len(all_rows["calls"]),probes=len(all_rows["probes"]),link_calls=len(all_rows["links"]),
        spec=runtime.digest(runtime.ROOT/p.PROTO),design=p.protocol()["design"])),all_rows


def export(d,rows):
    from .width_notes import article
    for key,values in rows.items():
        f = io.StringIO()
        w = csv.DictWriter(f,fieldnames=list(values[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(values)
        runtime.save_text("next/widths/"+key+".csv",f.getvalue())
    runtime.save_text("next/width_training.md",article(d))
    runtime.save(p.SUMMARY,d)


def snapshot():
    if not (runtime.ROOT/p.SUMMARY).is_file():
        return {}
    result = read(p.SUMMARY)
    assert read(p.PROTO)==p.protocol() and result["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    return result
