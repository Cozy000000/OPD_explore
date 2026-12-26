"""Read, check and summarize the separate intervention on the KL objective."""
from statistics import mean,median
import csv
import io
import json


import numpy as np

from . import direction_plan as p,runtime
from .analysis import read
from .math_tasks import partition
from .online_stats import serialize_records,paired_questions,scalar_panel
from .quality import answer,TEST
from .tail_effect import signs,holm


SUMMARY="next/directions/summary.json"


def metadata(x,task,pair):
    assert x["task"]==task and x["pair"]==pair and x["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
    meta=x["metadata"]
    assert meta["physical_devices"]==list(map(int,pair))
    assert [z["uuid"] for z in meta["gpus"]]==p.protocol()["physical"][pair]
    assert all(meta["sources"]["opd/"+k+".py"]==v for k,v in p.protocol()["code"].items())


def links():
    rows=[]
    checks=[]
    for task in p.SEEDS:
        for k,pair in enumerate(p.PAIRS):
            x=read(p.ROOT/f"link_{task}_{pair}.json")
            metadata(x,task,pair)
            assert x["seed"]==p.PILOT_SEED+k+(3 if task=="math" else 0)
            assert sum(r["tokens"] for r in x["source"])>=max(p.SIZES)
            assert [r["n"] for r in x["cases"]]==list(p.SIZES)
            for item in x["cases"]:
                n=item["n"]
                assert item["gold"]>0. and len(item["times"])==p.REPEATS
                for j,z in enumerate(item["times"]):
                    assert [r["route"] for r in z]==list(p.order(j))
                    for row in z:
                        assert row["ms"]==max(r[0] for r in row["raw"])>0
                for method in p.ARMS:
                    r=item["directions"][method]
                    assert r["rel_l2"]<.02 and r["loss_max"]<1.e-3
                    checks.append(dict(task=task,pair=pair,n=n,method=method,**r))
                assert item["errors"]["hidden"]["hash"]==item["errors"]["roundtrip"]["hash"]
                for name in p.LINK_ARMS:
                    y=item["errors"][name]
                    assert y["bytes"]==p.payload(n,name)
                    assert y["difference"]==abs(y["loss"]-item["gold"])
                    z=[b for r in item["times"] for b in r if b["route"]==name]
                    rows.append(dict(task=task,pair=pair,n=n,method=name,bytes=y["bytes"],
                        ms=median(q["ms"] for q in z),loss_abs=y["difference"],
                        gradient=y["gradient"]["rel_l2"],cosine=y["gradient"]["cosine"],
                        peak=max(b[1] for a in z for b in a["raw"])/2**20))
    table=[]
    for n in p.SIZES:
        base=[x["ms"] for x in rows if x["n"]==n and x["method"]=="hidden"]
        for method in p.LINK_ARMS:
            subset=[x for x in rows if x["n"]==n and x["method"]==method]
            assert len(subset)==len(base)==6
            ms=[x["ms"] for x in subset]
            dt=[100*(a/b-1) for a,b in zip(ms,base)]
            table.append(dict(n=n,method=method,mib=p.payload(n,method)/2**20,
                    change=100*(p.payload(n,method)/p.payload(n,"hidden")-1),
                    median_ms=median(ms),time_change=median(dt),time_range=[min(dt),max(dt)],
                    worst_loss=max(x["loss_abs"] for x in subset),worst_gradient=max(x["gradient"] for x in subset),
                    worst_cos=min(x["cosine"] for x in subset),peak=max(x["peak"] for x in subset)))
    return dict(cases=len(rows)//4,exchanges=len(rows)*p.REPEATS,rows=rows,table=table,checks=checks,
           max_error=max(x["loss_max"] for x in checks),max_rel=max(x["rel_l2"] for x in checks),
           old_rel=max(x.get("legacy_gradient",0) for x in checks),old_loss=max(x.get("legacy_loss",0) for x in checks))


def score(task,result,labels):
    n=result["n"]
    assert n==len(result["rows"])==len(labels) and result["limit"]==512
    assert result["correct"]==sum(z[2] for z in result["rows"])
    gsm=task=="gsm"
    assert result["source"]==(runtime.digest(TEST) if gsm else read("next/math_protocol.json")["splits"]["test"]["digest"])
    a,b,strict=[],[],[]
    for j,row in enumerate(result["rows"]):
        i,guess,hit,length,ended=row[:5]
        assert i==j and 0<length<=512 and (ended or length==512)
        def right(z):
            return int(z is not None and (abs(z-labels[i])<=1.e-6 if gsm else z==labels[i]))
        assert hit==right(guess)
        if gsm:
            q,g,c,l,e=result["prefix256"][j]
            assert i==q and c==right(g) and l==min(length,256) and e==int(ended and length<=256)
        else:
            c=row[5]
            e=ended
        assert c in (0,1) and (length>256 or c==hit)
        a.append(c)
        b.append(hit)
        strict.append(int((c if gsm else hit) and e))
    return (a if gsm else b),dict(accuracy256=mean(a),accuracy512=mean(b),strict=mean(strict),
         length=mean(r[3] for r in result["rows"]),censored=result["truncated"]/n)


def evaluate(task):
    labels=([answer(r["answer"]) for r in map(json.loads,TEST.read_text().splitlines())]
               if task=="gsm" else [r["label"] for r in partition()[0]["test"]])
    assert all(v is not None for v in labels)
    table=[]
    full={m:[] for m in p.ARMS}
    nseeds=len(p.SEEDS[task])
    checks=[]
    for i,seed in enumerate(p.SEEDS[task]):
        pair=p.PAIRS[i%3]
        start=None
        for m in p.ARMS:
            a=read(p.path(task,i,m))
            b=read(p.path(task,i,m,"score"))
            for x in (a,b):
                metadata(x,task,pair)
                assert x["complete"] and x["seed"]==seed and x["idx"]==i and x["method"]==m
            assert a["adapter"]==b["adapter"] and a["alpha"]==p.ALPHA[m] and a["order"]==list(p.route(i))
            assert runtime.digest(runtime.ROOT/a["adapter"]["path"])==a["adapter"]["sha256"]
            assert [x["step"] for x in a["checks"]]==list(p.CHECKS)
            rows=a["updates"]
            assert len(rows)==p.STEPS
            for j,z in enumerate(rows):
                assert z["draw"]==seed*100000+2*j and 32<=z["tokens"]<=32*p.LIMIT
                assert z["seconds"]>0 and min(z["reverse"],z["forward"])>0
                assert len(z["state"])==64 and len(z["inputs"])==2
            first=(a["initial"],a["checks"][0],rows[0]["inputs"],rows[0]["tokens"])
            if start is None:
                start=first
            assert first==start
            for z in a["checks"]:
                q=z["gold"]
                assert z["fixed"]["tokens"]==a["checks"][0]["fixed"]["tokens"]
                assert q["tokens"]==a["checks"][0]["gold"]["tokens"]
                assert abs(q["student_nll"]-q["residual"]-q["teacher_entropy"]-q["forward"])<1.e-10
                assert q["teacher_nll"]==a["checks"][0]["gold"]["teacher_nll"]
                checks.append(dict(task=task,method=m,seed=seed,step=z["step"],
                  **{prefix+"_"+key:value for prefix in ("fresh","fixed","gold")
                      for key,value in z[prefix].items()}))
            numerics,stats=score(task,b,labels)
            full[m].append(numerics)
            dt=sum(z["seconds"] for z in rows)
            nt=sum(z["tokens"] for z in rows)
            table.append(dict(task=task,method=m,seed=seed,pair=pair,n=len(labels),
                   accuracy=mean(numerics),nll=q["student_nll"],**stats,seconds=dt,tokens=nt,tps=nt/dt,
                   train_cap=sum(z["capped"] for z in rows)/(32*p.STEPS),
                   **{k:v for k,v in checks[-1].items() if k not in ("task","method","step","seed")}))
    means={}
    curves={}
    for m in p.ARMS:
        group=[r for r in table if r["method"]==m]
        means[m]={k:mean(x[k] for x in group) for k in group[0] if k not in ("task","method","seed","pair")}
        means[m]["pooled_tps"]=sum(x["tokens"] for x in group)/sum(x["seconds"] for x in group)
        curves[m]={}
        for j in p.CHECKS:
            v=[x for x in checks if x["method"]==m and x["step"]==j]
            curves[m][str(j)]={k:mean(r[k] for r in v) for k in v[0] if k not in ("task","method","seed","step")}
    primary={}
    comparisons={}
    rng=np.random.default_rng(2512202617)
    draws=rng.integers(nseeds,size=(20000,nseeds))
    for m in p.ARMS[1:]:
        fields={}
        for name in means[m]:
            if name=="pooled_tps":
                continue
            a,b=[[x[name] for x in table if x["method"]==k] for k in ("reverse",m)]
            z=scalar_panel(a,b,draws)
            if name=="accuracy":
                y=paired_questions(full["reverse"],full[m])
                assert abs(y["delta"]-z["delta"])<1.e-12
                z["ci95"]=y["ci95"]
                z["switches"]=[y["wins"],y["losses"]]
            if name in ("accuracy","nll"):
                z["sign"]=signs(z["delta_per_seed"])
                primary[m+"_"+name]=z
            fields[name]=z
        comparisons[m]=fields
    return dict(items=len(labels),rows=table,checkpoints=checks,means=means,curves=curves,primary=primary,
                comparisons=comparisons)


def aggregate():
    assert p.protocol()==read(p.PROTO)
    tasks={key:evaluate(key) for key in p.SEEDS}
    adjusted=holm({k+"_"+name:v["sign"]["p"] for k,x in tasks.items() for name,v in x["primary"].items()})
    assert len(adjusted)==8
    for key,x in tasks.items():
        for name,v in x["primary"].items():
            v["sign"]["holm"]=adjusted[key+"_"+name]
    link=links()
    fits=sum(len(x["rows"]) for x in tasks.values())
    return serialize_records(dict(spec=runtime.digest(runtime.ROOT/p.PROTO),tasks=tasks,link=link,
              fits=fits,training_steps=fits*p.STEPS,exchanges=link["exchanges"],
              answers=sum(len(x["rows"])*x["items"] for x in tasks.values())))


def snapshot():
    if not (runtime.ROOT/SUMMARY).is_file():
        return {}
    result=read(SUMMARY)
    assert result["spec"]==runtime.digest(runtime.ROOT/p.PROTO) and read(p.PROTO)==p.protocol()
    return result


def export(report):
    from .direction_notes import article
    def save(name,rows):
        s=io.StringIO()
        w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        runtime.save_text("next/directions/"+name+".csv",s.getvalue())
    for k in ("rows","checkpoints"):
        save(k,[v for x in report["tasks"].values() for v in x[k]])
    save("link",report["link"]["rows"])
    runtime.save(SUMMARY,report)
    runtime.save_text("next/kl_experiments.md",article(report))
