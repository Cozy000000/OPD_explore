"""Audit packets, all-mode agreement and end-to-end performance in forward KL."""
from collections import Counter
from statistics import mean
import csv
import io

import numpy as np

from . import runtime,target_plan as p
from .analysis import effect,read
from .online_stats import serialize_records
from .tail_effect import holm,signs


def summarize(task,head):
    spec=p.protocol()
    order=p.modes(head)
    totals={k:[] for k in order}
    pairs=p.s.PAIRS
    seeds=[]
    records=[]
    matches=Counter()
    for i,seed in enumerate(p.SEEDS[task]):
        rec=read(p.path(task,i,head))
        pair=pairs[i%3]
        assert rec["spec"]==runtime.digest(runtime.ROOT/p.PROTO) and rec["complete"]
        assert [rec[k] for k in ("task","head","seed","idx","pair")]==[task,head,seed,i,pair]
        assert rec["metadata"]["physical_devices"]==list(map(int,pair))
        assert [g["uuid"] for g in rec["metadata"]["gpus"]]==spec["physical"][pair]
        assert all(rec["metadata"]["sources"][f]==val for f,val in spec["sources"].items())
        assert len(rec["observations"])==p.STEPS
        seedrows=[]
        for j,pt in enumerate(rec["observations"]):
            assert (pt["draw"],pt["index"])==(seed*10000+j,j)
            assert [r["arm"] for r in pt["rows"]]==p.order(head,i,j)
            data={r["arm"]:r for r in pt["rows"]}
            assert all(len({r[key] for r in data.values()})==1
                       for key in ("packet","student","teacher","n","token_bytes"))
            for label,(a,b) in dict(direct=("student","teacher"),start=("late32","early32"),
                                   other=("early16" if head=="A" else "early32",order[-1]),
                                   algebra=("student","early32")).items():
                matches[label]+=int(all(data[a][k]==data[b][k] for k in ("gradient","kl","head","body","B")))
            for slot,(arm,x) in enumerate(data.items()):
                n=x["n"]
                assert 16<=n<=4096 and sum(x["responses"])==n and len(x["responses"])==16
                assert x["seconds"]==max(x["wall"]) and min(x["wall"])>0 and len(x["wall"])==2
                assert min(x["peak"])>0 and min(x["extra"])>=0 and 0<=x["kl"]<1.e4
                assert x["count"]==p.payload(n,head,arm)
                assert all(len(x[k])==64 for k in ("student","teacher","B","mirror","body","packet","head","gradient"))
                assert head=="both" and arm=="student" or x["mirror"]==x["B"]
                assert 0<=x["cache"]<=n*4*p.s.V and x["cache"]%(4*p.s.V)==0
                assert x["cache"]==0 or head=="both" and arm in ("early16","early32")
                assert x["error"]["kl"]==abs(pt["reference"]-x["kl"])
                assert ("db" in x["error"])==(head=="both")
                assert all(0<=f<1.e4 for f in x["error"].values())
                row=dict(task=task,head=head,seed=seed,pair=pair,step=j+1,slot=slot,arm=arm,tokens=n,
                         seconds=x["seconds"],wire=sum(x["count"].values()),**x["count"],inputs=x["token_bytes"],
                         extra_teacher=x["extra"][0],extra_student=x["extra"][1],cache=x["cache"],
                         teacher_peak=x["peak"][0],student_peak=x["peak"][1],loss_error=x["error"]["kl"],
                         dh=x["error"]["dh"],da=x["error"]["da"],db=x["error"].get("db",0.))
                seedrows.append(row)
        records.extend(seedrows)
        for arm in order:
            z=[r for r in seedrows if r["arm"]==arm]
            assert [sum(r["slot"]==k for r in z) for k in range(6)]==[4]*6
            n=sum(r["tokens"] for r in z)
            dt=sum(r["seconds"] for r in z)
            totals[arm].append((n,dt))
            seeds.append(dict(task=task,head=head,seed=seed,pair=pair,arm=arm,tokens=n,seconds=dt,tps=n/dt,
                             wire=mean(r["wire"] for r in z),loss_error=max(r["loss_error"] for r in z),
                             dh=max(r["dh"] for r in z),da=max(r["da"] for r in z),db=max(r["db"] for r in z)))
    metrics={}
    for arm in order:
        block=[z for z in records if z["arm"]==arm]
        tok,dt=np.asarray(totals[arm]).sum(0)
        metrics[arm]=dict(tokens=int(tok),seconds=dt,tps=tok/dt,ms=1000*dt/len(block),
            **{k:mean(r[k] for r in block) for k in ("wire","forward","reply","refresh","inputs")},
            **{k:max(r[k] for r in block) for k in ("extra_teacher","extra_student","teacher_peak",
                                                     "student_peak","cache","dh","da","db","loss_error")})
    draws=(np.random.default_rng(25122403).integers(4,size=(20000,3,4))*3+
           np.arange(3)[None,:,None]).reshape(20000,12)
    comparisons={}
    for a,b in p.comparisons(head):
        left,right=np.asarray(totals[a]),np.asarray(totals[b])
        assert (left[:,0]==right[:,0]).all()
        c=effect(left,right,draws)
        c["seeds"]=(100*(left[:,1]/right[:,1]-1.)).tolist()
        c["wire_pct"]=100*(metrics[b]["wire"]/metrics[a]["wire"]-1)
        if (a,b) in p.TESTS:
            c["sign"]=signs(c["seeds"])
        comparisons[b+"-vs-"+a]=c
    return dict(task=task,head=head,metrics=metrics,contrasts=comparisons,seeds=seeds,matches=dict(matches)),records


def analyze():
    assert read(p.PROTO)==p.protocol()
    groups={}
    rows=[]
    for task in p.TASKS:
        for head in p.BOTH:
            groups[task+"-"+head],data=summarize(task,head)
            rows.extend(data)
    adj=holm({(key,item):x["sign"]["p"] for key,g in groups.items()
             for item,x in g["contrasts"].items() if "sign" in x})
    assert len(adj)==8
    for (key,item),pval in adj.items():
        groups[key]["contrasts"][item]["sign"]["holm"]=pval
    return serialize_records(dict(groups=groups,calls=len(rows),states=len(rows)//6,
                 spec=runtime.digest(runtime.ROOT/p.PROTO))),rows


def export(out,rows):
    from .target_notes import article
    for name,values in (("calls",rows),("seeds",[s for g in out["groups"].values() for s in g["seeds"]])):
        io_buf=io.StringIO()
        writer=csv.DictWriter(io_buf,fieldnames=list(values[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)
        runtime.save_text(f"{p.ROOT}/{name}.csv",io_buf.getvalue())
    runtime.save_text("next/forward_training.md",article(out))
    runtime.save(p.SUMMARY,out)


def snapshot():
    if not (runtime.ROOT/p.SUMMARY).is_file():
        return {}
    out=read(p.SUMMARY)
    assert out["spec"]==runtime.digest(runtime.ROOT/p.PROTO) and read(p.PROTO)==p.protocol()
    return out
