"""Post hoc checks at the same question and position, preserving each prefix source."""
import gc
import time
from io import StringIO
import csv
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import runtime,extrapolation as e
from .analysis import read
from .distributed import barrier,gather_records
from .long_run import load_lora
from .models import load_model,Trajectory
from .packed import compact,packed_hidden

ROOT=runtime.ROOT/"next"
FILE="next/common_prefix_"
ARMS=("unitmean","l2")


def protocol():
    return dict(tasks=list(e.TASKS),sources=list(e.SOURCES),methods=list(ARMS),
         trigger="post hoc after observing the direction reversal on MATH teacher vs initial student at 257..512",
         selection="use every question reaching position 257 under BOTH archived greedy policies",
         matched="positions 257 through the minimum of the two lengths including EOS, no correctness filter",
         comparison="token-weighted projected minus plain, then teacher-source difference minus student-source difference",
         population="same 12 paired student fits per task after 100 updates, reuse same test questions",
         precision="regenerate all greedy responses, match archived packet hashes and compare recomputed full tail KL",
         intervals="10000 matched bootstrap draws of seeds and questions, preserve the pairing across prefix sources",
         interpretation="descriptive sensitivity only, no p-values, not a causal attribution or a rollout quality evaluation",
         prior=runtime.digest(ROOT/"extension_checks.json"),
         sources_sha={t:{s:runtime.digest(runtime.ROOT/e.filename(t,s)) for s in e.SOURCES} for t in e.TASKS})


def support(task):
    banks=[read(e.anchor(task,s))["rows"] for s in e.SOURCES]
    assert all([x[0] for x in v]==list(range(len(v))) for v in banks)
    return [min(u[3],v[3]) for u,v in zip(*banks,strict=True)]


def extract(values,tr,limit):
    n=tr.response
    start=n.cumsum(0)-n
    end=(start+torch.minimum(limit.clamp_min(256),n)).long()
    sums=torch.cat((values.new_zeros(1,dtype=torch.double),values.double().cumsum(0)))
    prev=sums[(start+n.clamp_max(256)).long()]
    return torch.stack([sums[end]-prev,sums[(start+n).long()]-prev],dim=1)


@torch.no_grad()
def run(rank,task,source):
    torch.use_deterministic_algorithms(True)
    cfg=read(FILE+"protocol.json")
    assert cfg==protocol()
    key=FILE+task+"_"+source
    if (runtime.ROOT/(key+"_environment.json")).exists():
        verify(task,source)
        return
    data=read(e.filename(task,source))
    cut=support(task)
    hashes={tuple(g["indices"]):g["sha256"] for g in data["ids"]}
    tags=[e.tag(task,arm,s) for s in e.SEEDS[task] for arm in ARMS]
    locations=[data["tags"].index(k) for k in tags]
    q=e.dataset(task)
    student=load_model(runtime.STUDENT,True)
    teacher=load_model(runtime.TEACHER)
    barrier()
    start=time.perf_counter()
    bank=e.make_bank(rank,task,source,q,student,teacher)
    params=[x for x in student.parameters() if x.requires_grad]
    states=[]
    for tag in tags:
        rec=read(f"next/train/{tag}.json")
        assert rec["complete"] and data["adapters"][tag]==rec["adapter"]["sha256"]
        load_lora(student,rec["adapter"])
        states.append([x.clone() for x in params])
    gc.collect()
    torch.cuda.empty_cache()
    rows=[]
    checks=[]
    compared=[]
    for j,(ids,payload) in enumerate(bank):
        assert e.content_hash(payload)==hashes[tuple(ids)]
        compared.extend(ids)
        if not any(cut[v]>256 for v in ids):
            continue
        tr=Trajectory.unpack(payload)
        limits=torch.tensor([cut[k] for k in ids],device="cuda")
        assert torch.all(limits<=tr.response)
        packed=compact(tr)
        th,blocks=e.prepare_teacher(tr,teacher,packed)
        values=[]
        for state in states:
            torch._foreach_copy_(params,state)
            h=packed_hidden(student,packed,True)
            scores=e.measure(h,student.lm_head.weight,blocks)
            values.append(extract(scores[:,0],tr,limits))
        del th,blocks
        all_stats=torch.stack(values,dim=1).cpu().tolist()
        for idx,items in zip(ids,all_stats,strict=True):
            original=data["rows"][idx]
            assert original[0]==idx
            if cut[idx]<=256:
                continue
            n=original[1]-256
            for col,(_,v) in zip(locations,items,strict=True):
                check=sum(original[2][col][z][0] for z in (4,5))
                checks.append(abs(check-v)/n)
            rows.append([idx,cut[idx]-256,[r[0] for r in items]])
        if rank==1 and j%12==0:
            print("matched",task,source,j,len(bank),flush=True)
    total=sorted(sum(gather_records(rows),[]))
    errors=sum(gather_records(checks),[])
    positions=sorted(sum(gather_records(compared),[]))
    barrier()
    if rank==1:
        assert positions==list(range(len(cut)))
        result=dict(task=task,source=source,rows=total,tags=tags,hash_matches=len(positions),
                    agreement_checks=len(errors),max_error=max(errors),seconds=time.perf_counter()-start)
        verify(task,source,result)
        runtime.save(key+".json",result)
        runtime.save(key+"_environment.json",dict(**runtime.manifest(),spec=cfg))


def verify(task,source,result=None):
    key=FILE+task+"_"+source
    if result is None:
        result=read(key+".json")
        assert read(key+"_environment.json")["spec"]==read(FILE+"protocol.json")
    assert result["task"]==task and result["source"]==source
    assert result["tags"]==[e.tag(task,arm,s) for s in e.SEEDS[task] for arm in ARMS]
    cut=support(task)
    assert result["hash_matches"]==len(cut)
    assert [r[:2] for r in result["rows"]]==[[i,x-256] for i,x in enumerate(cut) if x>256]
    n=len(result["rows"])
    assert n>0 and result["agreement_checks"]==24*n and result["max_error"]<5.e-5
    y=np.array([r[2] for r in result["rows"]]).reshape(n,12,2)
    assert np.isfinite(y).all() and y.min()>=-.001
    return np.array([x[1] for x in result["rows"]]),y,result["max_error"]


def aggregate(weights,totals):
    n=len(weights)
    q=np.stack(totals,axis=-1)
    assert q.shape==(n,12,2,2)
    x=q[:,:,1]-q[:,:,0]
    x=np.concatenate([x,x[:,:,1:2]-x[:,:,0:1]],axis=2)
    by_seed=x.sum(axis=0)/weights.sum()
    rnd=np.random.default_rng(20261225)
    draws=[]
    for start in range(0,10000,250):
        w=rnd.multinomial(n,np.full(n,1./n),size=250)
        v=rnd.multinomial(12,np.full(12,1./12),size=250)/12.
        numerator=(w@x.reshape(n,-1)).reshape(250,12,3)
        draws.append((numerator*v[:,:,None]).sum(1)/(w@weights)[:,None])
    ci=np.percentile(np.concatenate(draws),[2.5,97.5],axis=0)
    details={}
    for j,k in enumerate(("initial","teacher","difference")):
        a=by_seed[:,j]
        details[k]=dict(delta=float(a.mean()),lower=int((a<0).sum()),ci95=ci[:,j].tolist(),per_seed=a.tolist())
    return dict(questions=n,tokens=int(weights.sum()),contrasts=details)


@threadpool_limits.wrap(limits=1)
def compute():
    assert read(FILE+"protocol.json")==protocol()
    tasks={}
    for k in e.TASKS:
        ab=[verify(k,s) for s in e.SOURCES]
        weights=ab[0][0]
        assert np.array_equal(weights,ab[1][0])
        tasks[k]=dict(**aggregate(weights,[r[1] for r in ab]),max_error=max(t[2] for t in ab))
    return tasks


def save():
    data=compute()
    out=StringIO()
    w=csv.writer(out,lineterminator="\n")
    w.writerow(["task","seed","questions","positions","initial_delta","teacher_delta","difference"])
    for k,r in data.items():
        for i,s in enumerate(e.SEEDS[k]):
            w.writerow([k,s,r["questions"],r["tokens"],*[v["per_seed"][i] for v in r["contrasts"].values()]])
    runtime.save_text("next/common_prefix.csv",out.getvalue())
    runtime.save(FILE+"summary.json",data)


def snapshot():
    if not (ROOT/"common_prefix_summary.json").is_file():
        return {}
    d=read(FILE+"summary.json")
    assert compute()==d
    return d


def section(d,table,ci):
    if not d:
        return []
    rows=[]
    for key,u in d.items():
        a,b,c=[u["contrasts"][k] for k in ("initial","teacher","difference")]
        rows.append(["GSM8K" if key=="gsm" else "MATH 整数",u["questions"],f"{u['tokens']:,}",
            f"{a['delta']:+.6f}",ci(a["ci95"],1,6),f"{b['delta']:+.6f}",ci(b["ci95"],1,6),
            f"{c['delta']:+.6f}",ci(c["ci95"],1,6)])
    return ["## 事后检查前缀来源的影响",
       "发现 MATH 上两个来源的差异方向相反后，再限定为两个来源都到达第 257 位的问题。每个问题只保留两段回答共同覆盖的第 257 位至较短回答的末位，包含 EOS。同一题目、同一位置上，两种前缀的文本仍然不同。未筛选回答正确性。复现所有输入摘要，并对照初次保存的每题完整尾段 KL。",
       "各来源列为四终点投影减直接平均的 KL 差，最后一列差值为教师前缀列减初始学生前缀列。区间同时对题目和训练种子配对重采样 10,000 次，在两个来源间保持相同样本。该项事后诊断不计入主检验，不能据此推断前缀来源对准确率的因果作用。",
       table(["任务","共用题","共用位置","学生来源","95%","教师来源","95%","差值","95%"],rows),
       "[方案](common_prefix_protocol.json) · [逐种子结果](common_prefix.csv)"]
