"""A separate fixed-step comparison at the six-stop law, matched to archived seeds."""
import csv
from io import StringIO
from statistics import mean

import numpy as np
import torch

from . import runtime
from .analysis import read,effect
from .long_run import _run_arm,verify_warmup
from .quality import validation
from .repeat_trial import PREFIX,SEEDS,WARMUP,STEPS,exposure
from .repeat_report import scores
from .math_tasks import partition
from .online_stats import scalar_panel,paired_questions,serialize_records
from .unit_trial import dataset
from .positive import select
from .positive_trial import ROWS,RHO
from .tail_effect import headtail,signs,holm

ROOT=runtime.ROOT/"next"
ARMS=("posmean","positive")
FILE={k:"positive_fit_"+k+".csv" for k in SEEDS}


def tag(task,arm,seed):
    return f"{PREFIX[task]}{arm}-{seed}"


def names(task):
    return [tag(task,k,s) for s in SEEDS[task] for k in ARMS]


def protocol():
    return dict(stops=[dict(end=r.cut,mass=r.p) for r in ROWS],fraction=RHO,methods=list(ARMS),
        seeds={k:list(v) for k,v in SEEDS.items()},steps=STEPS,warmup=WARMUP,eval_at=[25,50,75,100],
        definition="same six stopping times on both arms, posmean averages observed tokens, positive preserves the conditional gradient",
        order="posmean then positive on zero-based even seed indices, reverse on odd",
        planned="after the 4-stop repeat started, before six-stop branch, timing or training measurements",
        data="reuse all prompts and the same 12 training seeds per task as the previous 4-arm study",
        matching="require identical initial validation lengths and bitwise warm-up steps against archived full arms",
        primary="positive minus posmean, token-weighted validation reverse KL on fixed positions 161..256 at update 100",
        family="two-sided sign test per task across 12 paired training seeds, drop ties, Holm over both tasks at .05",
        secondary="early, overall, and fresh KL, NLL, greedy accuracy, comparisons with prior full and l2",
        fixed="24 new fits per task; no interim model selection. These are exploratory paired follow-ups on reused seeds",
        intervals="paired whole seed bootstrap; accuracy independently resamples each test item and seed, paired across arms",
        wall="different run times from the archived four-arm fits. Do not use cross-study timings to claim an advantage",
        parents={k:runtime.digest(ROOT/(k+"_protocol.json")) for k in ("confirm","positive")})


def run(rank,task):
    torch.use_deterministic_algorithms(True)
    assert read("next/positive_fit_protocol.json")==protocol()
    t=dataset(rank,task=="math")
    for j,k in enumerate(ARMS):
        t.update(k,t.data.heldout[32*j:32*(j+1)],966700+2*j)
    for i,seed in enumerate(SEEDS[task]):
        t.reset(seed)
        bank=[]
        initial=validation(t,seed,bank,make_bank=True)
        initial["lengths"]=exposure(bank)
        reference=read(f"next/{PREFIX[task]}initial-{seed}.json")
        assert reference["lengths"]==initial["lengths"]
        for k in ("fixed_kl","tail_kl","kl"):
            assert abs(initial[k]-reference[k])<1.e-7
        if rank==1:
            runtime.save(f"next/positive_init_{task}_{seed}.json",initial)
        ids=t.data.order(seed,STEPS*32)
        for arm in (ARMS if i%2==0 else ARMS[::-1]):
            _run_arm(t,seed,arm,bank,ids,STEPS,WARMUP,tag(task,arm,seed))
        verify(task,seed)
    if rank==1:
        runtime.save(f"next/positive_fit_{task}_environment.json",
                     dict(**runtime.manifest(),spec=protocol(),task=task))


def verify(task,seed):
    verify_warmup(ARMS,seed,PREFIX[task])
    original=read(f"next/{PREFIX[task]}initial-{seed}.json")
    init=read(f"next/positive_init_{task}_{seed}.json")
    assert init["lengths"]==original["lengths"]
    runs=[read("next/train/"+tag(task,k,seed)+".json") for k in ARMS]
    for k,r in zip(ARMS,runs):
        assert r["complete"] and r["method"]==k and r["seed"]==seed and r["engine"]=="flash"
        assert r["deterministic"] and r["packing"]=="packed" and r["steps"]==len(r["updates"])==STEPS
        assert r["warmup"]==WARMUP and [e["step"] for e in r["evals"]]==[25,50,75,100]
        assert sum(x["seconds"] for x in r["updates"])==r["evals"][-1]["train_seconds"]
        assert runtime.digest(runtime.ROOT/r["adapter"]["path"])==r["adapter"]["sha256"]
        for x in r["evals"]:
            assert x["fixed_tokens"]==init["fixed_tokens"] and x["tail_tokens"]==init["tail_tokens"]
        for j,u in enumerate(r["updates"]):
            assert u["seed"]==seed*100000+j*2 and u["variant"]==("full" if j<WARMUP else k)
            assert abs(u["mass"]-1.)<1.e-5 and not u["oracle"] and not u["fixed"]
            if j>=WARMUP:
                assert select(ROWS,u["u"]).cut==u["scheduled_cut"]
                assert sum(g["positive_positions"] for g in u["gpus"])==u["tokens"]
                assert min(g["min_weight"] for g in u["gpus"])*u["tokens"]>=RHO-1.e-6
    for a,b in zip(*(r["updates"][WARMUP:] for r in runs)):
        assert (a["u"],a["scheduled_cut"])==(b["u"],b["scheduled_cut"])
    assert len({tuple(g["ids_sha256"] for g in r["updates"][WARMUP]["gpus"]) for r in runs})==1
    return runs


def group(task):
    env=read(f"next/positive_fit_{task}_environment.json")
    assert env["spec"]==protocol() and env["task"]==task
    labels=[r["label"] for r in partition()[0]["test"]] if task=="math" else None
    cfg=read("next/math_protocol.json")
    arms=ARMS+("full","l2")
    records={k:[] for k in arms}
    primary={k:[] for k in arms}
    extra={k:[] for k in arms}
    for s in SEEDS[task]:
        pair=verify(task,s)
        for k in arms:
            key=tag(task,k,s)
            r=pair[ARMS.index(k)] if k in ARMS else read(f"next/train/{key}.json")
            u=r["evals"][-1]
            y=headtail(u)
            test,long=scores(task,key,r["adapter"],cfg,labels)
            primary[k].append([v[2] for v in test["rows"]])
            if long:
                extra[k].append([v[2] for v in long["rows"]])
            n=sum(z["tokens"] for z in r["updates"])
            a=u["train_seconds"]
            records[k].append(dict(panel=task,method=k,seed=s,steps=STEPS,tokens=n,seconds=a,
                tokens_per_second=n/a,fresh_kl=y["fresh"],fixed_kl=y["fixed"],early_kl=y["early"],
                tail_kl=y["tail"],answer_nll=y["nll"],fixed_tokens=u["fixed_tokens"],
                tail_tokens=u["tail_tokens"],n=test["n"],correct=test["correct"],
                accuracy=test["correct"]/test["n"],correct_512=(long or test)["correct"],
                accuracy_512=(long or test)["correct"]/test["n"]))
    n=len(SEEDS[task])
    draws=np.random.default_rng(2026122509).integers(n,size=(20000,n))
    def values(k,z):
        return [x[z] for x in records[k]]
    def perf(k):
        return list(zip(values(k,"tokens"),values(k,"seconds")))
    stats={}
    summary={}
    fields=("early_kl","tail_kl","fixed_kl","fresh_kl","answer_nll")
    for k in arms:
        summary[k]={z:mean(values(k,z)) for z in (*fields,"accuracy","accuracy_512","seconds")}
        summary[k]["tps"]=sum(values(k,"tokens"))/sum(values(k,"seconds"))
        if k=="positive":
            continue
        v={z:scalar_panel(values(k,z),values("positive",z),draws) for z in fields}
        v["accuracy"]=paired_questions(primary[k],primary["positive"])
        if task=="gsm":
            v["accuracy_512"]=paired_questions(extra[k],extra["positive"])
        if k=="posmean":
            v["sign"]=signs(v["tail_kl"]["delta_per_seed"])
            v["speed"]=effect(perf(k),perf("positive"),draws)
        stats[k]=v
    return dict(seeds=SEEDS[task],rows=records["posmean"]+records["positive"],methods=summary,comparisons=stats)


def snapshot():
    if not (ROOT/"positive_fit_protocol.json").is_file():
        return {}
    assert read("next/positive_fit_protocol.json")==protocol()
    status={}
    groups={}
    for k in SEEDS:
        trained=sum(1 for t in names(k) if (ROOT/f"train/{t}.json").is_file() and read(f"next/train/{t}.json")["complete"])
        scored=sum(1 for t in names(k) if (
            all((ROOT/f"test/{t}-{end}.json").is_file() for end in (256,512)) if k=="gsm"
            else (ROOT/f"math/{t}-512.json").is_file()))
        status[k]=dict(trained=trained,evaluated=scored,total=len(names(k)))
        if trained==scored==len(names(k)):
            groups[k]=group(k)
    if len(groups)==2:
        q=holm({k:v["comparisons"]["posmean"]["sign"]["p"] for k,v in groups.items()})
        for k,x in q.items():
            groups[k]["comparisons"]["posmean"]["sign"]["holm"]=x
    return serialize_records(dict(groups=groups,status=status,complete=len(groups)==2))


def export(data):
    for task,g in data.get("groups",{}).items():
        stream=StringIO()
        w=csv.DictWriter(stream,fieldnames=list(g["rows"][0]),lineterminator="\n")
        w.writeheader()
        w.writerows(g["rows"])
        runtime.save_text("next/"+FILE[task],stream.getvalue())


def section(d,table,ci):
    if not d.get("complete"):
        return []
    labels={"posmean":"六终点平均","full":"完整生成","l2":"四终点投影","positive":"六终点保底"}
    names={"gsm":"GSM8K","math":"MATH 整数"}
    estimates=[]
    tests=[]
    for task,g in d["groups"].items():
        for k,x in g["methods"].items():
            if k in ARMS:
                estimates.append([names[task],labels[k],f"{x['tps']:,.0f}",f"{x['fixed_kl']:.5f}",
                     f"{x['tail_kl']:.5f}",f"{x['fresh_kl']:.5f}",f"{x['answer_nll']:.5f}",
                     f"{100*x['accuracy']:.2f}",f"{100*x['accuracy_512']:.2f}"])
        for k,x in g["comparisons"].items():
            info=x.get("sign")
            tests.append([names[task],labels[k],f"{x['early_kl']['delta']:+.5f}",f"{x['tail_kl']['delta']:+.5f}",
                f"{info['lower']}/12" if info else "—",f"{info['holm']:.5f}" if info else "—",
                f"{100*x['accuracy']['delta']:+.2f}",ci(x["accuracy"]["ci95"],100)])
    return ["## 另外 48 次六终点训练",
       "在四终点复验开始后另行确定了六终点训练方案。两项任务分别沿用同样 12 个种子和问题，增加保底与同终点直接平均两个学生。各自更新 100 次，单独保存第 100 步。检查初始验证长度、前十次完整更新和第 11 次生成。新的两臂在其余 90 步共用截止轮数，训练次序按种子交替。该分析复用随机种子，不是独立于原试验的另一批证据。",
       table(["任务","方法","token/s","固定 KL","尾部 KL","新轨迹 KL","参考 NLL","主准确率 %","512 准确率 %"],estimates),
       "下表用六终点保底减去各行的对照。两项同终点比较的主指标仍为固定验证前缀的 161 至 256 位 KL。两项双侧符号检验在本组内做 Holm 校正。完整生成与四终点投影来自先前的固定步数试验，仅作描述性质量对照。准确率单位为百分点，区间交叉重采样种子和题目。",
       table(["任务","减去的对照","Δ 前段 KL","Δ 尾部 KL","尾部降低","校正 p","Δ 准确率","95%"],tests),
       "[预设方案](positive_fit_protocol.json) · [GSM8K 逐种子](positive_fit_gsm.csv) · [MATH 逐种子](positive_fit_math.csv)"]
