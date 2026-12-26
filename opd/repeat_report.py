"""Use whole matched seeds for validation losses and matched seeds/items for accuracy."""
import csv
import io
from statistics import mean
import numpy as np

from . import runtime
from .analysis import read,effect
from .online_stats import paired_questions,scalar_panel,serialize_records
from .tail_effect import signs,holm,headtail
from .repeat_trial import SEEDS,METHODS,PRIMARY,STEPS,PREFIX,protocol,verify,tags,LAW
from .math_tasks import partition
from .math_report import validate_item
from .quality import TEST

ROOT=runtime.ROOT/"next"
NAMES={"gsm":"GSM8K","math":"MATH 整数"}
FILE={"gsm":"confirm_gsm.csv","math":"confirm_math.csv"}
CHECKS=(("unit","unitmean"),("l2","unitmean"),("l2","unit"),
        ("unit","full"),("unitmean","full"),("l2","full"))


def shares(lengths):
    """Tail weight in each global minibatch. Average equally across updates."""
    def frac(cut):
        return sum(max(min(x,cut)-160,0) for x in lengths)/sum(min(x,cut) for x in lengths)
    correct=frac(256)
    direct=sum(p*frac(cut) for cut,p in LAW)
    assert 0.<=direct<=correct+1.e-12
    return correct,direct


def scores(task,tag,model,cfg,labels):
    if task=="math":
        test=validate_item(tag,cfg,labels)
        assert test["adapter"]==model
        return test,None
    short,long=(read(f"next/test/{tag}-{k}.json") for k in (256,512))
    for k,test in zip((256,512),(short,long)):
        assert test["adapter"]==model and test["source"]==runtime.digest(TEST)
        assert test["n"]==len(test["rows"])==1319 and test["limit"]==k
        assert test["correct"]==sum(x[2] for x in test["rows"])
        assert test["tokens"]==sum(x[3] for x in test["rows"])
        assert [x[0] for x in test["rows"]]==list(range(1319))
    return short,long


def read_group(task):
    seeds=SEEDS[task]
    prefix=PREFIX[task]
    assert read(f"next/{prefix}environment.json")["spec"]==protocol()
    cfg=read("next/math_protocol.json")
    labels=[r["label"] for r in partition()[0]["test"]] if task=="math" else None
    table=[]
    primary={k:[] for k in METHODS}
    extended={k:[] for k in METHODS}
    masses=[]
    for s in seeds:
        init=read(f"next/{prefix}initial-{s}.json")
        assert len(init["lengths"])==4 and all(len(x)==32 for x in init["lengths"])
        masses.extend(shares(x) for x in init["lengths"])
        for k,run in zip(METHODS,verify(task,s)):
            tag=f"{prefix}{k}-{s}"
            n=sum(x["tokens"] for x in run["updates"])
            v=run["evals"][-1]
            assert init["fixed_tokens"]==v["fixed_tokens"] and init["tail_tokens"]==v["tail_tokens"]
            e=headtail(v)
            test,long=scores(task,tag,run["adapter"],cfg,labels)
            primary[k].append([x[2] for x in test["rows"]])
            if long:
                extended[k].append([x[2] for x in long["rows"]])
            seconds=v["train_seconds"]
            table.append(dict(panel=task,method=k,seed=s,steps=STEPS,tokens=n,seconds=seconds,
                tokens_per_second=n/seconds,fresh_kl=e["fresh"],fixed_kl=e["fixed"],
                early_kl=e["early"],tail_kl=e["tail"],answer_nll=e["nll"],
                fixed_tokens=v["fixed_tokens"],tail_tokens=v["tail_tokens"],
                n=test["n"],correct=test["correct"],accuracy=test["correct"]/test["n"],
                correct_512=long["correct"] if long else test["correct"],
                accuracy_512=(long or test)["correct"]/test["n"]))
    draws=np.random.default_rng(25122026).integers(0,len(seeds),size=(20000,len(seeds)))
    def series(k,field):
        return [r[field] for r in table if r["method"]==k]
    def throughput(k):
        return list(zip(series(k,"tokens"),series(k,"seconds")))
    fields=("seconds","fresh_kl","fixed_kl","early_kl","tail_kl","answer_nll","accuracy","accuracy_512")
    methods={k:dict(**{f:mean(series(k,f)) for f in fields},speed=effect(throughput("full"),throughput(k),draws))
             for k in METHODS}
    results={}
    for k,b in CHECKS:
        values={field:scalar_panel(series(b,field),series(k,field),draws) for field in fields[:-2]}
        values["tail_sign"]=signs(values["tail_kl"]["delta_per_seed"])
        values["speed"]=effect(throughput(b),throughput(k),draws)
        values["accuracy"]=paired_questions(primary[b],primary[k])
        if task=="gsm":
            values["accuracy_512"]=paired_questions(extended[b],extended[k])
        results[k+"-vs-"+b]=values
    return dict(rows=table,seeds=seeds,methods=methods,comparisons=results,
                 batches=len(masses),full_mass=mean(x for x,y in masses),direct_mass=mean(y for x,y in masses))


def snapshot():
    if not (ROOT/"confirm_protocol.json").exists():
        return {}
    out=dict(groups={},status={},complete=False)
    assert read("next/confirm_protocol.json")==protocol()
    for task in SEEDS:
        names=tags(task)
        trained=sum(read(f"next/train/{k}.json")["complete"] for k in names if (ROOT/f"train/{k}.json").exists())
        def ready(k):
            if task=="gsm":
                return all((ROOT/f"test/{k}-{n}.json").exists() for n in (256,512))
            return (ROOT/f"math/{k}-512.json").exists()
        tested=sum(ready(k) for k in names)
        out["status"][task]=dict(trained=trained,evaluated=tested,total=len(names))
        if tested==trained==len(names):
            out["groups"][task]=read_group(task)
    if len(out["groups"])==2:
        family={(t,k):g["comparisons"][k+"-vs-unitmean"]["tail_sign"]
                 for t,g in out["groups"].items() for k in PRIMARY}
        adjusted=holm({j:r["p"] for j,r in family.items()})
        for j,v in adjusted.items():
            family[j]["holm"]=v
        out["complete"]=True
    return serialize_records(out)


def export(d):
    for task,group in d.get("groups",{}).items():
        out=io.StringIO()
        writer=csv.DictWriter(out,fieldnames=list(group["rows"][0]))
        writer.writeheader()
        writer.writerows(group["rows"])
        runtime.save_text("next/"+FILE[task],out.getvalue())


def section(d,table,ci,title):
    if not d:
        return []
    parts=["## 固定更新次数的同终点复验",
        "前面两组等时实验允许训练步数变化。这里每种方法都做 100 次更新。每个任务另取 12 个训练种子，前 10 步统一完整生成。后 90 步在三种四终点方案间逐步共享抽样值和截止轮数。第 11 步也核对各卡轨迹哈希。此后模型更新不同，实际文本和 EOS 仍会变化。各方法都保留第 100 步，没有根据结果选择检查点。",
        "主比较是两种校正分别减同终点直接平均，在两个任务上检验固定前缀第 161 至 256 个位置的 KL 差。四个双侧精确符号检验去除平局，再用 Holm 法控制一组比较的错误率，阈值为 0.05。实验在观察先前 GSM8K 结果后设计，开始复验前保存了[比较方案](confirm_protocol.json)。训练种子是新的，题目是复用的。"]
    if not d["groups"]:
        return parts+["复验进行中。每个任务的所有训练和测试都齐全后再汇总。"]
    rows=[]
    primary=[]
    details=[]
    for t,g in d["groups"].items():
        label=NAMES[t]
        parts.append(f"{label} 上的 {g['batches']} 个初始验证批次，完整均值分给第 161 个位置以后的平均质量为 {100*g['full_mass']:.2f}%。同终点直接平均在对终点积分后只分配 {100*g['direct_mass']:.2f}%。"
            "分子和分母均在每个批次内计算，再对批次平均。该差异刻画权重偏差，不能直接预测训练后 KL。[逐种子数据]("+FILE[t]+")。")
        for k in METHODS:
            v=g["methods"][k]
            rows.append([label,title[k],f"{v['seconds']:.1f}",f"{v['speed']['candidate_tps']:,.0f}",
                       *[f"{v[f]:.4f}" for f in ("fresh_kl","fixed_kl","early_kl","tail_kl","answer_nll")],
                       f"{100*v['accuracy']:.2f}",f"{100*v['accuracy_512']:.2f}" if t=="gsm" else "—"])
        for k,b in CHECKS:
            r=g["comparisons"][k+"-vs-"+b]
            if b=="unitmean" and k in PRIMARY:
                z=r["tail_sign"]
                primary.append([label,title[k],f"{r['early_kl']['delta']:+.5f}",f"{r['tail_kl']['delta']:+.5f}",
                    ci(r["tail_kl"]["ci95"],1,5),f"{z['lower']} / 12",f"{z['p']:.5f}",
                    f"{z['holm']:.5f}" if "holm" in z else "待汇总"])
            q=r["accuracy"]
            details.append([label,title[k]+" − "+title[b],f"{r['fixed_kl']['delta']:+.5f}",
                 f"{r['tail_kl']['delta']:+.5f}",f"{100*q['delta']:+.2f}",ci(q["ci95"],100),
                 f"{r['speed']['gain_pct']:+.2f}",ci(r["speed"]["ci95_pct"])])
    parts+=[table(["任务","方法","秒","token/s","新 KL","固定 KL","前段","尾部","答案 NLL","主准确率 %","GSM 512 %"],rows),
        "负的 KL 差代表校正后损失较低。均值差区间按配对训练种子重采样 20,000 次，符号检验只比较方向。主准确率分别用 GSM8K 的 256 和 MATH 的 512 上限。",
        table(["任务","校正相对平均","Δ 前段","Δ 尾部","95%","尾部较低","双侧 p","Holm p"],primary),
        "其余比较为描述性分析。准确率区间对种子和题目独立配对重采样 10,000 次。训练秒数含前十步，评估和存盘在计时外。吞吐为各次实测位置总和除以时间总和。",
        table(["任务","候选 − 对照","Δ 固定 KL","Δ 尾部","准确率 Δ pp","95% pp","吞吐 Δ%","95%"],details)]
    return parts
