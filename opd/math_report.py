"""Independent local integer-problem transfer. Do not mix these denominators with GSM8K."""
from statistics import mean
import csv
import io

import numpy as np

from . import runtime
from .analysis import read
from .long_run import verify_warmup
from .math_tasks import SEEDS,ARMS,PREFIX,partition
from .unit_trial import MATH_SEEDS,MATH_PREFIX,METHODS,PAIRS
from .online_stats import training,paired_questions,exact_draws,scalar_panel,serialize_records


ROOT=runtime.ROOT/"next"
EVAL_TAGS=["initial","teacher"]+[f"{PREFIX}{m}-{s}" for s in SEEDS for m in ARMS]
UNIT_TAGS=[f"{MATH_PREFIX}{m}-{s}" for s in MATH_SEEDS for m in METHODS]


def spec(unit):
    return (METHODS,MATH_SEEDS,MATH_PREFIX) if unit else (ARMS,SEEDS,PREFIX)


def validate_item(tag,cfg,labels):
    r=read(f"next/math/{tag}-512.json")
    expected=read(f"next/train/{tag}.json")["adapter"] if tag.startswith((PREFIX,MATH_PREFIX,"confirmmath-")) else None
    assert r["adapter"]==expected and r["source"]==cfg["splits"]["test"]["digest"]
    assert r["n"]==len(labels)==len(r["rows"])==1024
    assert r["engine"]==("original" if tag=="teacher" else "fast")
    for j,(i,a,ok,n,e,pre,loose,endpre) in enumerate(r["rows"]):
        assert i==j and ok==int(a==labels[i])
        assert e in (0,1) and 1<=n<=512 and (e or n==512)
        assert 0<=ok<=loose<=1 and (a is None or ok==loose)
        assert pre in (0,1) and (n>256 or pre==ok)
        assert endpre==int(e and n<=256)
    for key,fn in (("correct",lambda x:x[2]),("complete_correct",lambda x:x[2]*x[4]),
                   ("truncated",lambda x:1-x[4]),("pre_correct",lambda x:x[5]),
                   ("loose_correct",lambda x:x[6]),("pre_truncated",lambda x:1-x[7]),
                   ("no_box",lambda x:int(x[1] is None))):
        assert r[key]==sum(map(fn,r["rows"]))
    return r


def score_panel(cfg,unit=False):
    arms,seeds,prefix=spec(unit)
    labels=[v["label"] for v in partition()[0]["test"]]
    results={}
    scores={}
    for m in ("initial","teacher")+arms:
        tags=[m] if m not in arms else [f"{prefix}{m}-{s}" for s in seeds]
        group=[validate_item(tag,cfg,labels) for tag in tags]
        values=np.asarray([[row[2] for row in r["rows"]] for r in group],dtype=np.int8)
        scores[m]=np.broadcast_to(values,(len(seeds),len(labels)))
        z={k:mean(r[k]/r["n"] for r in group) for k in
           ("complete_correct","pre_correct","loose_correct","no_box","truncated","pre_truncated")}
        results[m]=dict(accuracy=values.mean(),correct=[r["correct"] for r in group],
                        mean_length=mean(row[3] for r in group for row in r["rows"]),**z)
    for m in arms:
        results[m]["vs_full"]=paired_questions(scores["full"],scores[m])
        results[m]["vs_initial"]=paired_questions(scores["initial"],scores[m])
    out={}
    for c in cfg["controls"]:
        m,b=c.split(" vs ")
        out[m+"-vs-"+b]=(results[m]["vs_full"] if b=="full" else paired_questions(scores[b],scores[m]))
    return serialize_records(dict(arms=results,contrasts=out))


def snapshot(unit=False):
    arms,seeds,prefix=spec(unit)
    if not (ROOT/"math_protocol.json").exists():
        return {}
    cfg=read("next/math_protocol.json")
    names=[f"{prefix}{m}-{s}" for m in arms for s in seeds]
    if unit:
        cfg["controls"]=[k+" vs "+b for k,b in PAIRS]
    tags=["initial","teacher"]+names
    trained=sum(read(f"next/train/{tag}.json")["complete"] for tag in names
                if (ROOT/f"train/{tag}.json").is_file())
    evaluated=sum((ROOT/f"math/{tag}-512.json").is_file() for tag in tags)
    status=dict(total=len(names),trained=trained,eval_total=len(tags),evaluated=evaluated,unit=unit,
                splits={k:v["n"] for k,v in cfg["splits"].items()},complete=False)
    env="unitmath-environment.json" if unit else "math_environment.json"
    if trained<len(names) or not (ROOT/env).is_file():
        return status
    for s in seeds:
        verify_warmup(arms,s,prefix)
    panel=training(arms,seeds,prefix)
    draws=exact_draws(len(seeds))
    contrasts={}
    for c in cfg["controls"]:
        m,b=c.split(" vs ")
        def series(arm,k):
            return panel["arms"][arm]["evaluations"][-1][k]["per_seed"]
        contrasts[m+"-vs-"+b]={k:scalar_panel(series(b,k),series(m,k),draws)
                     for k in ("kl","fixed_kl","tail_kl","answer_nll")}
    status.update(panel=panel,contrasts=contrasts)
    if evaluated==len(tags):
        status.update(questions=score_panel(cfg,unit),complete=True)
    return serialize_records(status)


def export(x):
    if "panel" not in x:
        return
    arms,seeds,prefix=spec(x["unit"])
    table=io.StringIO()
    w=csv.writer(table)
    metrics=["n","correct","pre_correct","complete_correct","loose_correct","truncated","no_box"]
    w.writerow(["method","seed","steps","tokens","seconds","tokens_per_second","fresh_kl",
                "fixed_kl","tail_kl","answer_nll",*metrics])
    for m in arms:
        for s in seeds:
            tag=f"{prefix}{m}-{s}"
            r=read(f"next/train/{tag}.json")
            e=r["evals"][-1]
            t=sum(z["tokens"] for z in r["updates"])
            dt=sum(z["seconds"] for z in r["updates"])
            q=read(f"next/math/{tag}-512.json") if x["complete"] else {}
            w.writerow([m,s,r["steps"],t,dt,t/dt,e["kl"],e["fixed_kl"],e["tail_kl"],
                        e["answer_nll"],*[q.get(k,"") for k in metrics]])
    runtime.save_text("next/"+("unitmath" if x["unit"] else "math")+"_seed_results.csv",table.getvalue())


def section(x,mdtable,ci,title):
    if not x:
        return []
    n=x["splits"]
    unit=x["unit"]
    _,seeds,_=spec(unit)
    fname=("unitmath" if unit else "math")+"_seed_results.csv"
    items=["## 跨任务训练，MATH 本地整数子集",
        f"只使用本地 MATH 的 7,500 道训练题。筛选参考答案只有一个可解析整数框的题目，按长度过滤、去重并排除与本地 GSM8K 规范化后同文的题目。按加盐哈希划分 {n['train']:,} 道训练、{n['validation']} 道验证和 {n['test']:,} 道留出测试。**这组成绩仅对应本地划分，不能作为官方 MATH 测试分数。**"
        "沿用 GSM8K 上拟合的策略，不用本任务调参。所有方法均从相同的初始学生重新训练，每个种子可用 150 秒，两卡批量 32，生成上限 256。六种方法按平衡拉丁方轮换顺序，前 10 次完整更新计入预算。见 [划分与对照协议](math_protocol.json)。"]
    if unit:
        items=["### 同一 MATH 划分上的免拟合策略",
               "使用六个新种子和与 GSM8K 覆盖实验相同的解码器，预算仍为 150 秒。题目、初始模型、教师和评测配置沿用上表。每个方法分别训练，与完整生成的对比只在同一组内进行。见 [对照协议](unit_protocol.json)。"]
    if "panel" not in x:
        return items+[f"训练完成 {x['trained']} / {x['total']}，本节等对照组全部完成再报告均值。"]
    p=x["panel"]
    z=p["initial"]
    rows=[]
    for m,r in p["arms"].items():
        last=r["evaluations"][-1]
        rows.append([title[m],f"{r['mean_steps']:.1f}",f"{r['candidate_tps']:.0f}",
                     f"{r['gain_pct']:+.2f}",ci(r["ci95_pct"]),*[f"{last[k]['mean']:.4f}" for k in
                     ("kl","fixed_kl","tail_kl","answer_nll")]])
    items+=[f"6 个种子（{', '.join(map(str,seeds))}）的预热轨迹、梯度和优化器状态已逐种子核验。初始学生的新轨迹 KL 为 {z['kl']:.4f}，尾部 KL 为 {z['tail_kl']:.4f}，参考解答 NLL 为 {z['answer_nll']:.4f}。速度以有效位置和时间分别求和计算，KL 和 NLL 按种子平均。",
         mdtable(["方法","步数","token/s","增幅 %","95%","新 KL","固定 KL","尾部 KL","答案 NLL"],rows),
         f"各次训练的原始统计见 [MATH 逐种子表]({fname})。"]
    if "questions" not in x:
        return items+[f"已完成 {x['evaluated']} / {x['eval_total']} 次留出评测，含两个锚点模型。"]
    q=x["questions"]
    labels=dict(title,teacher="教师")
    def pct(v):
        return f"{100*v:.2f}"
    rows=[]
    for m,r in q["arms"].items():
        diff=r.get("vs_full")
        rows.append([labels[m],pct(r["accuracy"]),
                     f"{100*diff['delta']:+.2f}" if diff else "—",ci(diff["ci95"],100) if diff else "—",
                     *[pct(r[k]) for k in ("pre_correct","complete_correct","loose_correct","no_box","truncated")]])
    details=[]
    for name,r in q["contrasts"].items():
        m,b=name.split("-vs-")
        z=x["contrasts"][name]["fixed_kl"]
        details.append([title[m]+" − "+title[b],f"{100*r['delta']:+.2f}",ci(r["ci95"],100),
                         f"{r['wins']} / {r['losses']}",f"{z['delta']:+.4f}",ci(z["ci95"],1,4)])
    items+=[r"主指标为 512 个新 token 内最后一个 \boxed{...} 中的字面整数与参考答案相等，不执行表达式。另用同次生成的前 256 个 token、必须生成 EOS、缺少有效整数框时改取末个数字三个规则检查敏感性。未完成率和无有效框率均以全部题目为分母。教师与初始学生各评一次。",
            mdtable(["方法","512 正确 %","Δ 对完整生成 pp","95%","前 256 %","只计 EOS %","回退 %","无有效框 %","未完成 %"],rows),
            "下列配对对照在运行前确定。正确率按种子与题号双向配对重采样，固定 KL 按种子配对重采样。区间未校正多重比较，答对变化以种子和题目的组合计数。",
            mdtable(["配对差值","Δ 正确率 pp","95%","答对变化 + / −","Δ 固定 KL","95%"],details)]
    return items
