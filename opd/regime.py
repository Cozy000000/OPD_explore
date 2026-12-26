"""Identify why per-step savings can disagree with token speed on long completions."""
from statistics import mean
from .analysis import read
from .unit_trial import SEEDS,MATH_SEEDS
from .math_tasks import SEEDS as MATH_TRANSFER
from .guard_trial import SEEDS as GUARD

GROUPS={"guard":("GSM8K",GUARD,"robust",150),
        "math":("MATH 整数",MATH_TRANSFER,"robust",150),
        "unit":("GSM8K",SEEDS,"unit",300),
        "unitmath":("MATH 整数",MATH_SEEDS,"unit",150)}


def raw(prefix,seeds,arm):
    runs=[read(f"next/train/{prefix}-{arm}-{s}.json") for s in seeds]
    assert all(x["complete"] and x["warmup"]==10 for x in runs)
    steps=[r for x in runs for r in x["updates"][x["warmup"]:]]
    counts=[l for r in steps for g in r["gpus"] for l in g["sequence_lengths"]]
    assert len(counts)==32*len(steps)
    assert sum(counts)==sum(r["tokens"] for r in steps)
    return dict(steps=len(steps),tokens=sum(counts),mean_length=mean(counts),
        ms=1000.*mean(x["seconds"] for x in steps),
        rollout_ms=mean(max(g["ms"]["rollout"] for g in r["gpus"]) for r in steps),
        at_limit=sum(l==256 for l in counts)/len(counts))


def snapshot(data):
    out={}
    for key,(task,seeds,method,seconds) in GROUPS.items():
        panel=(data[{"math":"math_transfer","unitmath":"math_unit"}[key]].get("panel")
               if key in ("math","unitmath") else data["panels"].get(key))
        if not panel:
            continue
        a=raw(key,seeds,"full")
        b=raw(key,seeds,method)
        work=b["mean_length"]/a["mean_length"]
        elapsed=b["ms"]/a["ms"]
        observed=100.*(work/elapsed-1.)
        assert abs(observed-panel["arms"][method]["after_warmup"]["gain_pct"])<1.e-8
        assert abs(100.*(1./elapsed-1.)-
               panel["arms"][method]["after_warmup"]["steps_rate_gain_pct"])<1.e-8
        out[key]=dict(task=task,budget=seconds,method=method,full=a,short=b,
                    reduction_tokens=100*(1-work),reduction_time=100*(1-elapsed),gain_pct=observed)
    return out


def section(data,table,title):
    if not data:
        return []
    rows=[]
    for r in data.values():
        a,b=r["full"],r["short"]
        rows.append([r["task"],r["budget"],title[r["method"]],f"{a['mean_length']:.1f}",
             f"{100*a['at_limit']:.1f}",f"{b['mean_length']:.1f}",f"{a['ms']:.1f}",f"{b['ms']:.1f}",
             f"{r['reduction_tokens']:.2f}",f"{r['reduction_time']:.2f}",f"{r['gain_pct']:+.2f}"])
    result=["## 每步更快，为什么监督吞吐可能下降",
        "以下只分析各自等时训练去掉前十步完整更新后的阶段。每步固定 32 条回答。吞吐比恰好等于每步实际监督位置数的比除以平均每步用时的比。因此，只有当每步用时的降幅超过每步位置数的降幅时，监督吞吐才提高。两侧独立训练，学生随后可能产生不同文本。该分解用于解释观测差异，不能单独识别回答长度的因果作用。",
        table(["任务","预算 s","对照完整生成","完整均长","完整到 256 %","候选均长","完整 ms","候选 ms","位置少 %","用时少 %","吞吐 Δ%"],rows)]
    if len(data)==4:
        g,m=data["unit"],data["unitmath"]
        result+=[f"同样的四终点策略在 GSM8K 每步少用 {g['reduction_time']:.2f}% 的时间，位置数少 {g['reduction_tokens']:.2f}%。"
                 f"在 MATH 整数子集，每步少用 {m['reduction_time']:.2f}% 的时间，位置数少 {m['reduction_tokens']:.2f}%。"
                 "完整生成时长回答的占比不同。在大量回答同时延伸到上限的情形，节约最后几轮也会去掉许多真实有效的 token。正文主要等时比较包含预热，因此百分比略有不同。"]
    return result
