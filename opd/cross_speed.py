"""Matched cross-workload speed and the cost margin for the 5% throughput gate."""
from . import runtime,balance
from .analysis import read,resamples,interval
from .online_stats import serialize_records
import numpy as np

EXTRA={"math":{"data":"integer"},"code":{"data":"mbpp"},
       "large_teacher":{"teacher":"Qwen3-14B"},
       "large_student":{"student":"Qwen3-4B-Instruct-2507"}}
LABELS={"gsm":"GSM8K","math":"MATH 整数","code":"MBPP+",
        "large_teacher":"GSM8K，14B 教师","large_student":"GSM8K，4B 学生"}
ROOT=runtime.ROOT/"next"


def protocol():
    opt=read("next/challenge_selection.json")["options"]
    configs={k:dict(**spec,engine="original" if k=="large_student" else "flash",
               options={} if k=="large_student" else opt) for k,spec in EXTRA.items()}
    return dict(configs=configs,reference="balance_speed.json for GSM8K",steps=6,seeds=list(balance.TIMED),
                methods=list(balance.T_SPEED),inherit=runtime.digest(ROOT/"balance_protocol.json"),
                question="Does cutting a shared horizon help actual token throughput when lengths or models change?",
                estimate="per-step constant cost headroom, add the same nonoverlapped seconds to both sides",
                criterion="paired gain and lower endpoint >= 5 percent against task-specific full generation",
                controls="all comparisons paired within workload, different prompts and backends across rows",
                prefixes="same seed for all tasks as in the GSM speed study, reuse draws, no pooling",
                math=runtime.digest(ROOT/"math_protocol.json"))


def margin(ratio,ta,tb,target=.05):
    # The candidate sees at most as many tokens as full. Solve exactly for c
    # in ratio * (ta+c)/(tb+c) >= 1+target.
    return (ratio*ta-(1.+target)*tb)/(1.+target-ratio)


def metrics(path):
    result=balance.speed(path)
    rows=read(path)
    obs=[]
    counts=[]
    for r in rows:
        by={x["variant"]:x for x in r["steps"]}
        a=by["full"]
        b=by["l2"]
        lens=[n for z in a["gpus"] for n in z["sequence_lengths"]]
        short=[n for z in b["gpus"] for n in z["sequence_lengths"]]
        assert short==[min(n,b["scheduled_cut"]) for n in lens]
        assert sum(lens)==a["tokens"]
        counts+=lens
        obs.append([a["tokens"],b["tokens"],a["seconds"],b["seconds"]])
    vals=np.asarray(obs)
    v,w,ta,tb=vals.mean(axis=0)
    value=margin(w/v,ta,tb)
    draws=resamples([x["seed"] for x in rows])
    vb,wb,a,b=vals[draws].mean(1).T
    bounds=interval(1000*margin(wb/vb,a,b))
    assert abs((w/v)*(ta+value)-1.05*(tb+value))<1.e-10
    x=result["all"]["l2"]
    assert abs(x["gain_pct"]-100.*(w*ta/(v*tb)-1.))<1.e-8
    result.update(cost_ms=1000.*value,cost_ci=bounds,mean_length=float(np.mean(counts)),
                  at_limit=float(np.mean(np.array(counts)==256)),
                  speed_gate=x["gain_pct"]>=5 and x["ci95_pct"][0]>=5)
    return serialize_records(result)


def filename(key):
    return "balance_speed" if key=="gsm" else f"cross_{key}"


def snapshot():
    data={}
    if (ROOT/"cross_protocol.json").exists():
        assert read("next/cross_protocol.json")==protocol()
        for k in LABELS:
            stem=filename(k)
            if not (ROOT/(stem+"_environment.json")).exists():
                continue
            if k!="gsm":
                assert read(f"next/{stem}_environment.json")["scenario"]==protocol()["configs"][k]
            data[k]=metrics("next/"+stem+".json")
    return data


def section(d,mdtable,ci):
    if len(d)<2:
        return []
    rows=[]
    for k,r in d.items():
        x=r["all"]["l2"]
        q=r["direct"]
        rows.append([LABELS[k],f"{r['mean_length']:.1f}",f"{100*r['at_limit']:.1f}",
            f"{x['base_tps']:,.0f}",f"{x['candidate_tps']:,.0f}",f"{x['token_reduction_pct']:.2f}",
            f"{x['time_reduction_pct']:.2f}",f"{x['gain_pct']:+.2f}",ci(x["ci95_pct"]),
            f"{q['gain_pct']:+.2f}","通过" if r["speed_gate"] else "未过",
            f"{r['cost_ms']:.1f}" if r["cost_ms"]>=0 else "无"])
    return ["## 更换任务和模型后的实际吞吐",
        "每个工作负载使用八个相同编号的种子，每种子六个更新起点。三个方法依次轮换顺序，核对截断轨迹是完整轨迹的前缀、两种权重使用完全相同的 token。首行复用上一节 48 组计时。4B 学生使用原始解码器，其他实验共用优化后的变长解码器。各行只与本行完整生成比较，不合并为总体平均。",
        "长度按完整生成的实际回答计算，达到 256 的比例也包括恰在该位置自然结束的回答。投影权重指第 17 节的分配。相对原权重一列为同样的四个终点下，投影分配对原分配的速度变化。门槛要求点估计和配对 95% 区间下限都达到 5%。",
        mdtable(["场景","均长","到 256 %","完整 token/s","投影 token/s","位置少 %","时间少 %","增幅 %","95%","相对原权重 %","门槛","余量 ms"],rows),
        "令 r 是投影方案与完整生成实际位置总数的比，A 和 B 分别是完整与投影方案的平均每步耗时。若两者每步再增加相同、不能与已有计算重叠的固定耗时 c，吞吐比变成 r(A+c)/(B+c)。使点估计仍达到 1.05 的最大 c 为 (rA−1.05B)/(1.05−r)。表中无余量表示零额外耗时也达不到点估计门槛。这是观测值的敏感性分析，不是实测的额外通信耗时。见 [对照设计](cross_protocol.json)。"]
