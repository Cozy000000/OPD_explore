"""Single-decoder wall-clock runs: joint accuracy, speed, memory and unchanged updates."""
import csv
import io
from statistics import mean

import numpy as np

from . import deployment as d, runtime
from .analysis import read, effect
from .math_tasks import partition
from .online_stats import paired_questions, scalar_panel, serialize_records
from .repeat_report import scores
from .tail_effect import headtail, signs, holm


def group(task):
    cfg=read("next/math_protocol.json")
    labels=[x["label"] for x in partition()[0]["test"]] if task=="math" else None
    seeds=d.SEEDS[task]
    table=[]
    items={k:[] for k in d.ARMS}
    extended={k:[] for k in d.ARMS}
    for s in seeds:
        runs=[d.validate(read(d.file(task,k,s)),task,k,s) for k in d.ARMS]
        common=d.compare(*runs)
        for k,r in zip(d.ARMS,runs):
            name=d.tag(task,k,s)
            assert read(f"next/{name}-environment.json")["case"]==name
            main,long=scores(task,name,r["adapter"],cfg,labels)
            items[k].append([x[2] for x in main["rows"]])
            if long:
                extended[k].append([x[2] for x in long["rows"]])
            v=r["evals"][-1]
            e=headtail(v)
            all_steps=r["updates"]
            paired=all_steps[:common]
            dt=v["train_seconds"]
            tokens=sum(x["tokens"] for x in all_steps)
            def peak(rows):
                return max(z["peak_mib"] for y in rows for z in y["gpus"])
            table.append(dict(panel=task,method=k,seed=s,index=r["index"],steps=r["steps"],
                  tokens=tokens,seconds=dt,tokens_per_second=tokens/dt,loop_seconds=r["loop_seconds"],
                  common=common,common_tokens=sum(x["tokens"] for x in paired),
                  common_seconds=sum(x["seconds"] for x in paired),
                  peak_mib=peak(all_steps),common_peak_mib=peak(paired),
                  graph_mib=max(x["added_mib"] for x in r["capture"]),
                  capture_seconds=max(x["seconds"] for x in r["capture"]),
                  fixed_kl=e["fixed"],fresh_kl=e["fresh"],tail_kl=e["tail"],early_kl=e["early"],
                  answer_nll=e["nll"],initial_fixed_kl=r["initial"]["fixed_kl"],
                  initial_answer_nll=r["initial"]["answer_nll"],
                  n=main["n"],correct=main["correct"],accuracy=main["correct"]/main["n"],
                  correct_512=(long or main)["correct"],accuracy_512=(long or main)["correct"]/main["n"],
                  strict=sum(row[2]*row[4] for row in main["rows"])/main["n"],
                  truncated=main["truncated"]/main["n"]))
    ref,new=d.ARMS
    draws=np.random.default_rng(2512202609).integers(0,len(seeds),size=(20000,len(seeds)))
    def values(k,field):
        return [r[field] for r in table if r["method"]==k]
    def speed(a,b):
        return effect(*[list(zip(values(k,a),values(k,b))) for k in d.ARMS],draws)
    fields=[k for k in table[0] if k not in ("method","seed","panel","index")]
    means={k:{f:mean(values(k,f)) for f in fields} for k in d.ARMS}
    stats={f:scalar_panel(values(ref,f),values(new,f),draws) for f in fields}
    # Keep the scalar count distinct from the paired distribution of run lengths.
    stats["common_per_seed"]=stats.pop("common")
    stats["accuracy"]=paired_questions(items[ref],items[new])
    if task=="gsm":
        stats["accuracy_512"]=paired_questions(extended[ref],extended[new])
    else:
        stats["accuracy_512"]=stats["accuracy"]
    rate=speed("tokens","seconds")
    return serialize_records(dict(rows=table,means=means,speed=rate,common=sum(values(ref,"common")),
        common_speed=speed("common_tokens","common_seconds"),
        loop_speed=speed("tokens","loop_seconds"),gate=min(rate["gain_pct"],rate["ci95_pct"][0])>=5.,
        more_steps=sum(v>0 for v in stats["steps"]["delta_per_seed"]),
        means_by_order={k:mean([v for i,v in enumerate(stats["fixed_kl"]["delta_per_seed"])
                       if d.schedule(task).index((seeds[i],k))%2==0]) for k in d.ARMS},
        sign=signs(stats["fixed_kl"]["delta_per_seed"]),**stats))


def snapshot():
    if not (runtime.ROOT/d.PROTO).is_file():
        return {}
    assert read(d.PROTO)==d.protocol()
    out=dict(complete=False,status={},tasks={})
    for task in d.SEEDS:
        names=[d.tag(task,k,s) for s,k in d.schedule(task)]
        files=["test" if task=="gsm" else "math"]
        limits=[256,512] if task=="gsm" else [512]
        trained=sum((d.ROOT/f"train/{n}.json").is_file() for n in names)
        tested=sum(all((d.ROOT/f"{path}/{n}-{lim}.json").is_file()
                       for path in files for lim in limits) for n in names)
        out["status"][task]=dict(trained=trained,tested=tested,total=len(names))
        if trained==tested==len(names):
            out["tasks"][task]=group(task)
    if len(out["tasks"])==2:
        adj=holm({k:t["sign"]["p"] for k,t in out["tasks"].items()})
        for k,v in out["tasks"].items():
            v["sign"]["holm"]=adj[k]
        out["complete"]=True
    return out


def export(x):
    assert x["complete"]
    for k,v in x["tasks"].items():
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=list(v["rows"][0]),lineterminator="\n")
        w.writeheader()
        w.writerows(v["rows"])
        runtime.save_text("next/deployment_"+k+".csv",f.getvalue())
    runtime.save("next/deployment_summary.json",x)


def section(x,table,ci,brief=False):
    if not x.get("complete"):
        return []
    perf=[]
    qual=[]
    memory=[]
    other=[]
    for task,name in (("gsm","GSM8K"),("math","MATH 整数")):
        v=x["tasks"][task]
        a,b=[v["means"][k] for k in d.ARMS]
        rate=v["speed"]
        perf.append([name,f"{a['steps']:.1f}",f"{b['steps']:.1f}",
            f"{rate['base_tps']:,.0f}",f"{rate['candidate_tps']:,.0f}",f"{rate['gain_pct']:+.2f}",
            ci(rate["ci95_pct"]),f"{v['common']:,}"])
        qual.append([name,f"{v['fixed_kl']['delta']:+.5f}",ci(v["fixed_kl"]["ci95"],1,5),
             f"{v['sign']['lower']}/12",f"{v['sign']['holm']:.5f}",
             f"{100*a['accuracy']:.2f}",f"{100*b['accuracy']:.2f}",
             f"{100*v['accuracy']['delta']:+.2f}",ci(v["accuracy"]["ci95"],100)])
        memory.append([name,f"{a['common_peak_mib']:,.1f}",f"{b['common_peak_mib']:,.1f}",
             f"{v['common_peak_mib']['delta']:+.1f}",ci(v["common_peak_mib"]["ci95"],1,1),
             f"{v['common_speed']['gain_pct']:+.2f}",f"{v['loop_speed']['gain_pct']:+.2f}",
             f"{v['capture_seconds']['delta']:+.2f}"])
        other.append([name,*[f"{v[k]['delta']:+.5f}" for k in ("fresh_kl","early_kl","tail_kl","answer_nll")],
             f"{100*v['accuracy_512']['delta']:+.2f}",ci(v["accuracy_512"]["ci95"],100),
             f"{100*v['strict']['delta']:+.2f}"])
    p=["## 用节省的时间多做完整更新",
        "另选每任务 12 对种子，每次训练重新启动两个进程，只保留本次计时的一个解码器。原版和最终版各训练 300 秒，生成到 EOS 或 256，每次按当前学生采样并更新。每对使用相同初始化、题序和采样种子，先后次序各占一半。末列为共同完成的更新数之和。逐步核对两卡生成、KL、梯度、参数和优化器摘要，全部一致。步数是每次训练的平均值，吞吐以有效监督 token/s 计。",
        table(["任务","原版步数","最终版步数","原版吞吐","最终版吞吐","增幅 %","95%","一致步数"],perf),
        "比较各自预算内的最后一步。主指标为初始学生生成的固定验证前缀上的全词表反向 KL，差值为最终版减原版，按种子做双侧符号检验，两任务联合 Holm 校正。准确率和差值为百分数和百分点。GSM8K 评测上限 256，MATH 本地整数留出集为 512。区间分别按配对种子、配对种子和题目重采样。两组完成步数可以不同，效果包含多出的完整更新。",
        table(["任务","Δ 固定 KL","95%","更低","校正 p","原版 %","最终版 %","Δ pp","95% pp"],qual)]
    if not brief:
        p.extend([
          "显存采用 PyTorch 已分配峰值，单位 MiB，每次取共同训练区间内两卡最大值再按种子平均，不含验证缓存。共同增幅只看共同更新，循环增幅另把逐步核验和丢弃的一次超时更新计入分母。图准备差为构造及捕获的耗时差，单位秒。主表计时与此前等时规则一致，不含初始化、捕获、预热、核验、保存、超时试探和评测。",
          table(["任务","原版峰值","最终版峰值","Δ MiB","95%","共同增幅 %","循环增幅 %","图准备 Δ"],memory),
          "下表列出其余描述性差异。前段和尾部分界为 160。参考答案 NLL 越低越好。最后一列只给答对且正常结束的样本计分。",
          table(["任务","Δ 新 KL","Δ 前段","Δ 尾部","Δ NLL","512 Δ pp","95% pp","含 EOS Δ pp"],other),
          "48 次训练采用新的初始化和采样种子，沿用同一批验证问题和测试题。所得区间不能消除先前算法筛选偏差。详见[实验方案](deployment_protocol.json)、[GSM8K 记录](deployment_gsm.csv)和[MATH 整数记录](deployment_math.csv)。"])
    return p
