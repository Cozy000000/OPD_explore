"""Reconstruct the independently calibrated partial-reduction experiment."""
import csv
import io
from statistics import median

import numpy as np

from . import atomic_plan as p,runtime,shrink_trial as s,shrink_report as sr
from .analysis import read
from .online_stats import serialize_records


NAMES={"standard":"默认","shrink":"单块","atomic2":"双块","selected":"校准"}
TARGET=p.DIR+"/summary.json"


def summary():
    choice=p.locked()
    plan=read(p.PLAN)
    source=read("next/shrink_summary.json")["files"]
    protocol=runtime.digest(runtime.ROOT/p.PLAN)
    pick=runtime.digest(runtime.ROOT/p.PICK)
    synthetic=[]
    for i in range(6):
        data=read(f"{p.DIR}/gpu-{i}.json")
        assert data["gpu"]==plan["mapping"][p.PAIRS[i//2]][i%2] and data["files"]==source
        synthetic.append(data)
    table=[]
    for idx,m in enumerate(p.SHAPES):
        by_card=[{v["index"]:v for v in x["shapes"][idx]["results"]} for x in synthetic]
        for mode in p.MODES:
            selector=dict(standard=-1,shrink=p.variants().index(p.default(m,"shrink")),
                        atomic2=p.variants().index(p.default(m,"atomic2")),selected=choice[p.group(m)]["index"])
            items=[v[selector[mode]] for v in by_card]
            table.append(dict(m=m,mode=mode,index=selector[mode],config=items[0]["config"],
                     us=median(median(i["us"]) for i in items),changes=sum(i["changes"] for i in items),
                     max_error=max(i["error"] for i in items)))
    obs={task:{m:{} for m in p.MODES} for task in s.TASKS}
    kernels={m:[] for m in p.MODES}
    for i,pair in enumerate(p.PAIRS):
        for mode in p.MODES:
            r=read(f"{p.DIR}/{pair}-{mode}.json")
            a=r["meta"]
            assert a["pair"]==pair and a["mode"]==p.phase_order(a["phase"])[i]==mode
            assert a["spec"]==protocol and a["choice"]==pick and a["physical_devices"]==list(map(int,pair))
            assert all(a["sources"]["opd/"+k+".py"]==v for k,v in plan["sources"].items())
            assert len(a["control"])==len(a["gpus"])==2
            for rank,item in enumerate(a["control"]):
                engine=item["engine"]
                assert item["nested"] and item["response_change"]
                assert engine["gpu"]==plan["mapping"][pair][rank]==a["gpus"][rank]["uuid"]
                assert engine["versions"]==plan["engine"] and engine["profile"]==mode
                z=engine["probe"]
                assert not z["invariant"] and z["files"]==source
                assert set(z["measurements"])=={"16","512"}
                for m,probe in z["measurements"].items():
                    actual=choice[p.group(m)]["config"] if mode=="selected" else p.default(m,mode)
                    assert probe["config"]==actual and probe["max_error"]<.005
                    assert probe["positions"]==63*3*int(m)*8
                kernels[mode].append(z["measurements"])
            req=[]
            keys=[(task,seed,j) for task in s.TASKS for seed in s.SEEDS[task][i::3] for j in range(4)]
            for z,(task,seed,j) in zip(r["rows"],keys,strict=True):
                assert (z["task"],z["seed"],z["group"])==(task,seed,j)
                assert z["subset"]==plan["assignments"][task][str(seed)][j*32:(j+1)*32]
                sr.check_case(z,pair,mode)
                req.extend(x["adapter_id"] for x in z["steps"].values())
                obs[task][mode][seed,j]=z
            assert req==list(range(8,136))
    draws=(np.random.default_rng(260911).integers(4,size=(20000,3,4))*3+
           np.arange(3)[None,:,None]).reshape(20000,12)
    tasks={}
    for task,g in obs.items():
        for seed in s.SEEDS[task]:
            assert len({x[seed,j]["steps"]["full_a"]["file"] for x in g.values() for j in range(4)})==1
        assert len({x["steps"]["full_a"]["file"] for x in g["standard"].values()})==12
        keys=[(q,j) for q in s.SEEDS[task] for j in range(4)]
        data={m:[v[k] for k in keys] for m,v in g.items()}
        totals={m:sr.pool(rows) for m,rows in data.items()}
        tasks[task]={m:sr.describe(rows,data["standard"],totals,m,draws,reference="shrink")
                     for m,rows in data.items()}
    return serialize_records(dict(tasks=tasks,updates=sum(a["blocks"]*4 for g in tasks.values() for a in g.values()),
               benchmarks=sum(len(b["results"]) for c in synthetic for b in c["shapes"]),micro=table,
               probes=sr.probes(kernels,("shrink",)),configs={k:choice[k]["config"] for k in p.TUNE},
               files=source,protocol=protocol,choice=pick))


def rows(d):
    out=[]
    for task,g in d["tasks"].items():
        for mode,a in g.items():
            z=a["rate"]
            b=a["vs_shrink"]
            out.append(dict(task=task,profile=mode,**{key:a[key] for key in sr.FIELDS[2:17]},
                tps=z["candidate_tps"],gain=z["gain_pct"],low=z["ci95_pct"][0],high=z["ci95_pct"][1],
                vs_shrink=b["gain_pct"],low_vs_shrink=b["ci95_pct"][0],high_vs_shrink=b["ci95_pct"][1],
                min_pair_gain=min(a["pair_gains"].values()),max_pair_gain=max(a["pair_gains"].values())))
    return out


def short(d,table):
    if not d:
        return []
    entries=[]
    for row in rows(d):
        entries.append([sr.TASKS[row["task"]],NAMES[row["profile"]],row["full_miss"],row["short_miss"],
                       f"{row['exact']}/48",f"{row['tps']:,.0f}",f"{row['gain']:+.2f}",
                       f"{row['vs_shrink']:+.2f}"])
    return ["## 两块并行累加与单块的直接比较",
        "更新 LoRA 配置前，先在六张 A800 上用合成矩阵测试 48 种参数。分块数限于 1 和 2。另以默认块形状单独测试双块。复用上一轮的学生和题目，重新分配问题和随机数流。在四套配置上实际执行 1,536 次更新，每次恢复起点。",
        table(["任务","配置","完整差异","短前缀差异","更新相同","token/s","相对默认 %","相对单块 %"],entries),
        "每行包含 1,536 对完整回答、3,072 对短前缀。更新检查对照同一配置的两次完整调用。不同配置之间可产生不同回答。详见[两块累加的条件、校准和配对区间](atomic_replay.md)。"]


def article(d):
    from .next_report import mdtable as table,ci
    def tile(c):
        return f"{c['block_m']}×{c['block_n']}×{c['block_k']}，{c['num_warps']} 个 warp，{c['split_k']} 块"
    bench=[[x["m"],NAMES[x["mode"]],tile(x["config"]),f"{x['us']:.3f}",x["changes"],
            f"{x['max_error']:.3g}"] for x in d["micro"]]
    details=[]
    for k,g in d["tasks"].items():
        for m,a in g.items():
            details.append([sr.TASKS[k],NAMES[m],a["at132"],a["at192"],a["changed_against_standard"],
                   f"{a['full_grad_error']*100:.5f}",ci(a["rate"]["ci95_pct"]),
                   ci(a["vs_shrink"]["ci95_pct"])])
    parts=["# vLLM 中 LoRA 分块累加的重放检查",
        "第一轮实验发现单块设置可以稳定重复生成，但会损失部分吞吐。这里保留安装包里的归约实现，检验在当前 Qwen3-0.6B、Q 和 V 的秩 8 适配器及同步蒸馏条件下，使用两个分块能否减少这一代价。",
        *short(d,table),
        "## 为什么单独检查两块",
        "对于一个先清零的 FP32 输出位置，假设仅有两个确定的有效贡献 x、y。两者都可由目标格式表示，加零不改变数值，按相同规则舍入，排除非有限数、非正规数和有符号零的差别。每次原子累加可按某种顺序串行解释，两种次序都得到 round(x+y)。论证只涉及这一处写出顺序。块内计算也要相同。它无法保证不同批大小、请求调度或其他算子的重复性。",
        "三个非零项就可能产生顺序差异。例如依次用 FP32 在最近偶数舍入规则下累加 2²⁴、−2²⁴、1 得到 1，若先把 1 加到 2²⁴ 则得到 0。测试脚本同时检查了 262,144 对有限数和这三项的所有排列。",
        "本机安装的 vLLM 0.23.0 在 shrink 前把输出清零，多块时在 kernel_utils.py 调用原子加法。默认小矩阵的 split_k 为 64，但宽度 1,024、块宽 256 时至多四个块读取有效列。其余分块即使发射，也没有新的非零贡献。实验同时保留原默认组。",
        "已有[确定性分块 LoRA 工作](https://arxiv.org/abs/2611.10334)讨论了固定顺序的多块归约和重复推理。这里比较本机原有实现的不同启动参数，并检查随机生成、短前缀及同一更新后的状态。没有测该论文提出的内核。",
        "## 合成矩阵只用于选参数",
        "每张卡取 8、16、512、2,048 行独立 BF16 输入，宽 1,024，三个切片，秩 8。每个形状比较默认设置与 48 套候选，打乱测量顺序。以 17 次独立调用中的第一项为参照，逐位检查 FP32 输出，并与 CPU FP64 比较。只在合成程序运行期间替换获取启动参数的函数。安装包文件保持原样。",
        "每张卡每套参数另预热 CUDA Graph，计时 9 轮，每轮重放 16 个图，每图 8 次清零和 shrink。下表先对同一卡取每次调用的时间中位数，再对六卡取中位数。每行有 96 次重复检查。微秒是 GPU 事件时间，未计模型其余部分。",
        table(["行数","组别","矩阵块 M×N×K 与并行度","微秒","有差调用","最大参考差"],bench),
        "每个行数组有两种校准形状。要求六卡全部重复无差、参考最大绝对误差小于 0.005。按相对默认中位数时长的几何平均数选最小项。校准过程没有接触真实回答。真实引擎通过配置文件读取这些参数。引擎启动时另做 16 与 512 行的独立输入检查。",
        "## 逐个验证问题重放",
        "每项任务保留全部 12 个在先前训练 100 步的学生，按学生重排 128 道验证题。每个起点恢复同一个学生和空的 AdamW 状态，各跑两次完整生成和 132、192 两个截点。完整调用的顺序按方案轮换，固定以 full_a 作参照。四个阶段中三组卡各测全部四种配置一次。",
        table(["任务","配置","132 差异","192 差异","跨配置","梯度差 %","相对默认 95%","相对单块 95%"],details),
        "跨配置列比较本组 full_a 与默认组 full_a，在 1,536 对回答中计数。梯度差是配置内两次完整调用的平均相对二范数误差。每行只用两次完整调用共 96 步的监督位置总数除以实际总秒数，包含逐步刷新 LoRA、生成、训练及同步。时间不含引擎启动、探针和恢复起点。按卡组分层，各组四个学生配对重抽 20,000 次。区间未包含更换机器、题库或其他批次安排的变异。",
        "判断设置能否用于嵌套前缀实验，需要同时看完整重放和缩短前缀的差异数。零差异仅适用于这些输入和调用方式。跨配置的生成长度也可能变化。数据不支持对任意调度下的确定性、最终准确率或多步收敛作保证。",
        "可查阅[实验方案](atomic/protocol.json)、[全部校准分数](atomic/choice.json)、[配置文件]("+p.path("selected").removeprefix("next/")+")、[表格](atomic/replay.csv)和[逐项汇总](atomic/summary.json)。"]
    return "\n\n".join(parts)+"\n"


def export(d):
    buf=io.StringIO()
    data=rows(d)
    w=csv.DictWriter(buf,fieldnames=list(data[0]))
    w.writeheader()
    w.writerows(data)
    runtime.save_text(p.DIR+"/replay.csv",buf.getvalue())
    runtime.save_text("next/atomic_replay.md",article(d))
    runtime.save(TARGET,d)


def snapshot():
    if not (runtime.ROOT/TARGET).is_file():
        return {}
    d=read(TARGET)
    assert d==summary()
    return d
