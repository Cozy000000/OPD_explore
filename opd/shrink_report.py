"""Pair-preserving calculations for the vLLM LoRA reduction intervention."""
import csv
import io
from statistics import mean

import numpy as np

from . import runtime,shrink_trial as s
from .analysis import read,effect
from .online_stats import serialize_records


NAMES={"standard":"默认","shrink":"仅 LoRA","invariant":"全局模式"}
TASKS={"gsm":"GSM8K","math":"MATH 整数"}
FIELDS=("task","profile","full_miss","full_pairs","short_miss","short_pairs","at132","at192",
        "matching_states","exact","changed_against_standard","full_grad_error","full_kl_abs",
        "tokens","seconds","generate_ms","adapter_ms","tps","gain","low","high","vs_invariant",
        "min_pair_gain","max_pair_gain")


def differences(x,y):
    assert len(x)==len(y)==32 and all(len(h)==64 for h in x+y)
    return {i for i,(a,b) in enumerate(zip(x,y)) if a!=b}


def check_case(r,pair,profile):
    k,seed,j=r["task"],r["seed"],r["group"]
    ix=s.SEEDS[k].index(seed)
    assert r["noise"]==905000000+seed*100+2*j and r["profile"]==profile
    assert ix%3==s.PAIRS.index(pair) and r["order"]==s.order(ix+j)
    assert list(r["steps"])==r["order"] and set(r["comparisons"])==set(s.ARMS[1:])
    full=r["steps"]["full_a"]
    for label,b in r["steps"].items():
        assert b["file"]==full["file"] and len(b["state"])==len(b["file"])==64
        assert b["seconds"]==max(b["wall"])/1000. and 0.<b["load"]<b["seconds"]
        assert 0.<b["call"]<b["seconds"] and b["tokens"]==sum(b["per_rank"])
        assert len(b["ids"])==len(b["per_rank"])==len(b["wall"])==2
        assert b["limit"]==s.LENGTHS[label] and 32<=b["tokens"]<=32*b["limit"]
        if label=="full_a":
            continue
        h=str(b["limit"])
        v=r["comparisons"][label]
        assert len(v["rows"])==2 and v["grad"]["ref_norm"]>0
        bad=differences(b["digest"][h],full["digest"][h])
        assert bad=={16*t+x["index"] for t,row in enumerate(v["rows"]) for x in row}
        assert len(bad)==sum(map(len,v["rows"]))
        for rank,row in enumerate(v["rows"]):
            for f in row:
                assert 0<=f["index"]<16 and max(f["received"],f["expected"])<=int(h)
                assert f["token_mismatches"] or f["received"]!=f["expected"] or f["ended"]!=f["expected_eos"]
            if label=="full_b":
                assert (not row)==(b["ids"][rank]==full["ids"][rank])
        if label=="full_b" and b["state"]==full["state"]:
            assert v["grad"]["rel_l2"]==0.


def observations():
    spec=read(s.SPEC)
    assert spec==s.spec() and spec["config"]==read(s.CONFIG)
    spec_sha=runtime.digest(runtime.ROOT/s.SPEC)
    groups={k:{mode:{} for mode in s.MODES} for k in s.TASKS}
    kernels={mode:[] for mode in s.MODES}
    source=None
    for pair in s.PAIRS:
        for mode in s.MODES:
            stem=f"next/shrink_{pair}_{mode}"
            meta=read(stem+"_environment.json")
            assert (meta["mode"],meta["pair"],meta["phase"])==(mode,pair,s.selected(mode,pair))
            assert meta["spec"]==spec_sha and meta["physical_devices"]==list(map(int,pair))
            assert len(meta["control"])==len(meta["gpus"])==2
            for rank,x in enumerate(meta["control"]):
                assert x["nested"] and x["response_change"]
                engine=x["engine"]
                assert engine["gpu"]==meta["gpus"][rank]["uuid"]==spec["mapping"][pair][rank]
                assert engine["versions"]==spec["engine"]
                s.check_probe(engine,mode)
                p=engine["probe"]
                source=source or p["files"]
                assert p["files"]==source and set(p["measurements"])=={"16","512"}
                kernels[mode].append(p["measurements"])
            data=read(stem+".json")
            ids=[(k,seed,j) for k in s.TASKS for seed in s.SEEDS[k][s.PAIRS.index(pair)::3] for j in range(4)]
            assert [(r["task"],r["seed"],r["group"]) for r in data]==ids
            requests=[]
            for r in data:
                check_case(r,pair,mode)
                requests.extend(b["adapter_id"] for b in r["steps"].values())
                groups[r["task"]][mode][(r["seed"],r["group"])]=r
            assert requests==list(range(8,136))
    for k,g in groups.items():
        for seed in s.SEEDS[k]:
            starts={g[m][(seed,j)]["steps"]["full_a"]["file"] for j in range(4) for m in s.MODES}
            assert len(starts)==1
        assert len({r["steps"]["full_a"]["file"] for r in g["standard"].values()})==12
    return groups,kernels,source


def probes(raw,unsplit=("shrink","invariant")):
    out={}
    for mode,devices in raw.items():
        assert len(devices)==6
        out[mode]={}
        for m in ("16","512"):
            z=[r[m] for r in devices]
            cfg=z[0]["config"]
            for r in z:
                assert r["config"]==cfg and r["repeat"]==64 and 0<=r["changed"]<=r["positions"]
                assert 0<=r["changed_bf16"]<=r["changed"] and 0<=r["varying_calls"]<64
                assert (r["max_repeat"]==0)==(r["changed"]==0)==(r["varying_calls"]==0)
            out[mode][m]=dict(config=cfg,comparisons=63*len(z),
                **{key:sum(r[key] for r in z) for key in ("changed","changed_bf16","varying_calls","positions")},
                **{key:max(r[key] for r in z) for key in ("max_repeat","max_error")})
    for m in ("16","512"):
        base=out["standard"][m]["config"]
        for a in unsplit:
            assert out[a][m]["config"]==dict(base,split_k=1)
    return out


def pool(rows):
    return np.asarray([[v["tokens"],v["seconds"]] for r in rows for label in ("full_a","full_b")
                       for v in [r["steps"][label]]]).reshape(12,8,2).sum(axis=1)


def describe(rows,base,total,mode,draws,reference="invariant"):
    n=len(rows)
    assert n==48
    def misses(label):
        return [x for r in rows for rank in r["comparisons"][label]["rows"] for x in rank]
    steps=[r["steps"] for r in rows]
    repeats=[(r["full_a"],r["full_b"]) for r in steps]
    full=misses("full_b")
    a,b=misses("cut132"),misses("cut192")
    grads=[r["comparisons"]["full_b"]["grad"]["rel_l2"] for r in rows]
    starts=[r["steps"]["full_a"]["digest"]["256"] for r in base]
    other=sum(len(differences(z["full_a"]["digest"]["256"],x)) for z,x in zip(steps,starts))
    same=[u["state"]==v["state"] for u,v in repeats]
    both=[u["ids"]==v["ids"] and u["kl"]==v["kl"] and eq for (u,v),eq in zip(repeats,same)]
    x,y=total["standard"],total[mode]
    def rate(x):
        return x[:,0].sum()/x[:,1].sum()
    by_pair={p:100.*(rate(y[i::3])/rate(x[i::3])-1.) for i,p in enumerate(s.PAIRS)}
    return dict(full_miss=len(full),short_miss=len(a)+len(b),full_pairs=n*32,short_pairs=n*64,
        at132=len(a),at192=len(b),matching_states=sum(same),exact=sum(both),blocks=n,
        full_grad_error=mean(grads),max_grad_error=max(grads),
        full_kl_abs=mean(abs(u["kl"]-v["kl"]) for u,v in repeats),
        changed_against_standard=other,grad_equal=sum(v==0. for v in grads),
        full_seed_miss=len({r["seed"] for r in rows if any(r["comparisons"]["full_b"]["rows"])}),
        short_seed_miss=len({r["seed"] for r in rows if any(any(r["comparisons"][l]["rows"])
            for l in ("cut132","cut192"))}),
        earliest=min((v["first"] for v in full+a+b if v["first"] is not None),default=None),
        tokens=int(y[:,0].sum()),seconds=float(y[:,1].sum()),
        generate_ms=1000.*mean(u["call"] for pair in repeats for u in pair),
        adapter_ms=1000.*mean(u["load"] for pair in repeats for u in pair),
        pair_gains=by_pair,rate=effect(x,y,draws),**{"vs_"+reference:effect(total[reference],y,draws)})


def summary():
    groups,kernels,source=observations()
    tasks={}
    draws=(np.random.default_rng(260905).integers(4,size=(20000,3,4))*3+
           np.arange(3)[None,:,None]).reshape(20000,12)
    for task,g in groups.items():
        keys=[(seed,j) for seed in s.SEEDS[task] for j in range(4)]
        data={m:[v[k] for k in keys] for m,v in g.items()}
        totals={m:pool(rows) for m,rows in data.items()}
        tasks[task]={m:describe(rows,data["standard"],totals,m,draws) for m,rows in data.items()}
    blocks=sum(q["standard"]["blocks"] for q in tasks.values())
    return serialize_records(dict(tasks=tasks,blocks=blocks,updates=blocks*len(s.MODES)*len(s.ARMS),
        probes=probes(kernels),files=source,protocol=runtime.digest(runtime.ROOT/s.SPEC)))


def rows(d):
    data=[]
    for k,g in d["tasks"].items():
        for mode,a in g.items():
            z=a["rate"]
            data.append(dict(task=k,profile=mode,**{key:a[key] for key in FIELDS[2:17]},
                tps=z["candidate_tps"],gain=z["gain_pct"],low=z["ci95_pct"][0],high=z["ci95_pct"][1],
                vs_invariant=a["vs_invariant"]["gain_pct"],
                min_pair_gain=min(a["pair_gains"].values()),max_pair_gain=max(a["pair_gains"].values())))
    return data


def export(d):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=FIELDS)
    w.writeheader()
    w.writerows(rows(d))
    runtime.save_text("next/shrink.csv",buf.getvalue())
    runtime.save("next/shrink_summary.json",d)


def snapshot():
    if not (s.ROOT/"shrink_summary.json").is_file():
        return {}
    d=read("next/shrink_summary.json")
    assert d==summary()
    return d


def section(d,table,ci,brief=False):
    if not d:
        return []
    first=[]
    speed=[]
    for k,g in d["tasks"].items():
        for m,a in g.items():
            t=a["rate"]
            first.append([TASKS[k],NAMES[m],a["full_miss"],a["at132"],a["at192"],
                        f"{a['exact']}/48",f"{100*a['full_grad_error']:.4f}",a["changed_against_standard"]])
            speed.append([TASKS[k],NAMES[m],f"{t['candidate_tps']:,.0f}",
                f"{t['gain_pct']:+.2f}",ci(t["ci95_pct"]) if m!="standard" else "—",
                f"{a['seconds']*1000/96:.1f}",f"{a['generate_ms']:.1f}",f"{a['adapter_ms']:.2f}"])
    parts=["## 哪种 LoRA 配置能重复相同的生成和更新",
        "针对外部引擎的前缀分叉，在同一台机器上轮换三种 vLLM 配置。默认配置在 LoRA 的第一个矩阵乘法中分块累加。仅 LoRA 一行把该计算的 split_k 设成 1。全局模式启用 [vLLM 自带的批次不变功能](https://docs.vllm.ai/en/stable/features/batch_invariance/)。两种设置都使用现有实现。",
        "每项任务取 12 个训练满 100 步的完整生成学生，每个学生用相同 128 个验证问题，分成四批。每批从同一学生和空 AdamW 状态分别执行两次完整更新与两个固定上限的短更新，轮换四次调用的顺序，更新后均回滚。首个完整调用作为参照按标签指定，实际执行顺序轮换。相同任务和学生的三种配置始终在同一组双卡。",
        table(["任务","配置","重复分叉","132 分叉","192 分叉","完整更新一致","平均梯度差 %","跨配置分叉"],first),
        "前三个计数各以 1,536 对回答为分母，比较同一配置的 token、长度和 EOS。更新一致还要求完整生成的 KL、梯度、参数和 AdamW 状态相同。梯度差是两次完整梯度之差的范数除以参照范数。跨配置列只比较各自指定的完整调用与默认配置。未发现分叉只限于所测请求和形状。",
        table(["任务","配置","token/s","相对默认 %","95%","步时 ms","生成 ms","导出 ms"],speed),
        "每行合并 96 次完整训练更新的监督位置与实际时间。独立启动和复原状态不计时，逐步导出、进程通信、加载、生成和学生训练均计时。每项任务在三组卡内分别对四个学生做配对重抽样，共 20,000 次。问题和设备复用，区间仅描述这些学生的变动。跨配置的回答长度与数值可能变化，吞吐变化包含这部分影响。"
        "原始外部引擎试验的失败记录保留。后续对照不改变该结论。见[配置与轮换方案](shrink_protocol.json)、[表格](shrink.csv)和[逐项汇总](shrink_summary.json)。"]
    if brief:
        return parts
    probe=[]
    for mode,entries in d["probes"].items():
        for size,z in entries.items():
            probe.append([NAMES[mode],size,z["config"]["split_k"],f"{z['varying_calls']}/378",
              f"{z['changed']:,}/{z['positions']:,}",f"{z['changed_bf16']:,}",f"{z['max_repeat']:.3g}",f"{z['max_error']:.3g}"])
    return parts+["### 独立调用安装包里的 LoRA 内核",
        "[Balusamy 和 Mohan](https://arxiv.org/abs/2611.10334) 研究过 LoRA 分块累加、缓存差异和重复推理，还实现了固定次序的多块归约。本节检验的是在同步 OPD 中改变一个配置后，实际回答前缀及其后续 KL、参数和优化器能否一起复现。这里没有实现或评测他们的确定性多块内核。",
        "三组配置各覆盖六张卡。每卡固定随机 BF16 输入，矩阵宽 1,024、秩 8、三个切片。每个行数预热八次，随后连续调用 64 次。分别与本卡第一次的 FP32 输出和 CPU FP64 矩阵乘法核对。每卡 63 个对照，表内汇总六张卡。BF16 列将两次输出再舍入到 BF16 后比较。",
        table(["配置","行数","分块数","有差调用","有差坐标 / 全部","BF16 有差","最大重复差","最大参考差"],probe),
        "本机 vLLM 0.23.0 的 lora_shrink_op.py 与 kernel_utils.py 在 split_k 大于 1 时调用原子加法，等于 1 时直接写结果。默认行数小于 128 时分成 64 块，否则分成 8 块。使用[选择性设置](lora_config/NVIDIA_A800_SXM4_80GB_SHRINK.json)保留其余块尺寸。内核检查记录四份库源码的 SHA-256。独立输入中的位差与实际生成中何时分叉没有逐项对应关系，无法断言所有不一致都来自某一条指令。"]
