"""All horizons on the same prompts and latent trajectories, bootstrap seed clusters."""
from . import rescale as r
from .analysis import read,interval
from .tail_effect import signs,holm
import numpy as np


def compare(task):
    rec=read(f"next/rescale_{task}.json")
    env=read(f"next/rescale_{task}_environment.json")
    assert env["spec"]==r.protocol() and env["task"]==task
    assert [(x["seed"],x["group"]) for x in rec]==[(s,j) for s in r.SEEDS for j in range(r.BLOCKS)]
    for x in rec:
        assert x["nested"] and x["order"]==r.order(r.SEEDS.index(x["seed"])+x["group"])
        assert x["u"]==r.slots(x["seed"])[x["group"]]
        stats=x["steps"]
        assert list(stats)==x["order"]
        def lengths(key):
            return sum((a["sequence_lengths"] for a in stats[key]["gpus"]),[])
        latent=lengths("full1024")
        assert len(latent)==32
        for k in r.LIMITS:
            full,short="full"+str(k),"l2"+str(k)
            a,b=stats[full],stats[short]
            assert a["limit"]==b["limit"]==k and a["u"]==b["u"]==x["u"]
            assert a["seed"]==b["seed"]==r.draw_id(x["seed"],x["group"]+1)
            end=r.Scheduled("l2",0,0,None,k,x["u"]).target
            assert b["scheduled_cut"]==end
            assert lengths(full)==[min(n,k) for n in latent]
            assert lengths(short)==[min(n,end) for n in latent]
            for key in (full,short):
                y=stats[key]
                assert y["tokens"]==sum(lengths(key)) and abs(y["mass"]-1)<1.e-5
                assert min(v["min_weight"] for v in y["gpus"])>=0
                assert max(v["max_weight"] for v in y["gpus"])*a["tokens"]<=4.00001
    rng=np.random.default_rng(2026122508)
    draws=rng.integers(len(r.SEEDS),size=(20000,len(r.SEEDS)))
    groups={}
    estimates=[]
    for k in r.LIMITS:
        ref,new="full"+str(k),"l2"+str(k)
        def vals(row):
            a,b=row["steps"][ref],row["steps"][new]
            return [a["tokens"],a["seconds"],b["tokens"],b["seconds"],
                    sum(g["positive_positions"] for g in b["gpus"])]
        totals=np.asarray([vals(x) for x in rec]).reshape(len(r.SEEDS),r.BLOCKS,5).sum(1)
        def ratio(m):
            n,ta,u,tb,v=m.T
            return 100.*(u*ta/(tb*n)-1)
        per=ratio(totals)
        bootstrap=ratio(totals[draws].sum(1))
        gain=float(ratio(totals.sum(0)))
        estimates.append((per,bootstrap,gain))
        n,ta,u,tb,v=totals.sum(0)
        natural=[z for x in rec for q in x["steps"][ref]["gpus"] for z in q["sequence_lengths"]]
        gerr=np.asarray([x["grad"][str(k)]["rel_l2"] for x in rec])
        groups[str(k)]=dict(full_tps=float(n/ta),candidate_tps=float(u/tb),gain=gain,
            ci95=interval(bootstrap),paired_per_seed=per.tolist(),
            full_tokens=int(n),visible_tokens=int(u),positive_tokens=int(v),realized_mean=float(np.mean(
               [x["steps"][new]["scheduled_cut"] for x in rec])),
            positive_gain=float(100*(v*ta/(tb*n)-1.)),time_saved=float(100*(1.-tb/ta)),
            fewer=float(100*(1.-u/n)),at_limit=float(np.mean(np.array(natural)==k)),
            mean_relative=float(gerr.mean()),max_relative=float(gerr.max()))
    x,y=estimates[0],estimates[-1]
    diff=(y[0]-x[0]).tolist()
    change=dict(gain_change=y[2]-x[2],ci95=interval(y[1]-x[1]),seed_deltas=diff,sign=signs(diff))
    return dict(groups=groups,change=change,blocks=len(rec),cache=env["capacity"])


def summary():
    d={task:compare(task) for task in r.TASKS}
    h=holm({task:x["change"]["sign"]["p"] for task,x in d.items()})
    for k,x in d.items():
        x["change"]["sign"]["holm"]=h[k]
    return d


def snapshot():
    if not (r.ROOT/"rescale_summary.json").is_file():
        return {}
    d=read("next/rescale_summary.json")
    assert summary()==d
    return d


def section(d,table,ci):
    if not d:
        return []
    lines=[]
    stats=[]
    for k,u in d.items():
        lab="GSM8K" if k=="gsm" else "MATH 整数"
        for limit,x in u["groups"].items():
            lines.append([lab,limit,f"{x['at_limit']*100:.1f}",f"{x['full_tps']:,.0f}",
                f"{x['candidate_tps']:,.0f}",f"{x['fewer']:.2f}",f"{x['time_saved']:.2f}",
                f"{x['gain']:+.2f}",ci(x["ci95"]),f"{x['positive_gain']:+.2f}",
                f"{100*x['mean_relative']:.1f}"])
        y=u["change"]
        stats.append([lab,f"{y['gain_change']:+.2f}",ci(y["ci95"]),f"{y['sign']['higher']}/12",
                     f"{y['sign']['holm']:.5f}"])
    return ["## 固定潜在轨迹，只改变训练上限",
        "观察到两项任务的速度符号不同时，再用新种子做上限干预。每个任务 12 个种子，每种子 6 个起点。每个起点保留同一模型、提示、噪声和容量为 1,024 个回答位置的缓存，运行三个上限各自的完整生成和四终点投影方案。逐行验证六条路径的有效 token 和 EOS 嵌套。只让 256 上限的完整更新推进模型。三种上限都匹配四块幂律的期望轮数比例。上限变化时参照目标本身也变化。",
        "六个方法轮换执行顺序。每种子将单位区间六等分，各取一个均匀数再随机排到六个起点，三个上限共享该随机数。因此按完整种子重采样。正权增幅仅计实际权重大于零的位置，梯度列是单次抽样相对该上限完整 LoRA 梯度的平均相对 L2 误差。",
        table(["任务","上限","触顶 %","完整 token/s","投影 token/s","位置少 %","时间少 %","增幅 %","95%","正权增幅 %","梯度误差 %"],lines),
        table(["任务","1024 减 256，增幅差 pp","95% pp","增幅更大","校正 p"],stats),
        "主比较是各任务内 1,024 对 256 的吞吐增幅差。双侧精确符号检验使用 12 个配对种子，在两个任务间做 Holm 校正。这里检验的是步时和可见位置的实际变化。没有用较长上限独立训练到收敛，不能由此推断长回答准确率。见[设计](rescale_protocol.json)、[权重核验](rescale_weights.json)及[汇总](rescale_summary.json)。"]
