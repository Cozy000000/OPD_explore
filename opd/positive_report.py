"""Separate worst-case risk, actual gradient MSE, and throughput including positive weight counts."""
from statistics import mean
import numpy as np

from .analysis import read,interval,effect
from .online_stats import all_endpoints,serialize_records
from .tail_effect import signs,holm
from .unit_report import passed
from . import positive_trial as p
from .positive import select


def boot(n):
    return np.random.default_rng(2604111).integers(n,size=(20000,n))


def branch(k):
    records=read(f"next/positive_{k}.json")
    info=read(f"next/positive_{k}_environment.json")
    assert info["spec"]==p.protocol() and info["task"]==k
    assert [(x["seed"],x["step"]) for x in records]==[(s,i) for s in p.SEEDS for i in p.STATES]
    expected={r.cut:r.p for r in p.ROWS}
    low=1.
    for x in records:
        a=x["methods"]
        assert set(a)==set(p.NAMES)
        for name in ("positive","posmean"):
            assert {b["end"]:b["p"] for b in a[name]["branches"]}==expected
        for b,c in zip(a["positive"]["branches"],a["posmean"]["branches"]):
            assert b["n"]==c["n"] and b["end"]==c["end"]
            assert b["leverage"]<=4.00001
            low=min(low,b["min_ratio_to_visible"])
        for m in a.values():
            assert abs(m["relative_mse"]-sum(b["p"]*b["deviation"]["rel_l2"]**2 for b in m["branches"]))<1.e-9
    assert low>=p.RHO-1.e-6
    stats=all_endpoints(records)
    checks={s:passed(stats[s]) for s in ("positive","unit","l2","minimax","robust")}
    s=len(p.SEEDS)
    def avg(m):
        return np.array([x["methods"][m]["relative_mse"] for x in records]).reshape(s,-1).mean(1)
    ref,new=avg("l2"),avg("positive")
    indices=boot(s)
    return serialize_records(dict(methods=stats,checks=checks,minimum=low,states=len(records),
        reduction=100*(1-new.mean()/ref.mean()),
        ci=interval(100*(1-new[indices].mean(1)/ref[indices].mean(1))),
        delta=list(new-ref),sign=signs((new-ref).tolist())))


def measure(k):
    records=read(f"next/positive_time_{k}.json")
    assert read(f"next/positive_time_{k}_environment.json")["scenario"]==dict(task=k)
    assert [(r["seed"],r["group"]) for r in records]==[(s,i) for s in p.TIMING for i in range(6)]
    data={m:[] for m in p.WALL}
    err={m:[] for m in p.WALL}
    for r in records:
        i=(p.TIMING.index(r["seed"])+r["group"])%len(p.WALL)
        assert r["prefix_match"] and tuple(x["variant"] for x in r["steps"])==p.WALL[i:]+p.WALL[:i]
        d={x["variant"]:x for x in r["steps"]}
        assert len({x["u"] for x in d.values()})==1
        assert len({x["seed"] for x in d.values()})==1
        lens=sum((g["sequence_lengths"] for g in d["full"]["gpus"]),[])
        for key,x in d.items():
            h=x["scheduled_cut"] or 256
            assert [min(v,h) for v in lens]==sum((g["sequence_lengths"] for g in x["gpus"]),[])
            assert abs(x["mass"]-1)<1.e-5
            assert x["seconds"]==max(g["wall"] for g in x["gpus"])/1000.
            n=x["tokens"]
            if key=="positive":
                assert select(p.ROWS,x["u"]).cut==h
                assert min(g["min_weight"] for g in x["gpus"])*n>=p.RHO-1.e-6
                assert max(g["max_weight"] for g in x["gpus"])*sum(lens)<=4.00001
            count=n if key=="full" else sum(g["positive_positions"] for g in x["gpus"])
            if key=="positive":
                assert count==n
            ess=n if key=="full" else 1./sum(g["weight_squared_sum"] for g in x["gpus"])
            data[key].append([n,count,ess,x["seconds"]])
            err[key].append(r["grad_vs_full"][key]["rel_l2"])
    s=len(p.TIMING)
    draws=boot(s)
    a={m:np.asarray(v).reshape(s,6,4).sum(1) for m,v in data.items()}
    def compare(i,m,base="full"):
        return effect(a[base][:,[i,3]],a[m][:,[i,3]],draws)
    out={m:dict(rate=compare(0,m),positive_rate=compare(1,m),ess_rate=compare(2,m),
             mean_error=mean(err[m]),tokens=int(a[m][:,0].sum()),nonzero=int(a[m][:,1].sum()))
         for m in p.WALL}
    out["positive"]["direct"]=compare(0,"positive","l2")
    out["positive"]["pass_speed"]=out["positive"]["rate"]["ci95_pct"][0]>=5. and out["positive"]["rate"]["gain_pct"]>=5.
    return serialize_records(out)


def snapshot():
    if not (p.ROOT/"positive_protocol.json").exists():
        return {}
    spec=read("next/positive_protocol.json")
    assert spec==p.protocol()
    h={k:read("next/positive_"+k+".json") for k in ("lp","paths","sharp")}
    data=dict(spec=spec,checks=h,branch={},speed={})
    for task in p.TASKS:
        if (p.ROOT/("positive_"+task+"_environment.json")).is_file():
            data["branch"][task]=branch(task)
        if (p.ROOT/("positive_time_"+task+"_environment.json")).is_file():
            data["speed"][task]=measure(task)
    if len(data["branch"])==len(p.TASKS):
        corrected=holm({k:x["sign"]["p"] for k,x in data["branch"].items()})
        for k,x in data["branch"].items():
            x["sign"]["holm"]=corrected[k]
    data["complete"]=len(data["branch"])==len(data["speed"])==len(p.TASKS)
    return data


def section(d,table,ci):
    if not d:
        return []
    cfg=d["spec"]
    test=d["checks"]
    lp=test["lp"]
    seq=test["paths"]
    sharp=test["sharp"]
    texts=["## 每个可见 token 都有正权重时的最优覆盖",
        "四终点方案的可见位置有时会分到零权重。现在给每个已见位置至少 ρ 倍的当前均匀权重。只要可见集合嵌套、逐次总权重为 1、每个位置的平均权重为 1/N，任意两个位置的权重乘积的期望就至少为 ρ/N²。于是条件均方误差至多为总体位置方差的 1−ρ 倍。",
        f"保留完整上限 256、单位置至多 4/N 和计划均值 {cfg['mean']:.6f}。已见位置保底比例最大能到 {100*cfg['maximum_floor']:.4f}%。"
        f"选取 ρ = 4/17，最后 52 个位置形成恰好达到界的例子。此时最大方差比为 13/17，最小可行计划均值为 {cfg['minimum']:.4f}。固定原均值后，线性时间算法给出如下六个终点。公式中的 P 表示已见前缀的均值，负系数抵消后每个已见位置仍获正权重。",
        table(["终点","概率","前缀均值组合，系数四舍五入"],[
         [r["cut"],f"{r['p']:.7f}"," ".join(f"{x:+.6f} P{h}" for h,x in r["terms"])]
          for r in cfg["rows"]]),
        f"验证了 {lp['lp']:,} 个独立线性规划，最优可见数的最大误差 {lp['worst']['visible']:.2e}。另外 {lp['suffix']:,} 个给定分布的可行性判定全部一致。"
        f"{seq['eos']:,} 组可变长度测试中，谱风险界的最大超出量为 {seq['worst']['risk']:.2e}。{sharp['cases']:,} 个取等例子的最大误差为 {sharp['error']:.2e}。"
        "证明和范围见[第 19 节](proof.md)。实测前固定了[分支与计时方案](positive_protocol.json)。"]
    if not d["complete"]:
        return texts
    lab={"gsm":"GSM8K","math":"MATH 整数"}
    names={"positive":"六终点保底","l2":"四终点投影","unit":"四终点原权重","minimax":"最坏风险最小",
           "robust":"风险受限拟合","posmean":"六终点直接平均","power":"共享幂律"}
    effects=[]
    for k,b in d["branch"].items():
        x=b["methods"]["positive"]
        s=b["sign"]
        effects.append([lab[k],f"{b['minimum']*100:.2f}",f"{x['max_leverage']:.4f}",
                 f"{100*x['mean_lora']['max_rel']:.3f}",f"{b['reduction']:+.2f}",ci(b["ci"]),
                 f"{s['lower']}/12",f"{s['holm']:.5f}","通过" if b["checks"]["positive"] else "未过"])
    rows=[]
    for k,a in d["speed"].items():
        for m in ("l2","positive"):
            r=a[m]
            v=r["rate"]
            rows.append([lab[k],names[m],f"{v['base_tps']:,.0f}",f"{v['candidate_tps']:,.0f}",
                f"{v['gain_pct']:+.2f}",ci(v["ci95_pct"]),f"{r['positive_rate']['gain_pct']:+.2f}",
                f"{r['ess_rate']['gain_pct']:+.2f}",f"{100*r['mean_error']:.1f}"])
    texts+=["### 风险界与模型梯度的差距",
       "每个任务另取 12 个训练种子，在第 0、4、16 次完整更新后的状态逐个生成所有可选分支。用独立自动微分得到的完整 LoRA 梯度作参考。下表的相对 MSE 用参考梯度平方范数归一化，不以各位置梯度的总体方差归一化。",
       table(["方法","GSM8K 相对 MSE","MATH 相对 MSE"],[
        [name,*[f"{d['branch'][k]['methods'][m]['mse']:.5f}" for k in ("gsm","math")]]
         for m,name in names.items()]),
       table(["任务","实测下限 %","最高倍数","均值最大误差 %","相对四终点投影降幅 %","95%","更低","校正 p","均值核验"],effects),
       "下限列为相对已见位置均匀权重的最低比例。最高倍数相对完整均匀权重。均值误差列为最差起点的 LoRA 条件均值相对误差。按种子将三个状态的 MSE 取平均，对两个任务做双侧精确符号检验和 Holm 校正。95% 区间重采样整个种子。",
       "### 独立的整步配对计时",
       "每项任务再用 12 个独立种子各取 6 个状态。三种方法轮换顺序，所有前缀与完整生成逐位置核对，只有完整更新推进参数。区间按种子配对重采样。最后一列为单次抽样的梯度相对误差均值。",
       table(["任务","方法","完整 token/s","候选 token/s","提速 %","95%","正权提速 %","有效数提速 %","梯度误差 %"],rows),
       "正权只计权重大于零的位置。有效数按每步权重平方和的倒数累计，体现权重集中程度。位置梯度可能高度相关，因此这个有效数不能代替答题准确率。[单步汇总](positive_summary.json)与[另行设计的固定步数训练](positive_fit_protocol.json)分开报告。"]
    return texts
