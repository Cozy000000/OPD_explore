"""Trace-minimizing completion for the last two atoms of the coverage law.

This file is the independent bisection solver. The packed PyTorch path in
coverage_reference.py uses two explicit redistributions over three groups.
"""
import numpy as np
from .analysis import read,resamples
from . import runtime
from .online_stats import all_endpoints,gains,paired,serialize_records
from .risk_report import comparisons
from .unit_report import passed

A1=64.*sum(j**-.5 for j in range(1,5))-178.
A0=.5-A1
PROB=np.array([A0,A1,.25,.25])
CUTS=np.array([132,133,192,256])

TRIAL=(2393,2411,2423,2437,2459,2473,2503,2521)
TIMED=(2551,2579,2593,2609,2621,2647,2657,2683)
STEPS=(0,4,16)
METHODS=("unit","l2","unitmean","power","robust")
T_SPEED=("full","unit","l2")
TASKS=("gsm","math")
ROOT=runtime.ROOT/"next"


def protocol():
    return dict(branch=dict(seeds=list(TRIAL),steps=list(STEPS),tasks=list(TASKS),
                   arms=list(METHODS),primary="l2 relative LoRA MSE against unit, average over states",
                   control="same operator, same stopping distribution, freshly generated prefixes",
                   criteria="conditional mean errors checked independently of MSE",
                   contrasts="seed-block paired intervals reported separately for GSM8K and MATH",
                   limits="designed after observing prior unit results, reuses task prompts, no training-quality claim"),
                speed=dict(seeds=list(TIMED),blocks=6,task="gsm",arms=list(T_SPEED),
                   primary="paired actual token throughput against unit and full, rotated order"),
                precision=dict(kl_abs=.0001,lora_and_hidden_rel=.01,lora_and_hidden_cosine=.9999,
                   max_leverage=4.),
                positions=[int(x) for x in CUTS],probability=PROB.tolist(),
                observations="U=n192+64 times count of completions with at least 192 tokens, including EOS at 192",
                design="prefix telescoping at 133, bounded simplex projection at 192, exact residual at 256",
                names={"l2":"minimum-square final pair","unit":"original four-stop coverage rule"},
                decoder=read("next/challenge_selection.json"),
                policies={k:runtime.digest(ROOT/(k+".json")) for k in
                     ("unit_protocol","token_plans","minimax","transport")})


def solve(lengths):
    """Independent four-coordinate oracle using per-group multiplicities."""
    lengths=np.asarray(lengths,dtype=np.int64)
    if not len(lengths) or lengths.min()<1 or lengths.max()>256:
        raise ValueError("invalid potential lengths")
    n=np.minimum(lengths[:,None],CUTS).sum(0)
    count=np.diff(np.r_[0,n])
    U=n[2]+64*int(sum(lengths>=192))
    P=np.tri(4)/n[:,None]
    old=np.array([P[0],P[1],3*P[2]-4*(PROB[:2]@P[:2]),4*P[3]-3*P[2]])
    z=P.copy()
    z[1]=(P[1]-A0*P[0])/(1-A0)
    A=PROB[:2]@z[:2]
    bound=4.*(1./U-A[:3])
    assert bound.min()>-1.e-12 and count[:3]@bound>1.-1.e-12
    lower,upper=0.,4./U
    for _ in range(53):
        L=(lower+upper)/2
        if count[:3]@np.clip(L-2.*A[:3],0.,bound)<1.:
            lower=L
        else:
            upper=L
    z[2,:3]=np.clip(upper-2.*A[:3],0.,bound)
    z[3]=4.*(P[3]-A)-z[2]
    # Error lower bound for arbitrary signed causal weights with row sum 1.
    gap=np.diff(1./n)*-1
    s=np.cumsum(PROB[::-1])[::-1]
    floor=n[-1]*np.dot(gap,(1.-s[1:])/s[1:])
    unbound=2.*(P[2]-A)
    clipped=bool(np.any(((unbound[:3]-bound)>1.e-12)&(count[:3]>0)))
    positive=count>0
    risks={}
    for name,w in (("unit",old),("l2",z)):
        assert np.max(abs(w@count-1.))<1.e-10
        assert np.max(abs(PROB@w-1./n[-1]))<1.e-10
        assert w[:,positive].min()>-1.e-11 and w[:,positive].max()*n[-1]<=4.+1.e-10
        M=(np.sqrt(n[-1]*PROB)[:,None]*(w-1./n[-1]))*np.sqrt(count)[None,:]
        risks[name]=dict(trace=float((M*M).sum()),
                         largest=float(np.linalg.svd(M,compute_uv=False)[0]**2))
    assert floor<=risks["l2"]["trace"]+1.e-10
    if not clipped:
        assert abs(floor-risks["l2"]["trace"])<1.e-10
    assert risks["l2"]["trace"]<=risks["unit"]["trace"]+1.e-10
    return z,dict(floor=floor,clipped=clipped,**risks)


def length_replay():
    groups={}
    for name in ("pairs_unit","pairs_challenge","pairs_live","pairs_code",
                 "pairs_large_teacher","pairs_large_student"):
        rows=[]
        for r in read(f"next/{name}.json"):
            full=next(x for x in r["steps"] if x["variant"]=="full")
            lengths=sum((g["sequence_lengths"] for g in full["gpus"]),[])
            rows.append(solve(lengths)[1])
        stats={m:{k:np.mean([r[m][k] for r in rows]) for k in ("trace","largest")}
                  for m in ("unit","l2")}
        groups[name]=dict(n=len(rows),clipped=sum(r["clipped"] for r in rows),
             reduction=100.*(1.-stats["l2"]["trace"]/stats["unit"]["trace"]),**stats)
    return serialize_records(groups)


def branches(task):
    rows=read(f"next/balance_{task}.json")
    assert [(v["seed"],v["step"]) for v in rows]==[(s,i) for s in TRIAL for i in STEPS]
    summaries=all_endpoints(rows)
    assert set(summaries)==set(METHODS)
    contrasts=comparisons(rows,{"l2":tuple(k for k in METHODS if k!="l2")})
    for row in rows:
        m=row["methods"]
        a,b=m["unit"]["branches"],m["l2"]["branches"]
        assert len(a)==len(b)==4
        for x,y in zip(a,b):
            assert [x[k] for k in ("end","n","p")]==[y[k] for k in ("end","n","p")]
    return dict(summary=summaries,contrasts=contrasts,
                checks={m:passed(summaries[m]) for m in ("unit","l2","robust")},
                states={str(j):{m:np.mean([v["methods"][m]["relative_mse"] for v in rows
                                         if v["step"]==j]) for m in METHODS} for j in STEPS})


def speed(path="next/balance_speed.json"):
    rows=read(path)
    assert [(r["seed"],r["group"]) for r in rows]==[(s,i) for s in TIMED for i in range(6)]
    totals={k:[] for k in T_SPEED}
    for row in rows:
        d={z["variant"]:z for z in row["steps"]}
        a,b=d["unit"],d["l2"]
        assert a["tokens"]==b["tokens"] and a["scheduled_cut"]==b["scheduled_cut"]
        assert [x["ids_sha256"] for x in a["gpus"]]==[x["ids_sha256"] for x in b["gpus"]]
        assert max(g["max_weight"] for g in b["gpus"])*d["full"]["tokens"]<=4.00001
        for k in d:
            totals[k].append([d[k]["tokens"],d[k]["seconds"]])
    summary=paired(rows)
    for v in summary.values():
        assert v["position_counts"]==[16,16,16]
    indices=resamples([r["seed"] for r in rows])
    return dict(all=summary,direct=gains(totals["unit"],totals["l2"],indices))


def snapshot():
    if not (ROOT/"balance_checks.json").exists():
        return {}
    data=dict(cpu=read("next/balance_checks.json"),tasks={})
    for task in TASKS:
        if (ROOT/f"balance_{task}_environment.json").exists():
            data["tasks"][task]=branches(task)
    if (ROOT/"balance_speed_environment.json").exists():
        data["speed"]=speed()
    data["complete"]=set(data["tasks"])==set(TASKS) and "speed" in data
    return serialize_records(data)


def section(data,mdtable,ci,title):
    if not data:
        return []
    b=data["cpu"]
    a=read("next/balance_autograd.json")
    labels={"pairs_unit":"GSM8K 逐位置组","pairs_challenge":"GSM8K 六方法组",
            "pairs_live":"GSM8K 变长组","pairs_code":"MBPP+",
            "pairs_large_teacher":"14B 教师","pairs_large_student":"4B 学生"}
    rows=[]
    for key,x in b["replay"].items():
        rows.append([labels[key],x["n"],x["clipped"],f"{x['unit']['trace']:.4f}",
               f"{x['l2']['trace']:.4f}",f"{x['reduction']:.2f}",
               f"{x['unit']['largest']:.4f}",f"{x['l2']['largest']:.4f}"])
    lines=["## 终点完全相同时，怎样分配位置权重",
        "原来的四个终点让可见位置尽可能多。固定这些终点，还可以根据生成到第 192 轮时看到的长度重新分配权重。优化目标 D 是完整位置数乘以系数向量相对等权向量的期望平方距离。它也等于完整位置数乘以期望权重平方和再减 1。D 衡量平均方向的噪声，总体最坏方向由缩放后的协方差最大特征值控制。",
        "先把前两行设为前缀均值的随机差分。再选第三行，最后一行补足完整均值。由于每行权重和为 1，目标中依赖未知总长度的线性项在优化时成为常数。给定此前的权重，只用前缀计数就能同时最小化每种未来长度下的 D。四个终点只需两次分配超额质量。每种自然长度下的 D 都不高于原方案。若没有触及约束，还能达到所有同终点无偏估计的通用下界。详见 [定理七和约束证明](proof.md)。",
        f"独立双精度二分投影和显式实现对照共 {b['paths']:,} 种长度、{b['branches']:,} 个分支，其中 {b['clips']} 种长度需要触及约束。最大系数差 {b['errors']['bisection']:.2e}，最大条件均值相对误差 {b['errors']['mean']:.2e}。另用 {a['branches']} 个合成词表分支做 FP64 自动微分，KL、隐状态和输出头梯度的最大绝对误差分别为 "+'、'.join(f"{v:.2e}" for v in a["max_abs"])+"。",
        "以下使用之前测得的完整轨迹长度积分，逐批计算 D 和最大特征值。每行按批平均，行间可能复用问题或种子。D 降低不蕴含最大特征值降低。不同位置的梯度相关时，真实模型的方差也可能升高。",
        mdtable(["组","批","触限批","原 D","新 D","降幅 %","原最大特征值","新最大特征值"],rows),
        "[数值和长度回放](balance_checks.json) · [分支检验](balance_autograd.json) · [独立 GPU 对照方案](balance_protocol.json)"]
    if data["tasks"]:
        table=[]
        for task,r in data["tasks"].items():
            tag="GSM8K" if task=="gsm" else "MATH 整数"
            for k in ("l2","unit","unitmean","power","robust"):
                x=r["summary"][k]
                rel=r["contrasts"].get("l2-vs-"+k)
                table.append([tag,title[k],f"{x['mse']:.5f}",
                   f"{rel['reduction']:+.2f}" if rel else "—",ci(rel["ci95"]) if rel else "—",
                   f"{rel['wins']} / {rel['size']}" if rel else "—",
                   f"{100*x['mean_lora']['max_rel']:.3f}",f"{100*x['mean_hidden']['max_rel']:.3f}",
                   f"{x['kl_error']:.2e}",("通过" if r["checks"].get(k) else "未通过")
                             if k in r["checks"] else "有偏对照"])
        lines+=["### 同一停止分布下的独立 GPU 核验",
            "新方案在观察此前 18 个起点的试验后提出。以下每个任务使用八个新种子，每种子分别在完整训练 0、4、16 步后，计算五种方法所有分支并精确加权。主要比较是新分配相对原四终点分配的 LoRA 梯度相对 MSE 降幅。正数表示新分配较低。置信区间按种子和种子内起点两级配对重采样，比较相同完整批上的梯度。此实验只测估计误差，不推断最终答题质量。",
            mdtable(["数据","对照","MSE","新分配降幅 %","95%","较低批","最大 LoRA %","最大 dH %","最大 KL 差","均值检验"],table)]
    if "speed" in data:
        y=data["speed"]
        q=y["all"]["l2"]
        x=y["direct"]
        lines+=[f"同一个优化解码器上，八个新种子共 48 组端到端配对。新分配实测 {q['candidate_tps']:,.1f} token/s，相对完整生成 {q['gain_pct']:+.2f}%（95% 区间 {ci(q['ci95_pct'])}%）。"
           f"两个四终点规则实际生成的 {q['tokens']:,} 个位置逐批完全相同，新分配相对原权重速度 {x['gain_pct']:+.2f}%（{ci(x['ci95_pct'])}%）。"
           f"新分配单次抽样的 LoRA 梯度相对误差平均为 {100*q['gradient_rel_mean']:.1f}%。"
           "单步梯度仍有随机性。原四终点策略另有等时训练，不能把其准确率归给后提出的分配。见 [逐步计时](balance_speed.json)。"]
    return lines
