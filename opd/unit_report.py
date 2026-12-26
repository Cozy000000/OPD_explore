"""Separate a guarantee on expected observed rows from time, bias and estimator variance."""

from statistics import mean
from . import runtime
from .analysis import read
from .online_stats import all_endpoints
from .risk_report import comparisons
from .coverage import compressed_metrics

ROOT=runtime.ROOT/"next"


def passed(r):
    return (r["kl_error"]<1.e-4 and r["max_leverage"]<=4.00001 and all(
        r[k]["max_rel"]<.01 and r[k]["min_cos"]>.9999 for k in ("mean_lora","mean_hidden")))


def snapshot():
    if not (ROOT/"unit_results.json").is_file():
        return {}
    rec=dict(checks=read("next/coverage_checks.json"),evidence=read("next/coverage_summary.json"),
             plans=read("next/token_plans.json"),tokens=read("next/unit_results.json"),integrals={})
    if (ROOT/"coverage_reference.json").is_file():
        rec["reference"]=read("next/coverage_reference.json")
    for name in ("gsm","math"):
        if not (ROOT/f"unit_integral_{name}_environment.json").exists():
            continue
        rows=read(f"next/unit_integral_{name}.json")
        assert len(rows)==18 and len({(r["seed"],r["step"]) for r in rows})==18
        methods=all_endpoints(rows)
        checks={k:passed(methods[k]) for k in ("unit","cover32","robust","transport")}
        v=comparisons(rows,{"unit":("power","robust","transport","cover32","unitmean","adjacent")})
        rec["integrals"][name]=dict(methods=methods,checks=checks,comparisons=v)
    if (ROOT/"pairs_unit_environment.json").exists():
        rows=read("next/pairs_unit.json")
        assert len(rows)==64
        groups=[{s["variant"]:s for s in r["steps"]} for r in rows]
        lengths=[sum((g["sequence_lengths"] for g in r["full"]["gpus"]),[]) for r in groups]
        out={}
        for m,plan in rec["plans"].items():
            data=[v[m] for v in groups]
            for i,x in enumerate(data):
                total=0.
                for branch in plan:
                    total+=branch["p"]
                    if x["u"]<total:
                        break
                h=branch["cut"]
                assert h==x["scheduled_cut"]
                assert [min(h,ell) for ell in lengths[i]]==sum([g["sequence_lengths"] for g in x["gpus"]],[])
                assert max(g["max_weight"] for g in x["gpus"])*sum(lengths[i])<4.00001
            z=compressed_metrics(lengths,plan)
            tt=sum(r["tokens"] for r in data)
            s=sum(r["seconds"] for r in data)
            nt=sum(g["positive_positions"] for r in data for g in r["gpus"])
            assert nt<=tt
            out[m]=dict(expected=z,tokens=tt,positive=nt,nonzero_tps=nt/s,
                   mean_ess=mean(1/sum(g["weight_squared_sum"] for g in r["gpus"]) for r in data),
                   planned_mean=mean(r["scheduled_cut"] for r in data),
                   cuts={str(b["cut"]):sum(x["scheduled_cut"]==b["cut"] for x in data) for b in plan})
        rec["measured"]=out
    return rec


def section(d,mdtable,ci,title):
    rec=d["unit"]
    if not rec:
        return []
    e=rec["evidence"]
    checks=rec["checks"]
    z=rec["tokens"]
    L=["## 同样的计划轮数，最多能看到多少位置",
       "同步生成时，预算 H 轮、潜在回答长度 ℓ，能看见 min(H, ℓ) 个位置。这个数对 H 是凹函数。相同均值下，减少预算的离散程度可能增加可见数。若还要求固定完整批上的条件无偏和四倍单位置上限，直接把所有预算挤到均值附近就不可行了。",
       "**定理六**给出一个反向递推，它同时最大化每一种回答长度下的期望可见数。终点要在生成前抽好，计划轮数的期望固定，权重允许使用观察到的 EOS。推导还允许指定总变差上限。对 256 个整数位置和四倍上限，无偏解只需四个终点，无需拟合。见 [证明第 16 节](proof.md)。",
       "把平均轮数设为四块幂律对应的 178.205。令 P(t) 表示前 t 轮所有实际位置的平均损失或梯度。实现只计算一次带权反传，前缀组合展开到每个 token 上都是非负系数，四行按概率求和得到完整的 P(256)。",
       mdtable(["截止轮次","概率","分支统计量"],[
          [b["cut"],f"{b['p']:.6f}"," ".join(f"{a:+.6f} P({n})" for n,a in b["terms"])]
          for b in rec["plans"]["unit"]]),
       f"独立线性规划直接优化下三角分配，不使用后缀公式。{checks['settings']} 种约束共 {checks['lps']:,} 次求解，最大误差 {checks['max_lp_error']:.2e}。另测 {checks['laws']} 个整数上限构造和 {checks['patterns']:,} 种长度映射。逐位置实现的 {z['tests']:,} 个分支检验中，无偏规则的最大相对权重均值误差为 {z['max_mean']:.2e}。"]
    if "reference" in rec:
        t=rec["reference"]
        u=t["errors"]
        L+=[f"独立的 PyTorch 参考实现在 {runtime.PROJECT}/opd/coverage_reference.py。"
            f"用 19 类合成小词表，24 个长度组合逐分支计算 FP64 自动微分，共 {t['checks']} 次。"
            f"合并分支后的 KL、隐状态梯度、输出头梯度最大绝对误差分别为 {u['kl_error']:.2e}、{u['hidden_error']:.2e}、{u['head_error']:.2e}。"
            "这项小规模检查允许输出头求导，实际 Qwen3 实验的输出头冻结。见 [梯度检查原始记录](coverage_reference.json)。"]
    observed=[]
    for group,label in (("paired_fast","GSM8K 静态"),("pairs_live","GSM8K 变长"),
                        ("pairs_code","MBPP+"),("pairs_large_teacher","14B 教师"),
                        ("pairs_large_student","4B 学生")):
        a=e["groups"][group]
        base=a["stats"]
        cand=z["groups"][group]
        rate=[b["seen_fraction"] for b in
              (base["power"],base["spectral"],base["robust"],base["transport"],cand["cover32"],
               cand["unit"],cand["adjacent"])]
        observed.append([label,a["batches"],*[f"{100*v:.2f}" for v in rate]])
    L+=["### 固定已有轨迹，只积分停止随机性",
        "按每个真实完整批次的回答长度，精确计算可见位置期望值之和占完整位置数的百分比。最后一列仅在 178 和 179 轮之间插值，允许偏差。它在没有无偏约束时达到覆盖上界。共享幂律也允许偏差。",
        mdtable(["场景","批","幂律","四块无偏","受限分配","只拟合梯度","32 分块","逐位置","178 / 179"],observed),
        "覆盖最优性有代价。在全长批上，将最后 64 轮的指示函数作为信号，只有 25% 的长分支能看到它。无偏要求长分支在这段位置上用掉全部权重，最坏方差比因此恰为 1。受限分配则把最坏比值压至约 0.632。可见位置最多不保证有效样本量、速度或最终质量最高。",
        "按位置选终点的原始分配见 [token_plans.json](token_plans.json)，长度积分见 [unit_results.json](unit_results.json)，对照协议见 [unit_protocol.json](unit_protocol.json)。"]
    for task,data in rec["integrals"].items():
        label={"gsm":"GSM8K","math":"MATH 整数子集"}[task]
        ref=data["methods"]
        contrasts=data["comparisons"]
        table=[]
        for m in ("unit","cover32","unitmean","adjacent","power","robust","transport"):
            r=ref[m]
            q=contrasts.get("unit-vs-"+m)
            note="有偏对照" if m not in data["checks"] else ("通过" if data["checks"][m] else "未通过")
            table.append([title[m],f"{r['mse']:.5f}",f"{100*r['mean_lora']['max_rel']:.3f}",
                f"{100*r['mean_hidden']['max_rel']:.3f}",f"{r['kl_error']:.2e}",note,
                f"{q['reduction']:+.2f}" if q else "—",ci(q["ci95"]) if q else "—"])
        L+=["### "+label+" 的 18 个新起点",
            "按同一完整批和实际 EOS 逐分支反传。条件均值误差采用独立自动微分基线，门槛与上一节相同。最后两列是逐位置方案相对本行方法的相对 MSE 降幅与 95% 配对区间。正数表示逐位置方案噪声与偏差合计更小。两组使用相同六个种子，各取三个模型状态。",
            mdtable(["对照","相对 MSE","最大 LoRA %","最大 dH %","最大 KL 差","均值检验","MSE 降幅 %","95%"],table)]
    if "measured" in rec:
        s=rec["measured"]
        q=d["paired"]["pairs_unit"]
        tab=[]
        for k,r in s.items():
            t=q[k]
            tab.append([title[k],f"{r['planned_mean']:.2f}",r["tokens"],r["tokens"]-r["positive"],
                    f"{r['mean_ess']:.0f}",f"{r['nonzero_tps']:.1f}",f"{t['gain_pct']:+.2f}",ci(t["ci95_pct"])])
        L+=["### 64 个配对起点的实际抽样",
          "八个新种子，每个种子八个模型状态，每种方法在八个执行顺序位置各出现八次。表中给出实际抽到的计划深度均值、生成的监督位置总数、零权重位置数、每步权重平方和倒数的均值和正权重位置吞吐。最后两列采用与全报告统一的实际生成位置口径。权重平方和的倒数用于描述集中程度，位置梯度相关时不能用它反推误差。",
          mdtable(["策略","计划轮次","位置","零权重","平均 1/Σw²","正权重/s","增幅 %","区间"],tab),
          "同终点直接平均与逐位置校正的共同前缀及位置数已经逐批核验。两者的时间差反映重新加权的额外工作与测量噪声。相邻终点始终截掉最后一段，不能恢复一般信号的完整均值。"]
    return L
