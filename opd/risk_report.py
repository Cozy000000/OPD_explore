"""Render finite-grid guarantees separately from empirical gradient errors."""
from .analysis import resamples,interval


def comparisons(data,ref=None):
    import numpy as np
    ref=ref or {
        "robust":("spectral","power","minimax","transport"),
        "unrestricted":("power","spectral","robust"),
        "penalty4":("power",),
        "minimax":("spectral",)
    }
    indices=resamples([r["seed"] for r in data])
    def values(k):
        return np.array([r["methods"][k]["relative_mse"] for r in data])
    out={}
    for k,bs in ref.items():
        a=values(k)
        for b in bs:
            c=values(b)
            key=k+"-vs-"+b
            out[key]=dict(reduction=100.*float(1-a.mean()/c.mean()),
                          ci95=interval(100.*(1.-a[indices].sum(1)/c[indices].sum(1))),
                          wins=int(sum(a<c)),size=len(c))
    return out


def section(d,mdtable,ci,titles):
    if "minimax" not in d:
        return []
    design=d["minimax"]
    a=design["plans"]["minimax"]
    g=design["plans"]["robust"]
    b=d["pilot"]["spectral"]["spectral"]
    t=d["pilot"]["transport"]["transport"]
    z=design["tests"]
    lines=["## 同时控制最坏方差和实际梯度误差",
        f"将 256 轮分成 8 个等宽块，期望预算 {g['rounds']:.3f} 轮，单个位置权重最多为完整批的 4 倍。"
        "对固定完整批，把估计误差的条件均方除以本批各位置梯度的总体方差，取所有合法长度和向量场的最坏比值，记为 η。η 越小，保证越强。"
        "下表另列先导批的相对 MSE，分母为完整平均梯度的范数平方。两列分母不同。",
        "在所有回答都生成到上限的情形，将停止块和该分支分配的块质量写成一个联合分布。最坏比值可以用最大相关系数的平方表示。对可变 EOS，把每个块替换为带权前缀之差。这个替换只用已见的 token 数，能保证任意长度下的风险都不更高。"
        "因此全长批给出的必要条件也是充分条件。允许自适应地利用 EOS，代价仍按所有长度模式中的最坏期望解码轮数计。见 [附录第 13、14 节](proof.md)。",
        mdtable(["无偏策略","网格块数","最坏 η","拟合 MSE","验证 MSE","优化数值间隙"],[
            [titles[m],n,f"{risk:.6f}",f"{p['fit']['mse']:.5f}",f"{p['validation']['mse']:.5f}",
             "解析式" if gap is None else f"{gap:.2e}"]
            for m,n,p,risk,gap in (("spectral",4,b,b["rho"],None),
                                  ("minimax",8,a,a["worst"],a["gap"]),
                                  ("robust",8,g,g["worst"],g["gap"]),
                                  ("transport",8,t,z["pilot_worst"],t["certificate"]["gap"]))]),
        f"在八块网格上，最小最坏比值的数值下界为 {a['lower']:.8f}，可行解为 {a['upper']:.8f}。"
        f"固定四块策略的最坏比值上限后，优化实际梯度使先导验证 MSE 降低 {100*(1-g['validation']['mse']/b['validation']['mse']):.2f}%。"
        "去除最坏约束可以继续降低经验误差。上表的数值间隙分别对应最坏比值或先导拟合 MSE。"
        f"另做 {len(design['checks'])} 组不同尺寸和预算的优化检查及 {z['lift_checks']:,} 次长度映射，最大风险超出量 {z['max_slack_error']:.2e}。"
        "有限精度结果可用 [最坏风险与分配证书](minimax.json) 复核。"]
    if "bias" in d:
        raw=d["bias"]
        test=raw["tests"]
        laws=raw["rules"]
        lines+=["### 放宽无偏要求，最多能节约多少",
            "用均方误差加 λ 倍偏差平方定义风险，λ 趋于无穷时单独要求无偏。四等块、四倍权重上限时，给定风险上限可以同时达到每个检查点的最大停止概率，因而最小化最坏预期深度。把公式反解，在相同的 178.205 轮预算下即可横向比较。一般证明见 [附录第 15 节](proof.md)，本表包含四块解析策略及其他对照。",
            mdtable(["方法","同分布最小 TV","实际最坏 TV","最坏 MSE 比","加惩罚风险比","验证 MSE"],
             [[titles[name],f"{r['minimum_tv']:.4f}",f"{r['bounds']['worst_tv']:.4f}",
               f"{r['bounds']['mse']:.4f}",f"{r['bounds']['joint']:.4f}" if "gamma" in r else "—",
               f"{r['validation']['mse']:.5f}"] for name,r in laws.items()]),
            "TV 是平均位置权重与完整批均匀权重之间的总变差。同分布最小值允许重新选择权重。共享幂律的四块预算即便重新选择权重也有正的缺口。同分布直接平均则可以重新加权至无偏，但直接平均本身存在偏差，且它的最坏 MSE 比可能更低。不同 λ 下加惩罚目标不同。",
            f"另对 {test['policies']:,} 条停止律、{test['variable_checks']:,} 种变长映射和 {test['infeasible_tests']:,} 个超出上界的构造做了独立检查。等式最大误差 {test['max_equality']:.2e}，风险超出量最大 {test['max_excess']:.2e}。这些偏差惩罚策略只参加单步估计实验，未用于挑选训练模型。"]
    if "guard_audit" in d:
        audit=d["guard_audit"]
        lines+=["### 另取 18 个批次作逐分支 GPU 检验",
            "每个新种子在完整更新 0、1、4 次后，分别验证所有停止位置。六种子共 18 个起点，使用变长注意力解码，相同前缀上比较每个分支的实际 LoRA 梯度与完整自动微分梯度。与先前 6 批的测试分开统计。",
            mdtable(["方法","相对 MSE","最大条件均值误差 %","最小余弦","最大 KL 误差","最大单 token 倍数"],
               [[titles[k],f"{v['mse']:.5f}",f"{100*v['mean_lora']['max_rel']:.3f}",
                 f"{v['mean_lora']['min_cos']:.6f}",f"{v['kl_error']:.2e}",f"{v['max_leverage']:.3f}"]
                for k,v in audit.items()]),
            mdtable(["候选相对对照","相对 MSE 降幅 %","配对 95%","较优批次"],
                [[titles[k]+" − "+titles[v],f"{r['reduction']:+.2f}",ci(r["ci95"]),f"{r['wins']} / {r['size']}"]
                 for name,r in d["guard_comparisons"].items() for k,v in [name.split("-vs-")]]),
            "相对 MSE 降幅取各起点平均误差之比。正数表示候选更低。区间按种子与批次两级配对重采样。统计保证只覆盖一次条件梯度，最终训练质量另行衡量。"]
    if d.get("risk_transfer") and "guard_audit" in d:
        labels={"gsm":"GSM8K","math":"MATH 整数子集","code":"MBPP+",
                "large_teacher":"14B 教师","large_student":"4B 学生"}
        all_tasks={"gsm":dict(methods=d["guard_audit"],comparisons=d["guard_comparisons"]),
                   **d["risk_transfer"]}
        rows=[]
        errors=[]
        for task,rec in all_tasks.items():
            methods=rec["methods"]
            risk=methods["robust"]
            pair=rec["comparisons"]["robust-vs-spectral"]
            alt=rec["comparisons"]["robust-vs-transport"]
            rows.append([labels[task],*[f"{methods[k]['mse']:.5f}" for k in
                         ("spectral","minimax","robust","transport","power")],
                         f"{pair['reduction']:+.2f}",ci(pair["ci95"]),f"{alt['reduction']:+.2f}"])
            checks=[]
            for k in ("robust","minimax","spectral","transport"):
                y=methods[k]
                passed=y["kl_error"]<1.e-4 and all(y[z]["max_rel"]<.01 and
                     y[z]["min_cos"]>.9999 for z in ("mean_lora","mean_hidden"))
                if "checks" in rec:
                    assert rec["checks"][k]==passed
                if not passed:
                    checks.append(titles[k])
            errors.append([labels[task],risk["batches"],f"{100*risk['mean_lora']['max_rel']:.3f}",
                           f"{100*risk['mean_hidden']['max_rel']:.3f}",
                           f"{min(risk[k]['min_cos'] for k in ('mean_lora','mean_hidden')):.6f}",
                           f"{risk['kl_error']:.2e}",f"{risk['max_leverage']:.3f}",
                           "、".join(checks) or "全部通过"])
        lines+=["### 固定同一策略，换数据和模型",
            "八块方差受限分配和四块无偏策略使用相同的最坏风险上限与解码预算。另列八块最小最坏策略、只拟合梯度的八块分配，以及共享幂律。五列均为相对完整 LoRA 梯度的条件 MSE。末三列均以受限分配为候选，降幅为正表示它的 MSE 更低。",
            mdtable(["场景","四块无偏","最小最坏","受限分配","只拟合梯度","共享幂律","对四块降幅 %","95%","对只拟合降幅 %"],rows),
            "下表的误差和权重对应受限分配。末列检查四种理论无偏方法的条件均值，要求 LoRA 与隐藏梯度相对误差均小于 1%、余弦均大于 0.9999、KL 绝对误差小于 0.0001。每个场景用同一组六个种子，各取三个模型状态。GSM8K 行复用上一表，不能把这些场景当作独立样本池。",
            mdtable(["场景","批","最大 LoRA %","最大 dH %","最小余弦","最大 KL 差","最大倍数","未过门槛的方法"],errors),
            "所有分配都沿用原先导批拟合结果。MBPP+ 和较大模型只验证梯度与运行时间。另见 [迁移统计与逐项门槛](risk_transfer.json) 和各场景的 conditional_guard_*.json。"]
    return lines
