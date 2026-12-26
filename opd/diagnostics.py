"""Summaries for the transfer integrals and the format-sensitivity control."""
from statistics import mean
from . import runtime
from .hardware_report import exists,load
from .integrated import SCENARIOS,summary


def integrate_checks():
    out={}
    for k in SCENARIOS:
        if exists("integral/"+k+"_environment"):
            out[k]=summary(load("integral/"+k))
    return out


def references(panels):
    out={}
    if exists("test/teacher-256"):
        t=load("test/teacher-256")
        if exists("test/initial-256"):
            assert t["source"]==load("test/initial-256")["source"]
        out["test"]={k:t[k] for k in ("n","accuracy","strict_eos","truncated","correct")}
    if exists("teacher_nll"):
        out["teacher"]=load("teacher_nll")
    if not exists("reference_diagnostics"):
        return out
    d=load("reference_diagnostics")
    out["initial"]=d["initial"]
    out["panels"]={}
    for panel,(prefix,methods,seeds) in panels.items():
        if not all(f"{prefix}{m}-{s}" in d for m in methods for s in seeds):
            continue
        out["panels"][panel]={}
        for m in methods:
            group=[d[f"{prefix}{m}-{s}"] for s in seeds]
            for seed,r in zip(seeds,group):
                original=load(f"train/{prefix}{m}-{seed}")
                assert original["adapter"]==r["adapter"]
                assert abs(original["evals"][-1]["answer_nll"]-r["raw"]["nll"])<1.e-4
            out["panels"][panel][m]={k:mean(r[k]["nll"] for r in group) for k in d["initial"]}
    return out


def extra_text(d,mdtable,ci,title):
    items=[]
    integral=d["integrated"]
    labels={"live":"变长注意力，256","longer":"上限 512","code":"MBPP+ 提示",
            "large_teacher":"14B 教师","large_student":"4B 学生"}
    if integral:
        rows=[]
        for k,x in integral.items():
            rows.append([labels[k],f"{x['mean_stop']:.3f}",f"{x['base_tps']:.0f}",f"{x['candidate_tps']:.0f}",
                         f"{x['gain_pct']:+.2f}",ci(x["ci95_pct"]),f"{100*x['max_rel']:.3f}",
                         f"{x['min_cos']:.6f}",f"{x['mse']:.5f}"])
        items+=["## 工作负载迁移，逐分支计时",
          "另取 6 个独立种子，每种子 6 个起点，每个起点均实际运行完整生成和校正 160 的早停、继续分支。三种执行顺序使用全部 6 种排列。每个工作负载共 108 次更新，都用相同起始状态与生成随机流。以当前批的停止概率加权两个分支的有效位置和实测墙钟，再以两者之比估计长期监督吞吐。这里没有给未生成的尾部记账。该条件期望对照与只抽取单个分支的实测分开报告。",
          mdtable(["工作负载","早停概率","完整 token/s","分支加权 token/s","增幅 %","95%","最大 LoRA 误差 %","最小余弦","相对 MSE"],rows),
          "误差以同一次完整生成的分块梯度为参考，比较逐分支加权后的条件均值。每个起点只提交完整基线更新。区间按种子和起点分层配对重采样。与独立自动微分审计的分母不同。"]
    r=d["reference"]
    if not r:
        return items
    items.append("## 参考答案的格式敏感性")
    if "test" in r:
        t=r["test"]
        items.append(f"Qwen3-8B 教师单独运行 1,319 道测试题，答对 {t['correct']} 道（{100*t['accuracy']:.2f}%），有 {t['truncated']} 道到达长度上限且尚未生成 EOS。采用同一问题模板、贪心、256 上限和答案提取规则，使用原始解码器。")
    if "initial" in r:
        keys=("raw","markup","unmarked","clean")
        def row(label,q):
            return [label,*[f"{q[k]:.4f}" for k in keys]]
        rows=[row("初始学生",{k:x["nll"] for k,x in r["initial"].items()})]
        if "teacher" in r:
            rows.append(row("教师",{k:x["nll"] for k,x in r["teacher"].items()}))
        for name,label in (("controlled","100 步"),("budget","150 秒"),("guard","变长 150 秒"),
                           ("unit","覆盖 300 秒"),("exploratory","敏感性")):
            for k,q in r["panels"].get(name,{}).items():
                if k in ("full","exact_160","power","transport","adaptive","adam_160","cone_160",
                         "robust","unit","unitmean","adjacent"):
                    rows.append(row(label+" / "+title[k],q))
        items+=["128 道留出题的原始标签都包含计算器标注和四个井号。分开记录与标注或井号重叠的 token、其余原文 token，并另做一次清理标签后的完整前向。清理版删除双尖括号内的计算记录，将末行标记改成英文完整句。它也改变了后续条件前缀。所有量按有效 token 平均，仅用于诊断，不参与训练。",
                mdtable(["模型","原始 NLL","标记位置","其余位置","清理版 NLL"],rows),
                "加载每个保存的 LoRA 后重新计算原始 NLL，并核实与训练末次报告的绝对差小于 0.0001。全部分解数据保存在 [reference_diagnostics.json](reference_diagnostics.json)。"]
    return items
