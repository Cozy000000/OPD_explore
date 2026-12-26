"""Summarize exact expectations conditional on the four members of each group."""
import csv
import io
from math import isclose,fsum
import numpy as np

from . import runtime,strata,strata_trial as a
from .analysis import read,interval


def analyze(task):
    env=read(a.FILE+task+"_environment.json")
    assert env["spec"]==a.protocol() and env["task"]==task
    ref=read("next/train/"+a.anchor(task)+".json")
    assert env["trained"]==ref["adapter"]
    assert runtime.digest(runtime.ROOT/ref["adapter"]["path"])==ref["adapter"]["sha256"]
    raw=read(a.FILE+task+".json")
    assert [(r["stage"],r["group"]) for r in raw]==[(v,i) for v in a.STATES for i in range(a.GROUPS)]
    assert len(set(r["model"] for r in raw))==2
    def check(mat,n):
        x=np.asarray(mat)
        assert x.shape==(n,n) and np.isfinite(x).all()
        assert np.max(np.abs(x.T-x))<1.e-10 and np.linalg.eigvalsh(x)[0]>-1.e-9
        return x
    rows=[]
    for r in raw:
        assert r["seeds"]==a.seeds(task,r["group"])==[x["seed"] for x in r["micro"]]
        assert set(r["grams"])==set(r["risks"])==set(a.NAMES)
        base=check(r["full_gram"],4)
        g2=float(base.sum()/16)
        assert g2>0.
        for x in r["micro"]:
            assert x["draw"]==100000*x["seed"] and len(x["rank_ids"])==2
            assert x["full"]==sum(x["lengths"]) and len(x["lengths"])==32
            assert [u["end"] for u in x["outcomes"]]==list(strata.ENDS)
            assert all(u["n"]==sum(min(b,u["end"]) for b in x["lengths"]) for u in x["outcomes"])
        for method in a.NAMES:
            mat=r["grams"][method]
            g=check(mat,16)
            expected=strata.risks(mat)
            assert expected==r["risks"][method]
            for i,x in enumerate(r["micro"]):
                for j,y in enumerate(x["outcomes"]):
                    v=y[method]["relative"]**2
                    assert isclose(v,g[4*i+j,4*i+j]/base[i,i],rel_tol=1.e-9,abs_tol=1.e-12)
            rows.append(dict(task=task,stage=r["stage"],group=r["group"],arm=method,full_norm2=g2,
                         tokens=sum(x["full"] for x in r["micro"]),**expected))
    draws=np.random.default_rng(260425).integers(0,a.GROUPS,size=(20000,a.GROUPS))
    result={}
    for stage in a.STATES:
        assert len(set(r["model"] for r in raw if r["stage"]==stage))==1
        result[stage]={}
        for arm in a.NAMES:
            sel=[x for x in rows if x["stage"]==stage and x["arm"]==arm]
            def col(k):
                return np.array([x[k] for x in sel])
            y,z=col("iid"),col("stratified")
            den=col("full_norm2").sum()
            assert y.min()>0.
            result[stage][arm]=dict(iid=float(y.sum()/den),stratified=float(z.sum()/den),
                common_bias=float(col("bias_squared").sum()/den),
                reduction=float(100.*(1.-z.sum()/y.sum())),
                ci95=interval(100.*(1.-z[draws].sum(1)/y[draws].sum(1))),
                lower=int((z<y).sum()),max_ratio=float((z/y).max()))
    return dict(rows=rows,stages=result,groups=len(raw),micro=len(raw)*4,
                tokens=sum(x["full"] for r in raw for x in r["micro"]))


def snapshot():
    if not (a.BASE/"accumulation_protocol.json").is_file():
        return {}
    assert read(a.FILE+"protocol.json")==a.protocol()
    data={k:analyze(k) for k in a.TASKS if (a.BASE/f"accumulation_{k}_environment.json").exists()}
    return dict(tasks=data,cost=strata.cost(),complete=len(data)==2)


def export(d):
    arr=[r for k in a.TASKS for r in d["tasks"][k]["rows"]]
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(arr[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(arr)
    runtime.save_text("next/accumulation.csv",out.getvalue())


def section(d,table,ci):
    if not d.get("complete"):
        return []
    c=d["cost"]
    rows=[]
    for task,u in d["tasks"].items():
        for stage,v in u["stages"].items():
            for arm,q in v.items():
                rows.append(["GSM8K" if task=="gsm" else "MATH 整数",
                    "初始" if stage=="initial" else "100 步",
                    "投影" if arm=="l2" else "直接平均",
                    f"{q['iid']:.5f}",f"{q['stratified']:.5f}",f"{q['common_bias']:.6f}",
                    f"{q['reduction']:+.2f}",ci(q["ci95"]),f"{q['lower']}/12",f"{q['max_ratio']:.3f}"])
    tokens=sum(x["tokens"] for x in d["tasks"].values())
    return ["## 四个微批只更新一次时，能否降低梯度噪声",
        f"一次抽四个终点，分别在四个等宽概率区间中独立抽样，随机打乱再分给四个微批。每个微批仍服从原四终点分布。计划轮数之和的均值仍是 {c['total']:.3f}，分层后只取 712 或 713，标准差从 {c['iid_sd']:.3f} 降到 {c['stratified_sd']:.3f}。自然 EOS 和实际耗时会变，不将轮数方差的降低换算为加速。",
        f"每个任务固定两个状态，分别是复验第一个种子的初始学生和同种子完整生成训练 100 步后的学生。每个状态取 12 组，每组四个从题库独立洗牌并抽取的微批，每微批 32 条回答。两个状态配对使用同一批抽样种子。共 192 个微批，完整轨迹 {tokens:,} 个位置。实际生成并验证每个微批的四种截止结果。以独立自动微分求完整 LoRA 梯度，保存误差向量之间的内积，精确积分独立和分层抽样下的梯度平方误差。",
        "目标是四个完整微批各自按真实位置数平均后的梯度再等权平均。把每组的条件 MSE 求和，除以完整目标平方范数之和。两种抽样的条件偏差相同。降幅为分层相对独立的比例，按组配对重采样 20,000 次给出描述性区间。末列为单组分层 MSE 除以独立 MSE 的最大值。",
        table(["任务","学生","权重","独立","分层","共同偏差²","降幅 %","95%","更低","最高比"],rows),
        "固定的四个微批上分层可能适得其反，最高可达独立 MSE 的 4/3。若微批独立同分布，则在微批随机性上再求均值后，分层 MSE 不会上升。此表用固定模型测量梯度噪声。另用新种子执行四微批累积训练，单独测量真实步时。[分析方案](accumulation_protocol.json) · [逐组记录](accumulation.csv) · [证明第 20 节](proof.md)"]
