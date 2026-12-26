"""Paired fixed-prefix comparisons with multiway resampling."""
import csv
from io import StringIO
import numpy as np
from threadpoolctl import threadpool_limits

from . import runtime
from . import extrapolation as e
from .analysis import read
from .tail_effect import signs,holm


SEGMENTS={"early":(0,2),"tail":(2,4),"beyond":(4,6),"up_to_256":(0,4),
          "up_to_512":(0,6),**{f"{a+1}-{b}":(j,j+1)
             for j,(a,b) in enumerate(zip((0,*e.ENDS),e.ENDS))}}


def resample(counts,diff,random_state=2026122508,draws=10000):
    """Question and seed draws are independent. Ratios retain token weighting."""
    rng=np.random.default_rng(random_state)
    n,K=diff.shape[:2]
    total=counts.reshape(n,3,2).sum(-1)
    z=diff.reshape(n,K,3,2,-1).sum(3)
    values=[]
    for lo in range(0,draws,256):
        b=min(draws-lo,256)
        q=rng.multinomial(n,np.full(n,1/n),size=b)
        u=rng.multinomial(K,np.full(K,1/K),size=b)/K
        denom=q@total
        assert np.all(denom>0)
        delta=(q@z.reshape(n,-1)).reshape(b,K,3,-1)
        values.append((u[:,:,None,None]*delta).sum(1)/denom[:,:,None])
    return np.percentile(np.concatenate(values,axis=0),[2.5,97.5],axis=0).transpose(1,2,0)


def group(task,source):
    data,c,x=e.validate(task,source)
    y=x[:,1:].reshape(len(x),len(e.SEEDS[task]),len(e.METHODS),6,3)
    z=y[:,:,e.METHODS.index("l2")]-y[:,:,e.METHODS.index("unitmean")]
    ci=resample(c,z)
    extra={}
    for key,(lo,hi) in SEGMENTS.items():
        count=c[:,lo:hi].sum(1)
        n=int(count.sum())
        if not n:
            continue
        initial=x[:,0,lo:hi].sum((0,1))/n
        v=y[:,:,:,lo:hi].sum((0,3))/n
        gap=z[:,:,lo:hi].sum((0,2))/n
        assert np.max(abs(gap-v[:,e.METHODS.index("l2")]+v[:,e.METHODS.index("unitmean")]))<1.e-9
        by_arm={k:dict(zip(e.FIELDS,u.tolist())) for k,u in zip(e.METHODS,v.mean(axis=0))}
        ans=dict(tokens=n,questions=int(np.count_nonzero(count)),initial=dict(zip(e.FIELDS,initial.tolist())),
                 means=by_arm,delta=dict(zip(e.FIELDS,gap.mean(0).tolist())),
                 per_seed=gap[:,0].tolist())
        if key in ("early","tail","beyond"):
            ans["ci95"]=dict(zip(e.FIELDS,ci[lo//2].tolist()))
        extra[key]=ans
    check=signs(extra["beyond"]["per_seed"])
    return dict(task=task,source=source,questions=len(x),methods=list(e.METHODS),seeds=list(e.SEEDS[task]),
        peak_difference=max(data["kl_differences"]),segments=extra,sign=check,
        raw_sha256=runtime.digest(runtime.ROOT/e.filename(task,source)))


@threadpool_limits.wrap(limits=1)
def compute():
    assert e.protocol()==read("next/extension_protocol.json")
    groups={f"{task}_{source}":group(task,source) for task in e.TASKS for source in e.SOURCES}
    p=holm({k:g["sign"]["p"] for k,g in groups.items()})
    for k,g in groups.items():
        g["sign"]["holm"]=p[k]
    return dict(groups=groups,passing=sum(v<.05 for v in p.values()),
                tokens=sum(g["segments"]["up_to_512"]["tokens"] for g in groups.values()),
                questions=sum(g["questions"] for g in groups.values()),
                max_abs=max(g["peak_difference"] for g in groups.values()))


def write():
    data=compute()
    buf=StringIO()
    wr=csv.writer(buf,lineterminator="\n")
    wr.writerow(["task","source","positions","questions","tokens","model","reverse_kl","source_nll",
                 "top1_agreement"])
    for g in data["groups"].values():
        for segment,d in g["segments"].items():
            for key,row in {"untuned":d["initial"],**d["means"]}.items():
                wr.writerow([g["task"],g["source"],segment,d["questions"],d["tokens"],key,
                             *[row[z] for z in e.FIELDS]])
    runtime.save_text("next/extension.csv",buf.getvalue())
    runtime.save("next/extension_checks.json",data)
    return data


def snapshot():
    if not (e.ROOT/"extension_checks.json").is_file():
        return {}
    data=read("next/extension_checks.json")
    for g in data["groups"].values():
        assert runtime.digest(runtime.ROOT/e.filename(g["task"],g["source"]))==g["raw_sha256"]
    return data


def section(d,table,ci):
    if not d:
        return []
    rows=[]
    extended=[]
    for g in d["groups"].values():
        lab="GSM8K" if g["task"]=="gsm" else "MATH 整数"
        origin="初始学生" if g["source"]=="initial" else "教师"
        s=g["segments"]
        z=s["beyond"]
        vals=[f"{s[t]['delta']['reverse_kl']:+.5f}" for t in ("early","tail","beyond")]
        rows.append([lab,origin,z["questions"],f"{z['tokens']:,}",*vals,ci(z["ci95"]["reverse_kl"],1,5),
            f"{g['sign']['lower']} / 12",f"{g['sign']['holm']:.5f}"])
        extended.append([lab,origin,*[f"{z['means'][arm]['reverse_kl']:.5f}" for arm in
               ("full","unitmean","unit","l2")],f"{z['delta']['source_nll']:+.5f}",
               f"{100*z['delta']['top1_agreement']:+.3f}"])
    return ["## 训练上限之外的固定前缀",
        "训练时所有方法最多观察 256 个生成位置。额外检验使用前述 96 次复验的全部最终学生，在两个任务上分别固定初始学生和教师的贪心回答。每题最多 512 个位置，包含 EOS，排除填充。复用了已有的测试题和贪心解码设置。逐题核对来源模型的解析答案、长度和是否结束，记录输入摘要。没有依据答案正确性筛选前缀。",
        f"这里用来自其他模型的固定前缀计算每个学生对教师的全词表反向 KL。四组共 {d['questions']:,} 条来源轨迹，{d['tokens']:,} 个位置。为减少重复投影，按小批复用教师的 FP32 logits。抽查与训练损失实现的最大逐位置绝对差为 {d['max_abs']:.2e}。本段不计入训练时间。",
        "在复验开始前另记[延长前缀的分析方案](extension_protocol.json)。主要比较是投影权重减同终点直接平均，在 257 至 512 位置按有效 token 加权的 KL 差。只在这个区间做四项双侧种子符号检验，按任务与来源共四项做 Holm 校正。描述性区间按训练种子和问题交叉配对重采样。前两段用于诊断。题数和位置数只统计进入第三段的部分。",
        table(["任务","前缀来源","题数","位置数","Δ 1–160","Δ 161–256","Δ 257–512","末段 95%","末段更低","校正 p"],rows),
        f"四项检验中有 {d['passing']} 项在校正后低于 0.05。下表只看 257 至 512。最后两列分别是投影权重相对直接平均的来源 token 负对数似然差和师生首选词一致率差。来源 token 是生成前缀时选中的 token。其他分段结果见 [CSV](extension.csv)。",
        table(["任务","前缀来源","完整 KL","直接平均 KL","原校正 KL","投影 KL","Δ 来源 NLL","Δ 首选一致 pp"],extended),
        "即使末段 KL 有所改善，也只能说明对这些固定历史的条件预测更接近教师。它不能证明学生在自行生成时会到达这些位置，或最终答案更准确。两个来源复用同一批题，检验以种子为单位。"]
