"""Conditioning on the same initial trajectories makes early/late means comparable.

The position-161 split is the original validation split. This analysis was
specified after the first two GSM8K panels and before the two analytic panels.
"""
import math
from statistics import mean
import csv
import io

from . import runtime
from .analysis import read
from .online_stats import exact_draws,scalar_panel,serialize_records

TAGS={"controlled":"controlled-","budget":"budget-","unit":"unit-","math_unit":"unitmath-"}
PAIRS=(("exact_160","selfnorm_160"),("transport","matched"),("exact_160","fixed_160"))


def protocol():
    return dict(generated_after=["controlled","budget"],held_out_panels=["unit","math_unit"],
        methods=["unit","unitmean"],target="token-weighted reverse KL on fixed positions 161 onward",
        early="positions 1..160 on the same fixed trajectories",
        hypothesis="The corrected rule may reduce tail KL relative to direct averaging with the same stopping law.",
        units="matched training seed within task, six per task, not individual tokens",
        test="two-sided exact sign test, omit ties, Holm across two tasks",
        interpretation="No new test splits. Reuses prior benchmark items. Other contrasts descriptive only.",
        limits="The comparison also includes independent student evolution and elapsed-time step counts.",
        plan=runtime.digest(runtime.ROOT/"next/unit_protocol.json"))


def headtail(d):
    n=d["fixed_tokens"]
    k=d["tail_tokens"]
    if not 0<k<n:
        raise ValueError("Both parts of the fixed comparison are required")
    h=(n*d["fixed_kl"]-k*d["tail_kl"])/(n-k)
    return dict(early=h,tail=d["tail_kl"],fixed=d["fixed_kl"],fresh=d["kl"],
                nll=d["answer_nll"],share=k/n)


def signs(delta):
    m=sum(x<0 for x in delta)
    z=sum(x==0 for x in delta)
    n=len(delta)-z
    p=min(1.,(2./2**n)*sum(math.comb(n,j) for j in range(min(m,n-m)+1)))
    return dict(lower=m,higher=n-m,ties=z,p=p)


def holm(values):
    v=dict(values)
    out={}
    old=0.
    for j,k in enumerate(sorted(v,key=v.get)):
        old=max(old,min(1.,(len(v)-j)*v[k]))
        out[k]=old
    return out


def compare(name,seeds,m,b):
    rows=[]
    for s in seeds:
        base=f"next/train/{TAGS[name]}"
        r,q=[read(f"{base}{k}-{s}.json") for k in (m,b)]
        x,y=r["evals"][-1],q["evals"][-1]
        assert r["complete"] and q["complete"]
        assert x["fixed_tokens"]==y["fixed_tokens"] and x["tail_tokens"]==y["tail_tokens"]
        assert (r["engine"],r["packing"],r.get("budget"))==(q["engine"],q["packing"],q.get("budget"))
        assert [v["state_sha256"] for v in r["updates"][:10]]==[v["state_sha256"] for v in q["updates"][:10]]
        if m=="unit" or (m=="transport" and b=="matched"):
            for l,h in zip(r["updates"][10:],q["updates"][10:]):
                assert l["scheduled_cut"]==h["scheduled_cut"] and l["u"]==h["u"]
        c,d=headtail(x),headtail(y)
        delta={k:c[k]-d[k] for k in c}
        i=c["share"]
        assert abs(delta["fixed"]-(1-i)*delta["early"]-i*delta["tail"])<1.e-10
        rows.append(dict(seed=s,first=c,second=d,delta=delta,steps=[r["steps"],q["steps"]],
                         sizes=[x["fixed_tokens"],x["tail_tokens"]]))
    draws=exact_draws(len(seeds))
    summary={k:scalar_panel([z["second"][k] for z in rows],[z["first"][k] for z in rows],draws)
             for k in rows[0]["delta"]}
    sign=signs(summary["tail"]["delta_per_seed"])
    return dict(candidate=m,control=b,rows=rows,summary=summary,sign=sign,
                fraction=mean(z["first"]["share"] for z in rows))


def snapshot(d):
    out={}
    for k in TAGS:
        panel=d["math_unit"].get("panel") if k=="math_unit" else d["panels"].get(k)
        if not panel:
            continue
        pairs=[("unit","unitmean")] if k in ("unit","math_unit") else PAIRS
        out[k]=[compare(k,panel["seeds"],m,b) for m,b in pairs]
    if "unit" in out and "math_unit" in out:
        adjusted=holm({k:out[k][0]["sign"]["p"] for k in ("unit","math_unit")})
        for k,x in adjusted.items():
            out[k][0]["sign"]["holm"]=x
    return serialize_records(out)


def export(data):
    out=io.StringIO()
    w=csv.writer(out)
    names=["early","tail","fixed","fresh","nll"]
    w.writerow(["panel","candidate","control","seed","steps_candidate","steps_control",
                "fixed_positions","tail_positions",*[f"{a}_{b}" for a in ("first","second","delta") for b in names]])
    for k,contrasts in data.items():
        for c in contrasts:
            for r in c["rows"]:
                w.writerow([k,c["candidate"],c["control"],r["seed"],*r["steps"],*r["sizes"],
                           *[r[t][v] for t in ("first","second","delta") for v in names]])
    runtime.save_text("next/tail_effect.csv",out.getvalue())


def section(data,mdtable,ci,title):
    if not data:
        return []
    labels=dict(controlled="100 步",budget="150 秒",unit="GSM8K 300 秒",math_unit="MATH 150 秒")
    rows=[]
    for name,contrasts in data.items():
        for r in contrasts:
            s=r["summary"]
            t=r["sign"]
            rows.append([labels[name],title[r["candidate"]]+" − "+title[r["control"]],
                        f"{100*r['fraction']:.1f}",f"{s['early']['delta']:+.5f}",
                        f"{s['tail']['delta']:+.5f}",ci(s["tail"]["ci95"],1,5),
                        f"{s['fixed']['delta']:+.5f}",f"{s['nll']['delta']:+.5f}",
                        f"{t['lower']} / {len(r['rows'])}"])
    result=["## 提前结束对前后两段的影响",
       "每个训练种子均使用初始学生生成的同一批验证轨迹，比较前 160 个位置和其后位置。由固定 KL、尾部 KL 和对应位置数还原前段均值。每项差值用候选减对照，负数表示候选的损失较低。尾部占比按种子平均，末列统计尾部 KL 更低的种子数。",
       mdtable(["实验","候选 − 对照","尾部 %","Δ 前段","Δ 尾部","尾部 95%","Δ 全段","Δ 答案 NLL","尾部更低"],rows),
       "100 步与 150 秒的前两组 GSM8K 结果用于提出问题。相同预算分布下的直接平均对照能分离权重选择的影响。固定截断的终点不同。即使终点相同，学生更新后文本和每次实际生成的 token 数也可能不同。各配对的原始值见 [分段结果](tail_effect.csv)。"]
    if "math_unit" in data and "holm" in data["math_unit"][0]["sign"]:
        counts=[]
        for k in ("unit","math_unit"):
            s=data[k][0]["sign"]
            counts.append(f"{labels[k]} 原始 p={s['p']:.4f}，调整后 p={s['holm']:.4f}")
        result+=["在逐位置覆盖的两组训练开始前，另行记录了[尾部比较方案](tail_protocol.json)。每组只检验逐位置校正相对同终点直接平均的尾部 KL。采用双侧精确符号检验，去除平局，对两个任务做 Holm 校正。"+"。".join(counts)+"。"
           "每个任务只有六个种子，即便全部同方向，双侧 p 值最小为 0.03125。两个比较中最小的调整后 p 值不低于 0.0625。检验只能描述方向一致性，不足以确认两个任务上的泛化优势。"]
    return result
