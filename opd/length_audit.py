"""Out-of-budget sensitivity to a longer answer cap. Never select adapters on test scores."""
from statistics import mean
from .hardware_report import load,exists
from .online_stats import testset


def comparison(tag):
    a=load("test/"+tag+"-256")
    b=load("test/"+tag+"-512")
    assert a["source"]==b["source"] and a["n"]==b["n"]==1319
    assert a.get("adapter")==b.get("adapter")
    assert len(b["prefix256"])==len(b["rows"])==len(a["rows"])==b["n"]
    same=0
    flips=0
    old=0
    ended=0
    win=lost=0
    for l,p,y in zip(a["rows"],b["prefix256"],b["rows"]):
        assert l[0]==p[0]==y[0]
        assert p[3]==min(y[3],256)
        if p[4]:
            assert p==y
        same+=int(l==p)
        flips+=int(l[2]!=p[2])
        old+=p[2]
        ended+=p[4]
        win+=int(y[2]>p[2])
        lost+=int(y[2]<p[2])
    n=a["n"]
    assert b["correct"]==old+win-lost
    return dict(n=n,accuracy=b["accuracy"],strict_eos=b["strict_eos"],
                truncated=b["truncated"],undecodable=b["undecodable"],
                mismatches=n-same,prefix_score_flips=flips,prefix_truncated=n-ended,
                accuracy_256=a["accuracy"],within_accuracy_256=old/n,
                gains=win,losses=lost,within_gain=(win-lost)/n)


def snapshot(panels,contrasts):
    out={"panels":{}}
    for base in ("initial","teacher"):
        if exists(f"test/{base}-512"):
            out[base]=comparison(base)
    for label,(prefix,arms,seeds) in panels.items():
        tags=[f"{prefix}{m}-{s}" for m in arms for s in seeds]
        if not (exists("test/initial-512") and all(exists(f"test/{t}-512") for t in tags)):
            continue
        ctr=[(m,b) for m,b in contrasts if m in arms and (b in arms or b=="initial")]
        all_results=testset(arms,seeds,limit=512,prefix=prefix,compare=ctr)
        diagnostics={t:comparison(t) for t in tags}
        for m in arms:
            trials=[diagnostics[f"{prefix}{m}-{s}"] for s in seeds]
            all_results["arms"][m]["length"]={k:mean(r[k] for r in trials) for k in trials[0]}
        all_results["diagnostics"]=diagnostics
        out["panels"][label]=all_results
    return out


def section(d,mdtable,ci,titles):
    e=d.get("extended",{})
    if "initial" not in e:
        return []
    rows=[]
    def add(label,x,q=None):
        rows.append([label,f"{100*x['accuracy_256']:.2f}",f"{100*x['within_accuracy_256']:.2f}",
                     f"{100*x['accuracy']:.2f}",f"{100*x['strict_eos']:.2f}",f"{x['truncated']:.1f}",
                     f"{x['gains']:.1f} / {x['losses']:.1f}",
                     "—" if q is None else f"{100*q['delta']:+.2f}",
                     "—" if q is None else ci(q["ci95"],100)])
    add("初始学生",e["initial"])
    if "teacher" in e:
        add("教师",e["teacher"])
    for k,name in (("controlled","100 步"),("budget","150 秒"),("guard","变长 150 秒"),
                   ("unit","覆盖 300 秒"),("exploratory","探索轮")):
        if k not in e["panels"]:
            continue
        for m,y in e["panels"][k]["arms"].items():
            add(name+" / "+titles[m],y["length"],y["vs_full"])
    flat=[e["initial"]]
    if "teacher" in e:
        flat.append(e["teacher"])
    for group in e["panels"].values():
        flat+=list(group["diagnostics"].values())
    total=sum(v["n"] for v in flat)
    diff=sum(v["mismatches"] for v in flat)
    flip=sum(v["prefix_score_flips"] for v in flat)
    return ["## 答题上限改为 512 的敏感性分析",
        "看到探索轮的未完成比例后增加此项分析。所有模型在相同题目上重新贪心解码，训练上限仍为 256。列出原始 256 评测、从同次 512 生成中读取的前 256 个 token 及完整 512 评测。后两者使用相同的解码轨迹。答对变化是延长同次输出后新增和丢失的正确答案题数，按种子取均值。只计 EOS 一列把没生成 EOS 的回答一律判错。",
        mdtable(["模型","原 256 %","同次前 256 %","512 %","只计 EOS %","未结束","答对变化 + / −",
                 "对完整生成 Δ 百分点","配对 95%"],rows),
        f"在已完成的 {total:,} 条评测上，将同次前 256 个 token 的提取值、得分、输出长度和是否结束与原 256 跑法比较，共 {diff:,} 条记录有差异，其中得分变化 {flip:,} 条。这项检查不包含逐 token 等价性。512 的差值均相对同一训练面板的完整训练基线，按种子与题号配对重采样。它只检验输出上限敏感性，没有引入新的测试题。"]
