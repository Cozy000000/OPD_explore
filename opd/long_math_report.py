"""Matched-update tail check and matched-time endpoint for the long MATH intervention."""
from statistics import mean
import csv
import io

import numpy as np

from . import runtime,long_math as m
from .analysis import read,effect
from .math_tasks import partition
from .online_stats import scalar_panel,paired_questions,serialize_records
from .tail_effect import signs,holm


def items(tag,labels,adapter=None):
    t=read(m.eval_path(tag))
    assert t["adapter"]==adapter and t["limit"]==m.HORIZON
    assert t["source"]==read("next/math_protocol.json")["splits"]["test"]["digest"]
    assert t["n"]==len(t["rows"])==len(labels)==1024
    for j,(i,y,b,n,e,b1,b2,alt) in enumerate(t["rows"]):
        assert j==i and b==int(y==labels[i])
        assert e in (0,1) and 1<=n<=m.HORIZON and (e or n==m.HORIZON)
        assert 0<=b<=alt<=1 and (y is None or b==alt)
        assert b1 in (0,1) and b2 in (0,1) and (n>512 or b2==b) and (n>256 or b1==b)
    for field,j in (("correct",2),("correct_256",5),("correct_512",6),("loose",7)):
        assert t[field]==sum(u[j] for u in t["rows"])
    assert t["strict"]==sum(u[2]*u[4] for u in t["rows"])
    assert t["truncated"]==sum(1-u[4] for u in t["rows"])
    return t


def measures(t):
    return dict(accuracy=t["correct"]/t["n"],at256=t["correct_256"]/t["n"],
        at512=t["correct_512"]/t["n"],strict=t["strict"]/t["n"],truncated=t["truncated"]/t["n"],
        loose=t["loose"]/t["n"])


def snapshot():
    if not (runtime.ROOT/m.PROTO).is_file():
        return {}
    assert read(m.PROTO)==m.design()
    cases=[(k,s) for k in m.METHODS for s in m.SEEDS]
    trained=sum(read(m.train_path(k,s))["complete"] for k,s in cases
                if (runtime.ROOT/m.train_path(k,s)).is_file())
    tested=sum((runtime.ROOT/m.eval_path(m.name(k,s))).is_file() for k,s in cases)
    ready=all((runtime.ROOT/m.eval_path(t)).is_file() for t in ("initial","teacher"))
    state=dict(trained=trained,tested=tested,total=len(cases),complete=ready and trained==tested==len(cases))
    if not state["complete"]:
        return state
    for i in range(6):
        assert read(f"next/longmath_{i}_environment.json")["spec"]==m.design()
    labels=[x["label"] for x in partition()[0]["test"]]
    rows=[]
    scores={k:[] for k in m.METHODS}
    anchors={t:measures(items(t,labels)) for t in ("initial","teacher")}
    for s in m.SEEDS:
        for k,r in zip(m.METHODS,m.verify(s)):
            t=items(m.name(k,s),labels,r["adapter"])
            scores[k].append([u[2] for u in t["rows"]])
            a,b=r["evals"]
            n=sum(q["tokens"] for q in r["updates"])
            dt=b["train_seconds"]
            rows.append(dict(panel="longmath",seed=s,method=k,steps=r["steps"],tokens=n,seconds=dt,
                     tokens_per_second=n/dt,step60_fixed=a["fixed_kl"],step60_early=a["early_kl"],
                     step60_tail=a["tail_kl"],fixed_tokens=a["fixed_tokens"],tail_tokens=a["tail_tokens"],
                     fixed_kl=b["fixed_kl"],early_kl=b["early_kl"],tail_kl=b["tail_kl"],
                     fresh_kl=b["kl"],answer_nll=b["answer_nll"],n=t["n"],correct=t["correct"],**measures(t)))
    draws=np.random.default_rng(2512202610).integers(0,12,size=(20000,12))
    def vals(k,q):
        return [r[q] for r in rows if r["method"]==k]
    def throughput(k):
        return list(zip(vals(k,"tokens"),vals(k,"seconds")))
    fields=[k for k in rows[0] if k not in ("panel","seed","method")]
    groups={k:dict(**{q:mean(vals(k,q)) for q in fields},speed=effect(throughput("full"),throughput(k),draws))
            for k in m.METHODS}
    pairs={}
    for a,b in (("l2","full"),("l2","unitmean"),("unitmean","full")):
        x={q:scalar_panel(vals(b,q),vals(a,q),draws) for q in fields if q!="accuracy"}
        x["accuracy"]=paired_questions(scores[b],scores[a])
        x["speed"]=effect(throughput(b),throughput(a),draws)
        pairs[a+"-"+b]=x
    tests={}
    for name,key,field in (("matched","l2-unitmean","step60_tail"),("elapsed","l2-full","fixed_kl")):
        u=pairs[key][field]
        tests[name]=dict(contrast=key,field=field,delta=u["delta"],ci95=u["ci95"],
                         values=u["delta_per_seed"],**signs(u["delta_per_seed"]))
    adj=holm({k:v["p"] for k,v in tests.items()})
    for k,v in tests.items():
        v["holm"]=adj[k]
    return serialize_records(dict(**state,rows=rows,methods=groups,comparison=pairs,anchors=anchors,tests=tests))


def combined(old,extra):
    """Retain the recorded original 20-test analysis, add a separate 22-test check."""
    assert extra["complete"] and old["tests"]==20
    rows=[dict(id=r["id"],delta=r["mean_difference"],lower=r["lower"],higher=r["higher"],
               ties=r["ties"],p=r["p"],holm=r["holm"],holm20=r["holm20"]) for r in old["rows"]]
    for name,t in extra["tests"].items():
        rows.append(dict(id="longmath/"+name,delta=t["delta"],lower=t["lower"],higher=t["higher"],
                         ties=t["ties"],p=t["p"],holm=t["holm"],holm20=""))
    adj=holm({r["id"]:r["p"] for r in rows})
    assert len(adj)==len(rows)==22
    for r in rows:
        r["holm22"]=adj[r["id"]]
        assert r["holm22"]>=r["holm"]
    return dict(rows=rows,local=sum(r["holm"]<.05 for r in rows),joint=sum(r["holm22"]<.05 for r in rows))


def export(x,family=None):
    assert x["complete"]
    def write(path,rows):
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        runtime.save_text("next/"+path+".csv",f.getvalue())
    write("longmath",x["rows"])
    if family:
        write("sign_tests_extended",family["rows"])
    runtime.save("next/longmath_summary.json",x)


def section(x,table,ci,brief=False):
    if not x.get("complete"):
        return []
    rows=[]
    other=[]
    for k,label in (("full","完整"),("unitmean","直接平均"),("l2","投影校正")):
        arm=x["methods"][k]
        speed=arm["speed"]
        rows.append([label,f"{arm['steps']:.1f}",f"{speed['candidate_tps']:,.0f}",
           f"{speed['gain_pct']:+.2f}",ci(speed["ci95_pct"]),f"{arm['step60_tail']:.5f}",
           f"{arm['fixed_kl']:.5f}",f"{100*arm['accuracy']:.2f}"])
        other.append([label,*[f"{arm[k]:.5f}" for k in
             ("step60_early","early_kl","tail_kl","fresh_kl","answer_nll")],
             *[f"{arm[k]*100:.2f}" for k in ("at256","at512","strict","loose","truncated")]])
    fields={"matched":"60 步，投影减直接平均，641–1,024 位",
            "elapsed":"450 秒，投影减完整，所有位置"}
    controls=[]
    for k,r in x["tests"].items():
        controls.append([fields[k],f"{r['delta']:+.5f}",ci(r["ci95"],1,5),
            f"{r['lower']}/12",f"{r['p']:.5f}",f"{r['holm']:.5f}"])
    z=x["comparison"]["l2-full"]["accuracy"]
    y=x["comparison"]["l2-unitmean"]["accuracy"]
    p=["## MATH 的长回答训练",
      "在 1,024 上限看到配对测速转正后，另选 12 个训练种子，独立训练 36 个学生。这项探索沿用本地 MATH 整数题。每组 450 秒，前四个更新共同完整生成并计时。三个方案都使用第一版优化解码器，两个短生成方案复用每一步的预抽终点。评测采用 1,024 上限的独立贪心解码。增幅均相对本组完整生成。",
      table(["方案","步数","token/s","增幅 %","95%","60 步尾部 KL","最终固定 KL","准确率 %"],rows),
      table(["固定验证 KL 的主比较","Δ KL","95%","更低","双侧 p","校正 p"],controls),
      f"准确率方面，投影相对完整生成变化 {100*z['delta']:+.2f} 个百分点（95% 区间 {ci(z['ci95'],100)}），相对相同终点直接平均变化 {100*y['delta']:+.2f} 个百分点（{ci(y['ci95'],100)}）。短方案每次更新使用相同的预抽上限，但学生参数、实际回答和最终步数可以不同。"]
    if not brief:
        a,b=[x["anchors"][k] for k in ("initial","teacher")]
        p.extend([f"初始学生和教师在相同 1,024 上限的准确率为 {100*a['accuracy']:.2f}% 和 {100*b['accuracy']:.2f}%。两项主比较以种子为单位做双侧符号检验，再在本组内做 Holm 校正。KL 区间按种子配对重采样，准确率另对题号配对重采样。下表在同一条 1,024 轨迹上读取两个较短前缀。含 EOS 要求正常结束并答对。宽松口径在缺少方框时读取最后一个数字。",
            table(["方案","60 步前段","最终前段","最终尾部","新 KL","参考 NLL","256 %","512 %","含 EOS %","宽松 %","截断 %"],other),
            "新增 36 次训练以测试题复用和选择较高测速收益场景为局限。参见[方案](longmath_protocol.json)、[逐种子记录](longmath.csv)和[完整对照](longmath_summary.json)。"])
    return p
