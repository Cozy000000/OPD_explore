"""Joint sensitivity analysis for eight previously specified sign-test families."""
import csv
import io
from statistics import mean

from . import runtime
from .tail_effect import signs,holm


FAMILIES={"elapsed":"等时尾部","repeat":"百步尾部","beyond":"超过上限",
          "duration":"上限干预","floor":"保底误差","engine":"引擎吞吐","training":"保底尾部",
          "deployment":"完整等时"}
LABELS={"gsm":"GSM8K","math":"MATH 整数"}
METRICS={"elapsed":"KL","repeat":"KL","beyond":"KL","duration":"百分点",
         "floor":"相对 MSE","engine":"百分比","training":"KL","deployment":"KL"}
CONTRASTS={"unit":"原校正减平均","l2":"投影减平均","initial":"投影减平均，初始学生",
           "teacher":"投影减平均，教师","1024-256":"1024 减 256 的相对增幅差",
           "positive-l2":"六终点减四终点","vllm-l2":"vLLM 投影相对完整",
           "positive-posmean":"六终点保底减平均","ordered-flash":"最终版减原版，300 秒固定 KL"}


def combine(rows):
    output=[]
    for family,label in FAMILIES.items():
        targets=[x for x in rows if x["family"]==family]
        assert len(targets)==(4 if family in ("repeat","beyond") else 2)
        local=holm({r["id"]:r["p"] for r in targets})
        for r in targets:
            assert local[r["id"]]==r["holm"]
        output+=targets
    assert len(output)==len(rows)==len({x["id"] for x in output})==20
    broad=holm({r["id"]:r["p"] for r in output})
    for r in output:
        r["holm20"]=broad[r["id"]]
        assert r["holm20"]>=r["holm"]
    return dict(rows=output,tests=len(output),
                families=len(FAMILIES),local=sum(x["holm"]<.05 for x in output),
                joint=sum(x["holm20"]<.05 for x in output))


def collect(d):
    out=[]
    def add(family,task,contrast,values,reported):
        assert contrast in CONTRASTS
        assert len(values)==(6 if family=="elapsed" else 12)
        key="/".join([family,task,contrast])
        v=signs(values)
        assert {k:reported[k] for k in v}==v
        out.append(dict(id=key,family=family,task=task,contrast=contrast,units=METRICS[family],
                        seeds=len(values),mean_difference=mean(values),**v,holm=reported["holm"]))
    for task in LABELS:
        old=d["tails"]["unit" if task=="gsm" else "math_unit"][0]
        add("elapsed",task,"unit",old["summary"]["tail"]["delta_per_seed"],old["sign"])
        for method in ("unit","l2"):
            c=d["repeat"]["groups"][task]["comparisons"][method+"-vs-unitmean"]
            add("repeat",task,method,c["tail_kl"]["delta_per_seed"],c["tail_sign"])
        for x in d["extension"]["groups"].values():
            if x["task"]==task:
                add("beyond",task,x["source"],x["segments"]["beyond"]["per_seed"],x["sign"])
        x=d["rescale"][task]["change"]
        add("duration",task,"1024-256",x["seed_deltas"],x["sign"])
        x=d["positive"]["branch"][task]
        add("floor",task,"positive-l2",x["delta"],x["sign"])
        x=d["service"]["tasks"][task]
        add("engine",task,"vllm-l2",x["arms"]["vllm-l2"]["by_seed"],x["sign"])
        x=d["floor_fit"]["groups"][task]["comparisons"]["posmean"]
        add("training",task,"positive-posmean",x["tail_kl"]["delta_per_seed"],x["sign"])
        x=d["deployment"]["tasks"][task]
        add("deployment",task,"ordered-flash",x["fixed_kl"]["delta_per_seed"],x["sign"])
    return combine(out)


def export(d):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(d["rows"][0]),lineterminator="\n")
    w.writeheader()
    w.writerows(d["rows"])
    runtime.save_text("next/sign_tests.csv",f.getvalue())


def section(data,table):
    if not data:
        return []
    rows=[]
    for r in data["rows"]:
        rows.append([FAMILIES[r["family"]],LABELS[r["task"]],CONTRASTS[r["contrast"]],
            r["units"],f"{r['mean_difference']:+.6f}",f"{r['lower']}/{r['higher']}/{r['ties']}",
            *[f"{r[k]:.6f}" for k in ("p","holm","holm20")]])
    return ["## 把八组主检验合并校正后还剩哪些证据",
        "各自方案的主指标和检验组保持不变。为检查多次试验造成的偶然发现，再将有明确双侧配对符号检验的八组 20 项合并做一次 Holm 校正。这个合并口径是事后敏感性分析，未覆盖早期参数筛选、所有描述性区间和研究方向的选择。多个检验可以复用相同题目或种子。Holm 步降法不要求各项检验相互独立。",
        f"分组校正后 {data['local']} 项的 p 值低于 0.05，合并校正后 {data['joint']} 项低于 0.05。双侧显著性不表示方向有利。负的 KL 差或 MSE 差有利于写在前面的方法，正的吞吐增幅有利。上限干预比较 1,024 与 256 下的吞吐增幅差。第一组为每任务 6 对种子，其余各 12 对。符号列依次为负、正、零的种子数，检验剔除平局。",
        "均差是每个种子先计算对照差再对种子平均。吞吐主表则先汇总位置与秒数，所以结果可能略有不同。保底误差行采用六终点减四终点的相对 MSE 绝对差。等时和百步的尾部为固定前缀第 161 至 256 位，超过上限为第 257 至 512 位。",
        table(["组别","任务","比较","单位","种子均差","负/正/零","原始 p","组内 p","合并 p"],rows),
        "[下载全部符号检验及两种校正](sign_tests.csv)"]
