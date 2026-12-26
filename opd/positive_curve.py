"""Replay the entire positive-weight design on real response lengths only."""
from html import escape
from statistics import mean

from .analysis import read
from .coverage import compressed_metrics
from .positive import plan,max_fraction
from .positive_trial import MU,RHO


def curve():
    lengths={}
    for k,stem in (("gsm","balance_speed"),("math","cross_math")):
        raw=read("next/"+stem+".json")
        full=[next(x for x in r["steps"] if x["variant"]=="full") for r in raw]
        lengths[k]=[[n for gpu in b["gpus"] for n in gpu["sequence_lengths"]] for b in full]
        assert len(full)==48 and [sum(v) for v in lengths[k]]==[b["tokens"] for b in full]
    settings=sorted([i/100. for i in range(40)]+[RHO,max_fraction(256,4.,MU)])
    rows=[]
    for f in settings:
        choices=plan(256,4.,MU,f)
        rules=[dict(cut=r.cut,p=r.p,terms=list(r.terms)) for r in choices]
        row=dict(floor=f,bound=1.-f,stops=[r.cut for r in choices],
                 probabilities=[r.p for r in choices])
        for k,L in lengths.items():
            m=compressed_metrics(L,rules)
            assert m["mean_ess"]<=m["mean_seen"]+1.e-8
            assert not rows or rows[-1][k]["mean_seen"]>=m["mean_seen"]-1.e-8
            row[k]=m
        rows.append(row)
    return dict(mean=MU,observed={k:mean(map(sum,L)) for k,L in lengths.items()},
                rows=rows,default=settings.index(RHO),description="equal planned mean, replay of full response counts")


def floor_reader(root):
    if not (root/"positive_curve.json").is_file():
        return ""
    d=read(root/"positive_curve.json")
    i=d["default"]
    parts=[]
    for j,row in enumerate(d["rows"]):
        flag="" if i==j else " hidden"
        cuts=escape("、".join(map(str,row["stops"])))
        first=("<p><strong>最低比例 "+f"{row['floor']*100:.2f}%</strong>　最坏方差比上界 "
               f"{row['bound']:.4f}　共 {len(row['stops'])} 个终点</p><p>终点为 {cuts}。</p>")
        bars=[]
        for k,name in (("gsm","GSM8K"),("math","MATH")):
            for key,label in (("mean_seen","可见数"),("mean_ess","有效数")):
                x=row[k][key]
                share=x/d["observed"][k]
                bars.append(f'<div class="prob"><span>{name} {label}</span>'
                            f'<span class="track"><span style="width:{100*share:.5f}%"></span></span>'
                            f'<span>{x:,.1f}</span></div>')
        parts.append(f'<div data-floor="{j}"{flag}>{first}{"".join(bars)}</div>')
    return ('<section class="policy positive"><h3>每个位置至少给多少权重</h3>'
            '<p>每批 32 条回答，期望预算 178.205 轮，权重上限 4/N。拖动滑块改变最低比例，查看每个任务 48 批完整生成长度的回放结果。'
            '每条以该任务的完整有效 token 总数为满格，数字是每批期望值。有效数用当步权重平方和的倒数表示。它只度量集中程度，不能代替实际梯度误差或吞吐量。</p>'
            f'<label>0% <input type="range" min="0" max="{len(parts)-1}" value="{i}" step="1" '
            'aria-label="选择最低权重占比" aria-controls="floor-cards" oninput="showPolicy(this)"> 39.84%</label>'
            f'<button type="button" onclick="restorePolicy(this,{i})">回到六终点</button>'
            f'<div id="floor-cards" aria-live="polite">{"".join(parts)}</div></section>')
