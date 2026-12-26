"""Self-contained, offline reader for the experiment report. No CDNs or network calls."""
import base64
import json
from html import escape
import re
from pathlib import Path

from . import runtime,directional_panel
from .analysis import read


def length_reader(root):
    if not (root/"unit_results.json").is_file():
        return ""
    from .coverage import profile
    length=133
    unit=read(root/"unit_results.json")
    budget=read(root/"token_plans.json")["adjacent"]
    v=read(root/"transport.json")
    plans=[("共享幂律",profile(v["power"]).tolist()),
           ("方差受限",profile(read(root/"minimax.json")["robust"]).tolist()),
           ("只拟合梯度",profile(v["transport"]).tolist()),
           ("最大覆盖",unit["profile"]),
           ("相邻两点",[sum(q["p"]*min(q["cut"],n) for q in budget) for n in range(257)])]
    lines=[]
    for label,data in plans:
        a=data[length]
        raw=json.dumps([round(x,9) for x in data],separators=(",",":"))
        lines.append(f'<div class="prob" data-curve="{raw}"><span>{label}</span>'
                     f'<span class="track"><span style="width:{100*a/length:.4f}%"></span></span>'
                     f'<span>{a:.2f}</span></div>')
    return ('<section class="policy lengths"><h3>改变一条回答的自然长度</h3>'
            '<p>计划预算固定为 178.205 轮。拖动滑块，查看不同停止分布平均能看到多少个 token。'
            '条形长度是可见数占该回答长度的比例。共享幂律和相邻两点允许偏差。</p>'
            f'<label>1 <input aria-label="自然长度" type="range" min="1" max="256" value="{length}" step="1" '
            f'aria-controls="length-bars" oninput="showLength(this)"> 256　<output>{length} token</output></label>'
            f'<div id="length-bars" aria-live="polite">{"".join(lines)}</div></section>')


def policy_reader(root):
    """Render all measured policy points. The slider does no interpolation."""
    if not (root/"minimax_curve.json").is_file():
        return ""
    data=read(root/"minimax_curve.json")
    selected=read(root/"minimax.json")["robust"]["cap_risk"]
    i=next(index for index,v in enumerate(data) if v["cap"]==selected)
    cards=[]
    for index,r in enumerate(data):
        assert abs(sum(p*(n+1)*32 for n,p in enumerate(r["prob"]))-178.20525122407508)<1.e-5
        summary=(f'<strong>方差上限 {r["cap"]:.4f}</strong>　'
                 f'拟合 MSE {r["fit_mse"]:.5f}　验证 MSE {r["validation_mse"]:.5f}　'
                 f'完整预算概率 {100*r["prob"][-1]:.1f}%')
        bars=[]
        for n,p in enumerate(r["prob"]):
            assert 0<=p<=1.
            bars.append(f'<div class="prob"><span>{32*(n+1)} 轮</span>'
                        f'<span class="track"><span style="width:{p*100:.4f}%"></span></span>'
                        f'<span>{p*100:.2f}%</span></div>')
        flag="" if index==i else " hidden"
        cards.append(f'<div data-point="{index}"{flag}><p>{summary}</p>{"".join(bars)}</div>')
    return ('<section class="policy"><h3>查看相同预算下的停止概率</h3>'
            '<p>拖动滑块查看 16 个实际求解的方案。平均预算都为 178.205 轮。每行显示预先抽到相应终点的概率，遇到 EOS 可能更早结束。验证 MSE 来自 8 批先导留出数据。</p>'
            f'<label>更严格 <input type="range" step="1" min="0" max="{len(data)-1}" value="{i}" '
            'aria-label="选择最坏方差上限" aria-controls="risk-cards" oninput="showPolicy(this)"> 更宽松</label>'
            f'<button type="button" onclick="restorePolicy(this,{i})">回到训练方案</button>'
            f'<div id="risk-cards" aria-live="polite">{"".join(cards)}</div></section>')


def inline(content):
    safe=escape(content)
    safe=re.sub(r"\*\*([^*]+)\*\*",r"<strong>\1</strong>",safe)
    safe=re.sub(r"\[([^]]+)\]\(((?:https://|\.\./)?[-\w.#:/]+)\)",r'<a href="\2">\1</a>',safe)
    return safe


def render_table(lines,number):
    cells=[[s.strip() for s in line.strip("|").split("|")] for line in lines]
    assert len(cells)>=3 and all(len(row)==len(cells[0]) for row in cells)
    assert all(x=="---" for x in cells[1])
    header="<tr>"+"".join("<th>"+inline(x)+"</th>" for x in cells[0])+"</tr>"
    rows="".join("<tr>"+"".join("<td>"+inline(x)+"</td>" for x in row)+"</tr>" for row in cells[2:])
    search=('<label>筛选本表 <input type="search" placeholder="输入方法或数据集" '
            'oninput="filterRows(this)" aria-controls="tab'+str(number)+'"></label>' if len(cells)>9 else "")
    return (f'<section>{search}<div class="scroll"><table id="tab{number}"><thead>{header}</thead>'
            f'<tbody>{rows}</tbody></table></div></section>')


FIGS={
    "让教师提前处理当前批的前缀":("fig13_overlap","每行都用所选排程的流水教师算作候选。依次对比整段学生算、延迟发送相同分块、相同排程的学生算和固定间隔的教师算。小符号是六个训练种子各 24 步的吞吐变化，大符号和横线为合并增幅与全部 46,656 种按种子配对重采样的 95% 区间。右侧是含输入、隐状态、梯度和损失的数据载荷变化。"),
    "另一个方向，解冻学生输出头后的通信下界":("fig12_head","学生宽 1,024，教师宽 4,096，词表 151,936。横轴为监督位置数，采用对数刻度。纵轴为双向最少实数坐标占直接发送教师状态的比例。两因子均训练时，秩 8、64、128 各自在 592、4,746、9,488 个位置开始节省，此前曲线与全量头重合。假设输入含联合开集、当前头公开且处于一般位置，返回隐状态与所需头梯度，省略全批 KL 标量。图中给出理论坐标量，延迟与有限精度误差另测。"),
    "用原始解码器直接复核最终方案":("fig11_direct","每项任务 6 个种子各 100 步。首行为最终版相对原版，两者都保留完整生成。其余两行是截断相对最终版和原版。小符号为各个种子，较大符号和横线为合并吞吐增幅和按种子整体配对重采样的 95% 区间。竖虚线表示 5%。"),
    "保留完整生成的工程对照":("fig7_decode","变长注意力解码逐项消融，左图相对原解码器，右图相对上一行。每项依次累加。GSM8K 与 MATH 各含 6 个种子、每种子 6 个相同更新起点。横线为两级配对重采样 95% 区间。"),
    "用完整更新判断是否值得缩短生成":("fig9_routing","左图按 12 步完整生成预测吞吐变化，再用独立的 48 个配对起点检验候选。虚线为 5% 门槛，横线为按种子和状态两级重采样的配对 95% 区间。右图分开显示实际位置与耗时降幅。"),
    "训练上限之外的固定前缀":("fig10_extension","12 个配对训练种子的投影权重相对同终点平均的 KL 变化，横线为种子与题号交叉重采样的 95% 区间。两个固定前缀来源各贪心生成至多 512 个位置。横虚线以下的区间超出训练上限。"),
    "固定更新次数的同终点复验":("fig8_repeat","两组分别比较原覆盖权重、投影权重相对相同终点直接平均的 KL 差。每个任务使用 12 个新训练种子，100 步，验证 128 道题。小点是逐种子差值，大点和横线为均值和配对 95% 区间。两图横轴范围分别设定。"),
    "同样的计划轮数，最多能看到多少位置":("fig6_coverage","左图为每种自然长度下，相对共享幂律多看见的位置数。右图为用同一变长注意力解码器实测的吞吐变化。8 个种子各 8 对，区间按种子和起点配对重采样。相邻终点与幂律允许偏差。"),
    "同时控制最坏方差和实际梯度误差":("fig5_frontier","同样的平均解码轮数和四倍权重上限。左图为 16 批先导数据上的约束优化，竖虚线连接最坏方差界相同的两个策略。右图为 6 个种子、18 个新批次逐分支积分的相对均方误差。横线为两级配对重采样的 95% 区间。"),
    "分支积分与独立自动微分对照":("fig1_estimation","两种校正方案的配对速度与条件均值误差。左图有 6 个种子、48 个同起点批次，横线是配对 95% 区间，虚线为 5%。右图对 3 个种子共 6 个批次逐分支积分。"),
    "独立 100 步训练":("fig2_training","3 个种子，每种方法 100 步，128 道留出题。左图为新轨迹 KL，右图为同一步固定轨迹尾部相对完整生成的差值。"),
    "配对端到端速度":("fig3_workloads","校正 160 相对各自工作负载下完整生成的监督吞吐。首行 6 个种子，每种子 8 对。其余 3 个种子，每种子 4 对。横线表示 95% 配对区间。"),
    "等时间训练，五个新种子":("fig4_accuracy","1,319 道测试题的准确率差值，单位为百分点。左图 3 个种子运行 100 步，右图 5 个新种子运行 150 秒。对种子和问题同时配对重采样，横线为 95% 区间。"),
}


def convert(markdown,root):
    body,menu=[],[]
    n=0
    for part in markdown.strip().split("\n\n"):
        text=part.strip()
        if not text:
            continue
        if text.startswith("# "):
            body.append("<h1>"+inline(text[2:])+"</h1>")
        elif text.startswith("## "):
            name=text[3:]
            tag="part"+str(len(menu)+1)
            menu.append(f'<a href="#{tag}">{inline(name)}</a>')
            body.append(f'<h2 id="{tag}">{inline(name)}</h2>')
            if name in FIGS:
                label,caption=FIGS[name]
                path=root/"figures"/(label+".png")
                if path.is_file():
                    img=base64.b64encode(path.read_bytes()).decode("ascii")
                    body.append(f'<figure><img src="data:image/png;base64,{img}" alt="{escape(caption)}">'
                                f'<figcaption>{escape(caption)}</figcaption></figure>')
            if name=="另一个方向，解冻学生输出头后的通信下界":
                body.append(directional_panel.panel(root))
            if name=="同时控制最坏方差和实际梯度误差":
                body.append(policy_reader(root))
            if name=="同样的计划轮数，最多能看到多少位置":
                body.append(length_reader(root))
            if name=="每个可见 token 都有正权重时的最优覆盖":
                from .positive_curve import floor_reader
                body.append(floor_reader(root))
        elif text.startswith("### "):
            body.append("<h3>"+inline(text[4:])+"</h3>")
        elif text.startswith("| "):
            n+=1
            body.append(render_table(text.splitlines(),n))
        elif text.startswith("- ") or text.startswith("1. "):
            tag="ol" if text.startswith("1. ") else "ul"
            items=[inline(re.sub(r"^(- |\d+\. )","",s)) for s in text.splitlines()]
            body.append(f"<{tag}><li>"+"</li><li>".join(items)+f"</li></{tag}>")
        else:
            body.append("<p>"+inline(text)+"</p>")
    return HEADER+"\n".join(menu)+"</nav><main>"+"\n".join(body)+FOOTER


def save():
    root=runtime.ROOT/"next"
    html=convert((root/"report.md").read_text(),root)
    assert html.count("<table ")==html.count("</table>") and html.count("<table ")>1
    assert '<script src=' not in html and "fetch(" not in html
    runtime.save_text("next/report.html",html)


HEADER="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>全词表在线蒸馏实验报告</title>
<style>
:root{color:#152937;background:#fff;font:16px/1.78 system-ui,"Noto Sans CJK SC",sans-serif}
body{margin:0 auto;max-width:1470px;display:grid;grid-template-columns:235px minmax(0,1fr);gap:48px;padding:0 38px}
nav{position:sticky;top:0;align-self:start;max-height:94vh;overflow:auto;padding:32px 0}
nav a{display:block;padding:6px 0;font-size:14px;line-height:1.45;text-decoration:none;color:#405568}
nav a:hover,a{color:#006777;text-underline-offset:4px}
nav .brand{display:block;font-size:15px;font-weight:700;color:#006777;margin-bottom:14px;letter-spacing:.06em}
main{padding:28px 0 80px;overflow-wrap:anywhere}
h1{font-size:clamp(26px,3vw,39px);line-height:1.32;letter-spacing:-.03em;margin:.15em 0 .55em}
h2{font-size:23px;margin-top:2em;padding-top:.65em;border-top:2px solid #246270}
h3{font-size:18px;margin:1.8em 0 .55em}p,li{max-width:92ch}li{margin-bottom:.6em}
strong{color:#074e5e}h1+p,figcaption{color:#516372;font-size:14px}
section{margin:1.55em 0;break-inside:avoid}div.scroll{overflow-x:auto}
label,input{color:#526779;font-size:14px}input{padding:.5em .8em;border:1px solid #b8cbd1;border-radius:4px;margin-bottom:.6em}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.42;font-variant-numeric:tabular-nums}
tr:hover{background:#eff7f8}td,th{text-align:right;white-space:nowrap;border-bottom:1px solid #dee6ea;padding:9px 8px}
th{color:#174857;border-top:1px solid #91aebb;background:#f0f5f7}
td:first-child,th:first-child{text-align:left}
figure{margin:1.6em 0;max-width:1020px;break-inside:avoid}
img{display:block;width:100%;height:auto}figcaption{margin-top:.8em}
.policy{border-left:3px solid #006777;background:#f5f8f9;padding:14px 22px;max-width:850px}
.policy h3{margin:0}.policy p{font-size:14px;font-variant-numeric:tabular-nums}
.policy input{width:clamp(80px,35%,360px);accent-color:#006777;vertical-align:middle;margin:0}
.policy button{border:1px solid #75949b;background:white;padding:4px 10px;margin-left:1em;color:#074e5e;border-radius:4px;cursor:pointer}
.prob{display:grid;grid-template-columns:60px 1fr 65px;align-items:center;gap:10px;font-size:14px;font-variant-numeric:tabular-nums}
.prob span:last-child{text-align:right}.track{background:#dce7ec;height:10px}
.track span{background:#09786d;height:100%;display:block}
.lengths .prob{grid-template-columns:80px 1fr 65px}
.lengths .prob:nth-child(4){color:#006aa6;font-weight:bold}
.lengths .prob:nth-child(4) .track span{background:#006aa6}
.positive .prob{grid-template-columns:120px 1fr 66px}
.positive .prob:nth-of-type(even) .track span{background:#006aa6}
.positive .prob span:first-child{text-align:left}
@media(max-width:930px){body{display:block;padding:14px}nav{position:static;padding:12px 0;max-height:none}
nav a{display:inline-block;margin-right:16px}main{padding-top:2px}}
@media print{body{display:block;padding:0}nav,label,button{display:none}td,th{font-size:8pt;padding:4pt;white-space:normal}
h2,h3{break-after:avoid}div.scroll{overflow:visible}tr[hidden]{display:table-row}}
"""+directional_panel.STYLE+"""</style></head><body><nav aria-label="报告目录"><span class="brand">OPD / 每组双卡</span>"""
FOOTER="""</main><script>"""+directional_panel.SCRIPT+"""
function showLength(input) {
 const n=Number(input.value)
 const bars=document.getElementById(input.getAttribute("aria-controls"))
 input.parentElement.querySelector("output").textContent=n+" token"
 for (const row of bars.children) {
   const seen=JSON.parse(row.dataset.curve)[n]
   row.lastElementChild.textContent=seen.toFixed(2)
   row.children[1].firstElementChild.style.width=(100*seen/n).toFixed(4)+"%"
 }
}
function showPolicy(input) {
 const cards=document.getElementById(input.getAttribute('aria-controls'))
 for (const page of cards.children) page.hidden=(page.dataset.point ?? page.dataset.floor)!==input.value
}
function restorePolicy(button,index) {
 const input=button.closest('section').querySelector('input')
 input.value=index
 showPolicy(input)
}
function filterRows(input) {
 const text=input.value.trim().toLowerCase()
 const table=document.getElementById(input.getAttribute("aria-controls"))
 for (const row of table.tBodies[0].rows) row.hidden=!row.textContent.toLowerCase().includes(text)
}
</script></body></html>"""
