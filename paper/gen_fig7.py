"""Decoder contributions with a shared, bitwise-checked starting state per block."""
from opd.analysis import read
from .style import render,BLUE,ORANGE,GRAY,INK,LIGHT,ticks


def generate(output=render):
    rows=read("next/summary.json")["hardware"]["ladder"]
    modes=["parallel","active","account","grouped","tinygroup"]
    names=["Dual streams","Live KV ranges","Fused EOS update","Inactive queries","Rank-8 product"]
    panels=("overall","incremental")
    tasks=("gsm","math")
    assert len(rows)==2
    for key in tasks:
        for m in modes:
            r=rows[key][m]
            assert r["pairs"]==36 and 0<=r["matched"]<=36
            if r["matched"]!=36:
                assert not any(k in r for k in panels)
    def draw(p):
        for i,(label,c) in enumerate([("GSM8K",BLUE),("MATH integer subset",ORANGE)]):
            p.mark(162+102*i,7,c,2.6,i)
            p.txt(169+102*i,7,label,9.6,"left")
        for j,metric in enumerate(panels):
            vals=[x for t in tasks for m in modes for x in rows[t][m].get(metric,{}).get("ci95_pct",[])]
            ends=ticks(min([0.,*vals]),max([2.,*vals]),5)
            left=103+210*j
            top,bot,right=27,167,left+183
            p.txt(left-4,20,("(a)","(b)")[j],10,bold=True)
            fx=lambda v:left+4+(right-left-8)*(v-ends[0])/(ends[-1]-ends[0])
            for v in ends:
                p.line(fx(v),top,fx(v),bot,GRAY if v==0 else LIGHT,.9 if v==0 else .55)
                p.txt(fx(v),bot+8,f"{v:g}",8.6)
            p.line(left,bot,right,bot)
            for i,name in enumerate(modes):
                yc=top+14+i*28
                if j==0:
                    p.txt(left-10,yc,names[i],9.5,"right")
                for n,t in enumerate(tasks):
                    y=yc-4.1+8.2*n
                    r=rows[t][name]
                    c=(BLUE,ORANGE)[n]
                    if metric not in r:
                        p.txt((left+right)/2,y,"Excluded",8.5,c=c)
                        continue
                    d=r[metric]
                    a,b=d["ci95_pct"]
                    p.whisker(fx(a),fx(b),y,c)
                    p.mark(fx(d["gain_pct"]),y,c,2.45,n)
            lab=("Gain over original decoder (%)","Gain over previous row (%)")[j]
            p.txt((left+right)/2,bot+23,lab,9.8)
    output("fig7_decode",510,202,draw)


if __name__=="__main__":
    generate()
