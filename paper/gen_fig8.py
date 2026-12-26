"""Seed-level early vs late effects relative to the same schedule with a plain mean."""
from opd.analysis import read
from .style import render,BLUE,ORANGE,GRAY,LIGHT,ticks


def generate(output=render):
    d=read("next/summary.json")["repeat"]
    assert d["complete"]
    groups=d["groups"]
    keys=("early_kl","tail_kl","fixed_kl","fresh_kl")
    label=("Fixed, 1–160","Fixed, 161–256","Fixed, all","Fresh, all")
    methods=("unit","l2")
    pairs=["unit-vs-unitmean","l2-vs-unitmean"]
    def draw(p):
        for i,(name,col) in enumerate([("Coverage weights",BLUE),("Projected weights",ORANGE)]):
            x=132+i*136
            p.mark(x,8,col,2.55,i)
            p.txt(x+7,8,name,9.4,"left")
        for j,t in enumerate(("gsm","math")):
            rows=groups[t]["comparisons"]
            assert len(groups[t]["seeds"])==12
            values=[1000*x for name in pairs for key in keys for x in rows[name][key]["delta_per_seed"]]
            ends=ticks(min([0.,*values]),max([0.,*values]),5)
            left=82+j*216
            top,bot,right=34,205,left+197
            p.txt(left,23,("(a)","(b)")[j],10,bold=True)
            p.txt((left+right)/2,23,("GSM8K","MATH integer subset")[j],9.6,bold=True)
            fx=lambda v:left+5+(right-left-10)*(v-ends[0])/(ends[-1]-ends[0])
            for v in ends:
                p.line(fx(v),top,fx(v),bot,GRAY if v==0 else LIGHT,.85 if v==0 else .55)
                p.txt(fx(v),bot+8,f"{v:g}",8.7)
            p.line(left,bot,right,bot)
            for i,key in enumerate(keys):
                yc=top+21+i*42.5
                if j==0:
                    p.txt(left-9,yc,label[i],9.2,"right")
                for n,m in enumerate(methods):
                    summary=rows[pairs[n]][key]
                    c=(BLUE,ORANGE)[n]
                    y=yc-8.+16*n
                    v=summary["delta_per_seed"]
                    assert abs(sum(v)/12-summary["delta"])<1.e-10
                    for a,value in enumerate(v):
                        p.mark(fx(1000*value),y-3+(a%3-1)*1.9,c,1.05,n)
                    a,b=summary["ci95"]
                    p.whisker(fx(1000*a),fx(1000*b),y+3.25,c)
                    p.mark(fx(1000*summary["delta"]),y+3.25,c,2.25,n)
        p.txt(287,231,"KL difference from same-cutoff averaging (0.001 nats)",9.8)
    output("fig8_repeat",510,242,draw)


if __name__=="__main__":
    generate()
