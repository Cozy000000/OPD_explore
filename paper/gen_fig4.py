"""Independent 100-update and 150-second comparisons against their own full runs."""
from opd.analysis import read
from .style import render,BLUE,ORANGE,GRAY,INK,LIGHT,ticks,TITLES


def generate():
    data=read("next/summary.json")["panels"]
    rows=[]
    for k in ("controlled","budget"):
        p=data[k]
        q=p["questions"]
        assert q["initial"]["n"]==1319
        assert len(p["seeds"])==(3 if k=="controlled" else 5)
        rows.append({m:(100*r["vs_full"]["delta"],*[100*v for v in r["vs_full"]["ci95"]])
                     for m,r in q["arms"].items()})
    active=[m for m in rows[1] if m!="full"]
    xt=ticks(min(min(r[m][1] for m in active) for r in rows),
             max(max(r[m][2] for m in active) for r in rows),6)
    def draw(p):
        top,bottom=20,219
        for i,r in enumerate(rows):
            x0,x1=106+i*208,254+i*208
            color=(BLUE,ORANGE)[i]
            fx=lambda v:x0+2+(x1-x0-4)*(v-xt[0])/(xt[-1]-xt[0])
            p.txt(x0,8,"(a)" if i==0 else "(b)",10,bold=True)
            p.txt((x0+x1)/2,8,("100 updates","150 seconds")[i],9.5,bold=True)
            p.txt(x1+23,8,"Δ",9.5,bold=True)
            for v in xt:
                p.line(fx(v),top,fx(v),bottom,GRAY if v==0 else LIGHT,.85 if v==0 else .55)
                p.txt(fx(v),bottom+8,f"{v:g}",8.5)
            p.line(x0,bottom,x1,bottom)
            for j,m in enumerate(active):
                y=30+19.7*j
                v,lo,hi=r[m]
                if i==0:
                    p.txt(x0-8,y,TITLES[m],9.3,"right")
                p.whisker(fx(lo),fx(hi),y,color)
                p.mark(fx(v),y,color,2.8,i)
                p.txt(x1+23,y,f"{v:+.2f}",9.1,c=color)
        p.txt(292,242,"Accuracy change from full generation (percentage points)",10)
    render("fig4_accuracy",510,253,draw)


if __name__=="__main__":
    generate()
