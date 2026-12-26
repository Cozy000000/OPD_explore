"""Same calibrated cutoff on held-out workloads. Each has its own full baseline."""
from opd.analysis import read
from .style import render,BLUE,GREEN,GRAY,ORANGE,INK,LIGHT,ticks

ROWS=(("paired_fast","GSM8K, 8B to 0.6B",48),
      ("paired_original","Original decoder + padding",12),
      ("pairs_longer","512-token limit",12),
      ("pairs_code","MBPP+ prompts",12),
      ("pairs_large_teacher","14B teacher",12),
      ("pairs_large_student","4B student, original decoder",12))


def generate():
    data=read("next/summary.json")["paired"]
    rows=[]
    for k,label,n in ROWS:
        s=data[k]["exact_160"]
        assert s["pairs"]==n
        rows.append((label,n,s["gain_pct"],*s["ci95_pct"]))
    xt=ticks(min(-1.,min(r[3] for r in rows)),max(6.,max(r[4] for r in rows)),7)
    def draw(p):
        left,right,top,bottom=165,384,21,158
        fx=lambda x:left+3+(right-left-6)*(x-xt[0])/(xt[-1]-xt[0])
        p.txt(6,8,"Workload",9.5,"left",bold=True)
        p.txt(145,8,"Batches",9.4,bold=True)
        p.txt(449,8,"Change [95% interval]",9.5,bold=True)
        for x in xt:
            p.line(fx(x),top,fx(x),bottom,GRAY if x==0 else LIGHT,.6)
            p.txt(fx(x),bottom+9,f"{x:g}",8.5)
        p.line(left,bottom,right,bottom)
        p.line(fx(5.),top,fx(5.),bottom,ORANGE,.75,[3,2])
        p.txt((left+right)/2,bottom+24,"Supervised throughput change (%)",10)
        for j,(lab,n,v,lo,hi) in enumerate(rows):
            y=32+j*22.4
            color=BLUE if j==0 else INK
            p.txt(6,y,lab,9.1,"left",c=color,bold=j==0)
            p.txt(145,y,n,9.3,c=color)
            p.whisker(fx(lo),fx(hi),y,color)
            p.mark(fx(v),y,color,2.75,0 if j==0 else 3)
            p.txt(450,y,f"{v:+.1f}  [{lo:+.1f}, {hi:+.1f}]",9.4,c=color,bold=j==0)
    render("fig3_workloads",510,194,draw)


if __name__=="__main__":
    generate()
