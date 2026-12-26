"""Training trajectory summaries with a matched late-token comparison."""
from opd.analysis import read
from .style import render,INK,BLUE,ORANGE,GREEN,LIGHT,GRAY,TITLES,ticks


def generate():
    panel=read("next/summary.json")["panels"]["controlled"]
    series=[("full",INK,None),("power",ORANGE,[4,2]),("exact_160",BLUE,[6,1,1,1]),
            ("transport",GREEN,[1.5,1.5])]
    assert len(panel["seeds"])==3
    values={}
    for m,c,d in series:
        r=panel["arms"][m]
        assert [e["step"] for e in r["evaluations"]]==[25,50,75,100]
        values[m]=[(0.,panel["initial"]["kl"],0.,0.)]+[
            (e["train_seconds"]["mean"],e["kl"]["mean"],e["step"],e["tail_kl"]["delta"]*1000.)
            for e in r["evaluations"]]
    def draw(p):
        for j,(m,c,d) in enumerate(series):
            x=[43,139,252,379][j]
            p.line(x,9,x+19,9,c,1.25,d)
            p.mark(x+9.5,9,c,2.45,j)
            p.txt(x+25,9,TITLES[m],9.5,"left")
        for panel_ix,(xname,yname) in enumerate([
            ("Training time (s)","Fresh rollout KL (nats)"),
            ("Completed updates","Tail KL gap (0.001 nats)")]):
            x0,y0,x1,y1=47+255*panel_ix,26,243+255*panel_ix,155
            i=panel_ix*2
            xs=[v[i] for pts in values.values() for v in pts]
            ys=[v[i+1] for pts in values.values() for v in pts]
            xt=ticks(0.,max(xs),5) if i==0 else [0,25,50,75,100]
            yt=ticks(min(ys),max(ys),5)
            fx=lambda v:x0+4+(x1-x0-8)*(v-xt[0])/(xt[-1]-xt[0])
            fy=lambda v:y1-3-(y1-y0-6)*(v-yt[0])/(yt[-1]-yt[0])
            for v in xt:
                p.txt(fx(v),y1+9,f"{v:.0f}",8.4)
                p.line(fx(v),y1,fx(v),y1+2,GRAY,.6)
            for v in yt:
                p.txt(x0-5,fy(v),f"{v:.2f}" if i==0 else f"{v:g}",8.4,"right")
                p.line(x0,fy(v),x1,fy(v),LIGHT,.55)
            p.line(x0,y1,x1,y1)
            p.line(x0,y1,x0,y0)
            p.txt((x0+x1)/2,y1+23,xname,10)
            p.txt(x0-36,(y0+y1)/2,yname,9.7,angle=-90)
            p.txt(x0-37,y0-1,["(a)","(b)"][panel_ix],10,bold=True)
            for j,(m,c,d) in enumerate(series):
                pts=[(fx(t[i]),fy(t[i+1])) for t in values[m]]
                for (a,b),(u,v) in zip(pts,pts[1:]):
                    p.line(a,b,u,v,c,1.15,d)
                for a,b in pts[1:]:
                    p.mark(a,b,c,2.3,j)
            p.mark(fx(0.),fy(values["full"][0][i+1]),INK,2.5,0)
    render("fig2_training",510,190,draw)


if __name__=="__main__":
    generate()
