"""Analytic expected number observed at each EOS, alongside actual GPU time."""
import numpy as np

from opd.analysis import read
from opd.coverage import profile
from .style import render,BLUE,GREEN,ORANGE,INK,LIGHT,GRAY,PURPLE,ticks

STYLES=(("unit","Max. coverage",BLUE,0,None),
        ("robust","Risk-constrained",GREEN,1,[4,2]),
        ("adjacent","Adjacent caps",ORANGE,2,[1.7,1.6]))
SPEED=STYLES+(("power","Power law",INK,3,None),("unitmean","Same caps, plain",PURPLE,1,None),
              ("cover32","32-token grid",GRAY,0,None),("transport","Pilot only",INK,2,None))


def generate(output=render):
    seq=np.arange(257)
    base=profile(read("next/transport.json")["power"])
    records=read("next/token_plans.json")
    speed=read("next/summary.json")["paired"]["pairs_unit"]
    val={"robust":profile(read("next/minimax.json")["robust"])}
    for name in ("unit","adjacent"):
        val[name]=sum(r["p"]*np.minimum(seq,r["cut"]) for r in records[name])
    assert min(val["unit"]-val["robust"])>-1.e-6
    assert min(val["adjacent"]-val["unit"])>-1.e-6
    cases=[0.,5.]
    for k,_,_,_,_ in SPEED:
        assert speed[k]["pairs"]==64 and speed[k]["seeds"]==8
        cases.extend(speed[k]["ci95_pct"])
    xt=ticks(min(cases),max(cases),5)

    def draw(p):
        a,b,c,d=34,222,18,158
        p.txt(5,7,"(a)",10,"left",bold=True)
        p.txt(245,7,"(b)",10,"left",bold=True)
        fx=lambda length:a+(length-1)/255*(b-a)
        fy=lambda delta:d-delta*(d-c)/43
        for y in (0,10,20,30,40):
            if y>=30:
                p.line(a,fy(y),a+5,fy(y),LIGHT,.5)
            p.line(132 if y>=30 else a,fy(y),b,fy(y),LIGHT,.5)
            p.txt(a-5,fy(y),str(y),9,"right")
        for x in (1,64,128,192,256):
            p.line(fx(x),d,fx(x),d+2)
            p.txt(fx(x),d+10,x,9)
        p.txt((a+b)/2,d+24,"Natural response length (tokens)",10)
        p.txt(8,(c+d)/2,"Extra tokens vs. power law",10,angle=-90)
        p.line(a,d,b,d)
        p.line(a,c,a,d)
        for i,(name,lab,col,shape,dash) in reversed(list(enumerate(STYLES))):
            v=val[name]-base
            # Show exact piecewise-linear segments where the slope can change.
            breaks=[1]+[j+1 for j,m in enumerate(np.diff(v,2)) if abs(m)>1.e-7]+[256]
            for x,y in zip(breaks,breaks[1:]):
                p.line(fx(x),fy(v[x]),fx(y),fy(v[y]),col,1.32 if i==0 else 1.,dash)
            peak=int(np.argmax(v))
            p.mark(fx(peak),fy(v[peak]),col,2.3,shape)
            ly=33+13*i
            p.line(42,ly,61,ly,col,1.15,dash)
            p.mark(51.5,ly,col,2.,shape)
            p.txt(65,ly,lab,9,"left",c=col,bold=i==0)
        lo,hi=335,466
        tx=lambda v:lo+3+(hi-lo-6)*(v-xt[0])/(xt[-1]-xt[0])
        for x in xt:
            p.line(tx(x),c,tx(x),d,GRAY if x==0 else LIGHT,.6)
            p.txt(tx(x),d+10,f"{x:g}",9)
        p.line(lo,d,hi,d)
        p.line(tx(5),c,tx(5),d,ORANGE,.8,[3,2])
        p.txt((lo+hi)/2,d+24,"Throughput change (%)",10)
        for i,(name,label,color,shape,_) in enumerate(SPEED):
            y=28+19.75*i
            z=speed[name]
            p.txt(lo-6,y,label,9,"right",bold=name=="unit")
            p.whisker(*(tx(t) for t in z["ci95_pct"]),y,color)
            p.mark(tx(z["gain_pct"]),y,color,2.65,shape)
            p.txt(488,y,f"{z['gain_pct']:+.1f}",9.2,c=color,bold=name=="unit")
    output("fig6_coverage",510,195,draw)


if __name__=="__main__":
    generate()
