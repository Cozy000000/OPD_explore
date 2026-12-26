"""Communication in real coordinates, normalized to the teacher-state route."""
import math

from opd.analysis import read
from .style import render,BLUE,ORANGE,GREEN,GRAY,LIGHT,INK


def generate(output=render):
    spec=read("next/headprobe_protocol.json")
    exact=read("next/head_theory.json")
    d,t,m=spec["d"],spec["teacher"],spec["vocab"]-1
    lo,hi=min(spec["sizes"]),2*max(spec["sizes"])
    assert m>=5*d and m>=3*t and d>=2
    ticks=[2**i for i in range(int(math.log2(lo)),int(math.log2(hi))+1)]
    assert min(ticks)==lo and max(ticks)==hi

    def fraction(n,r):
        k,b=min(n,d),min(n,r)
        v=2*n*d+b*(m-d)+r*(k-b)
        return min(v,n*t)/(n*t)

    tracks=[]
    for j,(rank,col) in enumerate(zip(spec["ranks"],(BLUE,ORANGE,GREEN),strict=True)):
        records=[r for r in exact["qwen"] if r["r"]==rank]
        boundary=records[0]["first_saving"]
        assert fraction(boundary-1,rank)==1 and fraction(boundary,rank)<1
        assert all(fraction(r["n"],rank)==r["both"]/r["hidden"] for r in records)
        ns=sorted({round(lo*(hi/lo)**(i/500)) for i in range(501)}|{boundary-1,boundary,*ticks})
        tracks.append(([(n,fraction(n,rank)) for n in ns],boundary,rank,col,j))
    floor=fraction(lo,0)
    assert all(fraction(n,d)==1. and fraction(n,0)==floor for n in ticks)
    assert floor==.5

    def draw(p):
        left,right=45.,425.
        top,bot=27.,157.
        fx=lambda n:left+(right-left)*math.log(n/lo)/math.log(hi/lo)
        fy=lambda ratio:bot-(bot-top)*(ratio-floor)/(1.-floor)
        for i in range(5,11):
            y=fy(i/10.)
            p.line(left,y,right,y,INK if i in (5,10) else LIGHT,1. if i in (5,10) else .45)
            p.txt(left-6,y,str(i*10),9.2,"right")
        p.line(left,top,left,bot)
        for n in ticks:
            x=fx(n)
            p.line(x,bot,x,bot+3)
            p.txt(x,bot+11,f"{n:,}",9.2)
        p.txt(9.,(top+bot)/2,"Teacher-state traffic (%)",9.7,angle=-90)
        p.txt((left+right)/2,184,"Supervised positions per batch  (log scale)",10.)
        p.txt(right+6,top,"Dense head",9.6,"left")
        p.txt(right+6,bot+2.8,"Frozen head",9.6,"left")
        for seq,boundary,rank,col,shape in tracks:
            # Before the first saving all curves coincide with the dense-head line.
            visible=[(fx(n),fy(v)) for n,v in seq if n>=boundary-1]
            for i,((x,y),(u,v)) in enumerate(zip(visible,visible[1:])):
                p.line(x,y,u,v,col,1.35)
            for n in ticks:
                if n>=boundary:
                    p.mark(fx(n),fy(fraction(n,rank)),col,2.6,shape)
            x=fx(boundary)
            p.line(x,top-3,x,top-8,GRAY,.65)
            p.mark(x,top,col,2.5,shape)
            p.txt(x,top-15,f"{boundary:,}",9.9,c=INK,bold=True)
            y=fy(fraction(hi,rank))
            dy=-5.5 if shape==0 else 0.
            p.txt(right+6,y+dy,"Rank "+str(rank),9.7,"left",c=col,bold=True)
    output("fig12_head",495,194,draw)


if __name__=="__main__":
    generate()
