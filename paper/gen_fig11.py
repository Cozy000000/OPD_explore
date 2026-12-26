"""Exact paired vs sampled end-to-end throughput on six 100-update trajectories per task."""
from opd.analysis import read
from .style import render,BLUE,ORANGE,GRAY,LIGHT,ticks


def generate(output=render):
    data=read("next/summary.json")["decoder_confirmation"]
    assert data["complete"]
    d=data["tasks"]
    labels=(("gsm","GSM8K",BLUE),("math","MATH integer subset",ORANGE))
    axes=(("full","Fast / original"),("short","Short / fast"),("joint","Short / original"))
    points={}
    values=[0.,5.]
    for key,_,_ in labels:
        b=d[key]
        assert b["identical"]==b["pairs"]==600
        a=b["arms"]
        for lab,u,w in (("full","flash","ordered"),("short","ordered","projected"),("joint","flash","projected")):
            items=[100.*(y*t/(x*v)-1.) for (x,t),(y,v) in zip(a[u]["seed_totals"],a[w]["seed_totals"])]
            assert len(items)==6
            points[key,lab]=items
            values.extend(items)
            values.extend(b[lab]["ci95_pct"])
    ends=ticks(min(values),max(values),7)
    def draw(p):
        for i,(_,lab,c) in enumerate(labels):
            p.mark(134+81*i,8,c,2.5,i)
            p.txt(141+81*i,8,lab,9.5,"left")
        p.mark(328,8,GRAY,1.45,0)
        p.txt(334,8,"Seed",9.5,"left")
        p.whisker(371,391,8,GRAY)
        p.mark(381,8,GRAY,2.55,0)
        p.txt(397,8,"Pooled, 95% interval",9.5,"left")
        left,right=90,494
        top,bot=19,142
        fx=lambda x:left+5+(right-left-10)*(x-ends[0])/(ends[-1]-ends[0])
        for v in ends:
            p.line(fx(v),top,fx(v),bot,GRAY if v==0 else LIGHT,.85 if v==0 else .5)
            p.txt(fx(v),bot+9,f"{v:g}",9.)
        p.line(fx(5.),top,fx(5.),bot,GRAY,.8,[3.,2.])
        p.line(left,bot,right,bot)
        for i,(measure,label) in enumerate(axes):
            y=top+20.+i*41.
            p.txt(left-8,y,label,9.9,"right")
            if i:
                p.line(left,y-20.5,right,y-20.5,LIGHT,.5)
            for j,(k,_,color) in enumerate(labels):
                cy=y-8.7+17.4*j
                for n,x in enumerate(points[k,measure]):
                    p.mark(fx(x),cy-3.3+(n%3-1)*1.85,color,1.23,j)
                z=d[k][measure]
                p.whisker(*map(fx,z["ci95_pct"]),cy+3.15,color)
                p.mark(fx(z["gain_pct"]),cy+3.15,color,2.45,j)
        p.txt((left+right)/2,167,"Change in observed training tokens per second (%)",10.)
    output("fig11_direct",510,176,draw)


if __name__=="__main__":
    generate()
