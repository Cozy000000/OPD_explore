"""Worst-case guarantees at the same planned depth, and conditional GPU MSE."""
import numpy as np
from opd.analysis import read,interval,resamples
from .style import render,BLUE,ORANGE,GREEN,INK,GRAY,LIGHT,ticks


STYLES=(("spectral","Four blocks",INK,3),
        ("minimax","Minimax",ORANGE,2),
        ("robust","Risk-constrained",BLUE,0),
        ("transport","Pilot only",GREEN,1))


def generate():
    designs=read("next/minimax.json")
    plain=read("next/transport.json")["transport"]
    cap4=read("next/spectral.json")["spectral"]
    curve=read("next/minimax_curve.json")
    assert len(curve)==16
    assert max(x["gap"] for x in curve)<3.e-5
    pairs=[(r["cap"],r["fit_mse"]) for r in curve]
    pts={m:(p["worst"],p["fit"]["mse"]) for m,p in designs.items()}
    pts["spectral"]=cap4["rho"],cap4["fit"]["mse"]
    pts["transport"]=read("next/minimax_checks.json")["pilot_worst"],plain["fit"]["mse"]
    assert abs(pts["robust"][0]-pts["spectral"][0])<1.e-5
    raw=read("next/conditional_guard.json")
    assert len(raw)==18 and len({r["seed"] for r in raw})==6
    indices=resamples([r["seed"] for r in raw])
    right={}
    for m,name,c,s in STYLES:
        v=np.asarray([r["methods"][m]["relative_mse"] for r in raw])
        right[m]=(float(v.mean()),*interval(v[indices].mean(1)))
    xt=ticks(0.,max(v[2] for v in right.values())*1.03,5)

    def draw(p):
        a,b,c,d=38,222,15,149
        fx=lambda x:a+(x-.50)/.38*(b-a)
        fy=lambda y:d-(y-.06)/.20*(d-c)
        p.txt(6,7,"(a)",10,"left",bold=True)
        p.txt(252,7,"(b)",10,"left",bold=True)
        for x in (.50,.60,.70,.80):
            p.line(fx(x),d,fx(x),d+2)
            p.txt(fx(x),d+9,f"{x:.2f}",8.9)
        for y in (.08,.12,.16,.20,.24):
            p.line(a,fy(y),b,fy(y),LIGHT,.5)
            p.txt(a-5,fy(y),f"{y:.2f}",8.9,"right")
        p.line(a,c,a,d)
        p.line(a,d,b,d)
        p.txt((a+b)/2,d+23,"Worst-case variance ratio",10)
        p.txt(7,(c+d)/2,"Pilot relative gradient MSE",10,angle=-90)
        p.line(fx(cap4["rho"]),fy(.104),fx(cap4["rho"]),fy(.234),GRAY,.75,[2,2])
        for (x,y),(xx,yy) in zip(pairs,pairs[1:]):
            p.line(fx(x),fy(y),fx(xx),fy(yy),BLUE,1.1)
        for x,y in pairs:
            p.mark(fx(x),fy(y),BLUE,1.35)
        offsets={"spectral":(7,4,"left"),"minimax":(7,-2,"left"),
                 "robust":(8,-18,"left"),"transport":(0,-11,"right")}
        for m,name,color,marker in STYLES:
            x,y=pts[m]
            dx,dy,align=offsets[m]
            p.mark(fx(x),fy(y),color,2.9,marker)
            p.txt(fx(x)+dx,fy(y)+dy,name,9.0,align,c=color,bold=m=="robust")
        lo,hi=329,469
        tx=lambda v:lo+2+(hi-lo-4)*(v-xt[0])/(xt[-1]-xt[0])
        for x in xt:
            p.line(tx(x),c,tx(x),d,LIGHT,.55)
            p.txt(tx(x),d+9,f"{x:.2f}",8.5)
        p.line(lo,d,hi,d)
        p.txt((lo+hi)/2,d+23,"GPU relative gradient MSE",10)
        for i,(m,name,color,marker) in enumerate(STYLES):
            y=32+i*33
            v,l,h=right[m]
            p.txt(lo-6,y,name,9.3,"right",bold=m=="robust")
            p.whisker(tx(l),tx(h),y,color)
            p.mark(tx(v),y,color,2.8,marker)
            p.txt(491,y,f"{v:.3f}",9.3,c=color,bold=m=="robust")
    render("fig5_frontier",510,185,draw)


if __name__=="__main__":
    generate()
