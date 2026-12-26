"""Matched speedup and conditional mean error. Each panel has its own experiment."""
from opd.online_stats import read,paired,conditional
from .style import render,BLUE,ORANGE,GRAY,INK,LIGHT,GREEN,TITLES


def generate():
    speed=paired(read("next/paired_fast.json"))
    errors=conditional(read("next/conditional.json"))
    assert len(read("next/conditional.json"))==6
    assert all(s["pairs"]==48 for s in speed.values())
    def draw(p):
        # Left panel uses paired relative throughput, with a visible zero.
        fx=lambda x:90+(x+12)*4.45
        for x in (-10,-5,0,5,10,15,20):
            p.line(fx(x),20,fx(x),113,ORANGE if x==5 else GRAY if x==0 else LIGHT,
                   .8 if x==5 else .55,[3,2] if x==5 else None)
            p.txt(fx(x),121,str(x),8,c=ORANGE if x==5 else INK,bold=x==5)
        p.line(fx(-12),113,fx(22),113)
        p.txt(166,138,"Supervised throughput change (%)",10)
        p.txt(9,8,"(a)",10,"left",bold=True)
        p.txt(59,8,"95% paired intervals",9,"left")
        for j,(k,c) in enumerate([("iid_128",GRAY),("exact_128",GREEN),("exact_160",BLUE)]):
            r=speed[k]
            v=r['gain_pct']
            low,high=r['ci95_pct']
            y=34+31*j
            p.txt(81,y,TITLES[k],9.3,"right")
            p.whisker(fx(low),fx(high),y,c)
            p.mark(fx(v),y,c,2.9,j)
            p.txt(fx(v),y-9,f"{v:+.1f}",8.6,c=c,bold=True)
        hx=lambda x:339+4.95*x
        p.txt(258,8,"(b)",10,"left",bold=True)
        for j,cut in enumerate(("128","160")):
            c=(GREEN,BLUE)[j]
            p.mark(329+j*75,8,c,2.4,j+1)
            p.txt(336+j*75,8,cut+" tokens",9,"left")
        for x in range(0,31,5):
            p.line(hx(x),20,hx(x),113,LIGHT,.55)
            p.txt(hx(x),121,str(x),8)
        p.line(hx(0),113,hx(31),113)
        p.txt(412,138,"Conditional LoRA mean error (%)",10)
        for j,(k,lab) in enumerate([("fixed","Fixed"),("self_normalized","Self-normalized"),
                                     ("mean_lora","Corrected")]):
            y=34+31*j
            p.txt(331,y,lab,9.2,"right")
            for i,cut in enumerate(("128","160")):
                val=100*errors[cut][k]["avg_rel"]
                c=(GREEN,BLUE)[i]
                yy=y-5+10*i
                p.line(hx(0),yy,hx(val),yy,c,.95)
                p.mark(hx(val),yy,c,2.3,i+1)
                p.txt(hx(val)+6,yy,f"{val:.2f}",8.3,"left",c)
    render("fig1_estimation",510,150,draw)


if __name__=="__main__":
    generate()
