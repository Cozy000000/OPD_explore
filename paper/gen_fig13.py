"""Matched split-model training with the same responses and a trainable head."""
from .style import render,BLUE,ORANGE,GRAY,LIGHT,INK,ticks
from opd.analysis import read


def generate(output=render):
    d=read("next/stream/summary.json")
    topics=[(0,"Combined","Full local"),
            (1,"Earlier release","Delayed remote"),
            (4,"Move loss","Stream local"),
            (5,"Select cuts","Regular remote")]
    colors=(("gsm","GSM8K",BLUE),("math","MATH integers",ORANGE))
    vals=[0.]
    for k,_,_ in colors:
        a=d["tasks"][k]
        assert a["checks"]["paired"]==a["steps"]==144
        for i,_,__ in topics:
            x=a["comparisons"][i]
            assert len(x["by_seed"])==6 and x["candidate"]=="stream_remote"
            vals.extend(x["ci"]+x["by_seed"]+[x["gain"]])
    axis=ticks(min(vals),max(vals),6)

    def draw(p):
        left,right,top,height=158.,440.,42.,42.
        bottom=top+4*height
        f=lambda x:left+6+(right-left-12)*(x-axis[0])/(axis[-1]-axis[0])
        for x,shape,(_,label,col) in zip((60.,129.),(0,1),colors):
            p.mark(x,8,col,2.4,shape)
            p.txt(x+6,8,label,9.6,"left")
        p.mark(236,8,GRAY,1.4,0)
        p.txt(242,8,"One training seed",9.4,"left")
        p.whisker(349,369,8,GRAY)
        p.mark(359,8,GRAY,2.45,0)
        p.txt(375,8,"Pooled, 95% interval",9.4,"left")
        p.line(0,19,507,19,INK,.75)
        for x,t in ((1.,"Change"),(80.,"Reference"),((left+right)/2,"Training throughput (%)"),(476.,"Bytes (%)")):
            p.txt(x,30,t,9.7,"left" if x<left else "center",bold=True)
        p.line(0,top,507,top,GRAY,.55)
        for n in axis:
            p.line(f(n),top,f(n),bottom,GRAY if n==0 else LIGHT,.84 if n==0 else .45)
            p.txt(f(n),bottom+10,f"{n:g}",9.1)
        for j,(idx,question,ref) in enumerate(topics):
            y=top+(j+.5)*height
            if j:
                p.line(0,y-height/2,507,y-height/2,LIGHT,.55)
            p.txt(1.,y,question,9.6,"left")
            p.txt(80.,y,ref,9.35,"left")
            for h,(k,_,col) in enumerate(colors):
                u=d["tasks"][k]["comparisons"][idx]
                cy=y+(h-.5)*17.6
                for a,val in enumerate(u["by_seed"]):
                    p.mark(f(val),cy-3.7+(a%3-1)*1.93,col,1.28,h)
                p.whisker(f(u["ci"][0]),f(u["ci"][1]),cy+3.2,col)
                p.mark(f(u["gain"]),cy+3.2,col,2.5,h)
                z=u["byte_change"]
                label=(f"{z:+.2f}" if abs(z)>=.005 else "0" if z==0 else f"{z:+.4f}")
                p.mark(454,cy,col,2.,h)
                p.txt(500,cy,label,9.8,"right")
        p.line(0,bottom,507,bottom,INK,.7)
    output("fig13_overlap",508.,229.,draw)


if __name__=="__main__":
    generate()
