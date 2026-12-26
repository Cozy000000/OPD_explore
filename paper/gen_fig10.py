"""Fixed source prefixes broken out by training range and trajectory source."""
from opd.analysis import read
from .style import BLUE,ORANGE,GRAY,LIGHT,render,ticks


def generate(output=render):
    rows=read("next/summary.json")["extension"]["groups"]
    sources=("initial","teacher")
    bands=(("early","1–160"),("tail","161–256"),("beyond","257–512"))
    def draw(p):
        for i,name in enumerate(("Initial student prefixes","Teacher prefixes")):
            x=148+i*151
            p.mark(x,9,(BLUE,ORANGE)[i],2.7,i)
            p.txt(x+7,9,name,9.6,"left")
        for j,t in enumerate(("gsm","math")):
            groups=[rows[t+"_"+a] for a in sources]
            left=65+224*j
            right=left+208
            top,bottom=36,167
            p.txt(left,24,("(a)","(b)")[j],10,bold=True)
            p.txt((left+right)/2,24,("GSM8K","MATH integer subset")[j],9.7,bold=True)
            allvals=[1000*k for g in groups for m,_ in bands for k in
                     [g["segments"][m]["delta"]["reverse_kl"],*g["segments"][m]["ci95"]["reverse_kl"]]]
            ticks_x=ticks(min([0.,*allvals]),max([0.,*allvals]))
            def axis(v):
                return left+6+(v-ticks_x[0])*(right-left-12)/(ticks_x[-1]-ticks_x[0])
            for v in ticks_x:
                p.line(axis(v),top,axis(v),bottom,GRAY if v==0 else LIGHT,.9 if v==0 else .5)
                p.txt(axis(v),bottom+8,f"{v:g}",8.7)
            p.line(left,bottom,right,bottom)
            for i,(name,tag) in enumerate(bands):
                y=top+(bottom-top)*(i+.5)/len(bands)
                if not j:
                    p.txt(left-8,y,tag,9.4,"right")
                if name=="beyond":
                    p.line(left,y-22,right,y-22,GRAY,.55,[2.2,2.2])
                for pos,g in enumerate(groups):
                    d=g["segments"][name]
                    assert len(d["per_seed"])==12
                    a,b=d["ci95"]["reverse_kl"]
                    col=(BLUE,ORANGE)[pos]
                    yy=y+(-6 if not pos else 6)
                    p.whisker(axis(1000*a),axis(1000*b),yy,col)
                    p.mark(axis(1000*d["delta"]["reverse_kl"]),yy,col,2.7,pos)
        p.txt(277,193,"Projected minus plain mean, reverse KL (0.001 nats)",9.7)
    output("fig10_extension",510,203,draw)


if __name__=="__main__":
    generate()
