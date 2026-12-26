"""Task-level prediction from prior full updates and paired measured costs."""
from opd.analysis import read
from .style import BLUE,ORANGE,GRAY,INK,LIGHT,render,ticks


def generate(output=render):
    study=read("next/summary.json")
    cases=study["cross_speed"]
    route=study["route"]
    keys=("gsm","math","code","large_teacher","large_student")
    labels=("GSM8K","MATH integers","MBPP+","14B teacher","4B student")
    assert set(cases)==set(keys)==set(route)
    rows=[(route[k],cases[k]["all"]["l2"]) for k in keys]
    for a,b in rows:
        assert b["pairs"]==48 and b["seeds"]==8
        assert a["observed"]==b["gain_pct"]
        assert a["candidate"]==(a["gain"]>=5.)

    def draw(p):
        for j in range(2):
            left=72+j*226
            right=left+201
            top=35
            bottom=174
            p.txt(left,11,("(a)","(b)")[j],10,bold=True)
            for i,s in enumerate((("Prior estimate","Measured"),("Fewer tokens","Less time"))[j]):
                p.mark(left+42+i*91,11,(ORANGE,BLUE)[i],2.7,1-i)
                p.txt(left+49+i*91,11,s,9.2,"left")
            values=([n for u,v in rows for n in (u["gain"],*v["ci95_pct"])] if j==0 else
                    [n for u,v in rows for n in (v["time_reduction_pct"],v["token_reduction_pct"])])
            tick=ticks(min([0.,*values]),max([5.,*values]),5)
            def axis(v):
                return left+6+(right-left-12)*(v-tick[0])/(tick[-1]-tick[0])
            for val in tick:
                p.line(axis(val),top,axis(val),bottom,GRAY if val==0 else LIGHT,.8 if val==0 else .5)
                p.txt(axis(val),bottom+9,f"{val:g}",8.9)
            if j==0:
                p.line(axis(5),top,axis(5),bottom,INK,.65,[2,2])
                p.txt(axis(5),top-6,"5%",8.4)
            for i,(u,v) in enumerate(rows):
                y=top+(i+.5)*(bottom-top)/len(rows)
                if j==0:
                    p.txt(left-5,y,labels[i],9.3,"right")
                    x1,x2=u["gain"],v["gain_pct"]
                    a,b=v["ci95_pct"]
                    p.whisker(axis(a),axis(b),y+4)
                else:
                    x1,x2=v["token_reduction_pct"],v["time_reduction_pct"]
                    p.line(axis(x1),y-4,axis(x2),y+4,GRAY,.7)
                p.mark(axis(x1),y-4,ORANGE,2.6,1)
                p.mark(axis(x2),y+4,BLUE,2.6)
            p.line(left,bottom,right,bottom)
            p.txt((left+right)/2,bottom+24,("Throughput change (%)","Reduction per update (%)")[j],9.7)
    output("fig9_routing",510,206,draw)


if __name__=="__main__":
    generate()
