"""Render a self-contained, selectable-text research draft and its editable source.

The host has Cairo but no TeX installation. The same paragraphs, tables and
plot callbacks feed the PDF and the Markdown export. All layout checks occur
on vector geometry before a file is committed to the result directory.
"""
import ctypes as ct
from dataclasses import dataclass,field
import math
import re

from . import style as c
from opd import runtime

W,H=612,792
LEFT=54
WIDTH=W-LEFT*2
TOP=62
STOP=730
SANS=b"Liberation Sans"
SERIF=b"Liberation Serif"
MATH=b"DejaVu Serif"
_make=c._fn("font_options_create",c.P)
_free=c._fn("font_options_destroy",None,c.P)
_hint=c._fn("font_options_set_hint_metrics",None,c.P,c.I)
_set=c._fn("set_font_options",None,c.P,c.P)
_getopt=c._fn("get_font_options",None,c.P,c.P)


def configure(ctx):
    options=_make()
    _getopt(ctx,options)
    _hint(options,1)
    _set(ctx,options)
    _free(options)


@dataclass
class Page:
    label:str
    items:list=field(default_factory=list)
    running:str="Shared rollout budgets for full-vocabulary distillation"

    def title(self,*lines):
        self.items.append(("title",lines))

    def h(self,text):
        self.items.append(("head",text))

    def p(self,text):
        self.items.append(("para",text))

    def eq(self,text):
        self.items.append(("eq",text))

    def table(self,tag,heading,headers,rows,note=""):
        assert all(len(x)==len(headers) for x in rows)
        self.items.append(("tab",(tag,heading,headers,rows,note)))

    def ref(self,label,what,url):
        self.items.append(("ref",(label,what,url)))

    def figure(self,gen,caption):
        def accept(name,w,h,draw):
            self.items.append(("fig",(name,w,h,draw,caption)))
        gen.generate(accept)


def escape_tex(t):
    mapping={"%":r"\%","&":r"\&","_":r"\_","#":r"\#","Δ":r"$\Delta$","−":"-",
             "≥":r"$\geq$","≤":r"$\leq$","→":r"$\rightarrow$","×":r"$\times$",
             "–":"--","—":"---","α":r"$\alpha$","θ":r"$\theta$","β":r"$\beta$",
             "±":r"$\pm$","μ":r"$\mu$"}
    mapping.update({s:"$_"+str(j)+"$" for j,s in enumerate("₀₁₂₃")})
    return "".join(mapping.get(x,x) for x in str(t))


def tex_table(tag,txt,names,rows,note):
    row=lambda a:" & ".join(escape_tex(s) for s in a)+r" \\"
    label=txt.split(". ",1)[-1]
    out=[r"\begin{table*}[t]",r"\centering",r"\small",r"\setlength{\tabcolsep}{4pt}",
         r"\caption{"+escape_tex(label+" "+note).strip()+"}",r"\label{tab:"+tag+"}",
         r"\begin{tabular}{l"+"r"*(len(names)-1)+"}",r"\toprule",row(names),r"\midrule"]
    out.extend([row(v) for v in rows])
    out.extend([r"\bottomrule",r"\end{tabular}",r"\end{table*}"])
    runtime.save_text("next/figures/TABLE_"+tag+".tex","\n".join(out)+"\n")


def as_md(pages):
    doc=[]
    for page in pages:
        if page.items[0][0]!="title":
            doc.append("## "+page.label)
        for tag,v in page.items:
            if tag=="title":
                doc.append("# "+" ".join(v))
            if tag=="head":
                doc.append("### "+v)
            if tag=="para":
                doc.append(v)
            if tag=="eq":
                doc.append("> "+v)
            if tag=="ref":
                n,txt,url=v
                doc.append(f"{n} [{txt}]({url})")
            if tag=="fig":
                name,_,__,___,caption=v
                doc.append(f"![{caption}](figures/{name}.png)\n\n{caption}")
            if tag=="tab":
                key,title,names,rows,note=v
                mdrow=lambda a:"| "+" | ".join(map(str,a))+" |"
                doc.append("**"+title+"**")
                doc.append("\n".join(mdrow(a) for a in (names,["---"]*len(names),*rows)))
                if note:
                    doc.append(note)
                tex_table(*v)
    return "\n\n".join(doc)+"\n"


# Advance and render subscripts and powers with the same glyph metrics.
_SCRIPTS=re.compile(r"\^\(((?:[^()]|\([^()]*\))*)\)|\^([A-Za-z])|(?<=[GdfPsBtXa∑xwCQyz])_(xy|ij|[ABTIj])\b")


def scripted(text):
    k=0
    for match in _SCRIPTS.finditer(text):
        if k<match.start():
            yield text[k:match.start()],0
        yield (match[1] or match[2] or match[3]),(-1 if match[3] else 1)
        k=match.end()
    if k<len(text):
        yield text[k:],0


class Typesetter:
    def __init__(self,ctx,factor,skip=False):
        self.ctx=ctx
        self.paper=c.Canvas(ctx,W,H)
        self.y=TOP
        self.f=factor
        self.skip=skip
        self.max_w=0.
        self.min_font=100.
        self.plots=[]
        self.lines=0
        configure(ctx)

    def face(self,name,size,bold):
        c.select(self.ctx,name,0,int(bold))
        self.current_size=size
        c.font(self.ctx,size)

    def measure(self,t):
        return self.glyphs(str(t))

    def glyphs(self,t,point=None):
        if "^" not in t and "_" not in t:
            return self.run(t,point)
        offset=0.
        for content,power in scripted(t):
            if power:
                c.font(self.ctx,self.current_size*.755)
            pos=None if point is None else (point[0]+offset,point[1]+self.current_size*{1:-.37,0:0.,-1:.2}[power])
            offset+=self.run(content,pos)
            if power:
                c.font(self.ctx,self.current_size)
        return offset

    def run(self,t,point):
        if point is not None:
            c.start(self.ctx,*point)
            c.write(self.ctx,t.encode("utf8"))
        e=(c.D*6)()
        c.extents(self.ctx,str(t).encode("utf8"),e)
        return max(e[4],e[0]+e[2])

    def text(self,x,y,t,color=c.INK,limit=None,align="left"):
        t=str(t)
        m=self.measure(t)
        if limit is not None and m>limit+.15:
            raise ArithmeticError(f"{t[:80]} takes {m:.2f} > {limit:.2f}")
        x=x-{"left":0.,"center":.5,"right":1.}[align]*m
        assert x>=LEFT-1.2 and x+m<=W-LEFT+1.2,(x,m,t)
        self.max_w=max(self.max_w,m)
        self.lines+=1
        if not self.skip:
            self.paper.color(color)
            self.glyphs(t,(x,y))


    def wrap(self,t,name=SERIF,size=11.35,bold=False,leading=14.25,
             space=7.,color=c.INK,indent=0.,maxwidth=WIDTH):
        self.min_font=min(self.min_font,size*self.f)
        self.face(name,size*self.f,bold)
        lines=[]
        for word in t.split():
            if lines and self.measure(lines[-1]+" "+word)<=maxwidth:
                lines[-1]+=" "+word
            else:
                lines.append(word)
        if len(lines)>1 and " " not in lines[-1]:
            a,sep,b=lines[-2].rpartition(" ")
            if sep and self.measure(b+" "+lines[-1])<=maxwidth:
                lines[-2]=a
                lines[-1]=b+" "+lines[-1]
        for z in lines:
            self.text(LEFT+indent,self.y+size*self.f,z,color,maxwidth)
            self.y+=leading*self.f
        self.y+=space*self.f

    def tab(self,item):
        key,title,names,rows,note=item
        self.y+=4*self.f
        self.wrap(title,SANS,10.2,True,12,5)
        font=10.15*self.f
        while True:
            self.face(SANS,font,True)
            widths=[max(self.measure(z) for z in values) for values in zip(names,*rows)]
            if sum(widths)+9*(len(names)-1)<=WIDTH-6:
                break
            font-=.15
            if font<8.35:
                raise ArithmeticError(f"table {key} too wide")
        self.min_font=min(self.min_font,font)
        gap=(WIDTH-6-sum(widths))/(len(widths)-1)
        self.paper.line(LEFT,self.y,W-LEFT,self.y,c.INK,.8)
        step=15.*self.f
        for i,row in enumerate((names,*rows)):
            self.face(SANS,font,i==0)
            x=LEFT+3
            for j,(size,value) in enumerate(zip(widths,row)):
                self.text(x+(size if j else 0.),self.y+step*.74,value,limit=size+.2,
                          align="right" if j else "left")
                x+=size+gap
            self.y+=step
            if not i:
                self.paper.line(LEFT,self.y,W-LEFT,self.y,c.GRAY,.48)
        self.paper.line(LEFT,self.y,W-LEFT,self.y,c.INK,.74)
        self.y+=4*self.f
        if note:
            self.wrap(note,size=9.65,leading=11.6,space=6)
        self.y+=6*self.f

    def page(self,p,i,n):
        c.rgb(self.ctx,1.,1.,1.,1.)
        c.paint(self.ctx)
        self.face(SANS,8.75,True)
        self.text(LEFT,35,"ON-POLICY DISTILLATION",c.BLUE)
        self.face(SANS,8.75,False)
        self.text(W-LEFT,35,"Research draft   /   Two A800s per run",c.GRAY,align="right")
        self.paper.line(LEFT,43,W-LEFT,43,c.LIGHT,.7)
        if i>1:
            self.wrap(p.label,SANS,17.5,True,23,9)
        for tag,item in p.items:
            if tag=="title":
                for line in item:
                    self.face(SANS,22.4*self.f,True)
                    self.text(LEFT,self.y+23*self.f,line,limit=WIDTH)
                    self.y+=26*self.f
                self.y+=11
            if tag=="head":
                self.y+=5*self.f
                self.wrap(item,SANS,12.2,True,15.5,3.8,c.BLUE)
            if tag=="para":
                self.wrap(item)
            if tag=="eq":
                self.face(MATH,10.65*self.f,False)
                self.text(W/2,self.y+12.*self.f,item,limit=WIDTH,align="center")
                self.y+=21*self.f
            if tag=="tab":
                self.tab(item)
            if tag=="ref":
                num,label,url=item
                self.face(SANS,9.5*self.f,True)
                self.text(LEFT,self.y+10.2*self.f,num,c.INK)
                self.wrap(label,SERIF,10.25,False,12.6,1.,indent=25,maxwidth=WIDTH-25)
                self.wrap(url,SANS,8.9,False,11.1,4.,color=c.BLUE,indent=25,maxwidth=WIDTH-25)
            if tag=="fig":
                name,w,h,draw,caption=item
                self.plots.append(name)
                zoom=min(WIDTH/w,WIDTH/w*self.f)
                self.y+=5.
                if not self.skip:
                    c.save(self.ctx)
                    c.translate(self.ctx,(W-w*zoom)/2,self.y)
                    c.scale(self.ctx,zoom,zoom)
                    draw(c.Canvas(self.ctx,w,h))
                    c.restore(self.ctx)
                self.y+=h*zoom+7.
                self.wrap(caption,size=10.15,leading=12.65,space=10.)
        self.paper.line(LEFT,746,W-LEFT,746,c.LIGHT,.7)
        self.face(SANS,8.7,False)
        self.text(LEFT,760,p.running,c.GRAY)
        self.text(W-LEFT,760,f"{i} / {n}",c.GRAY,align="right")
        assert c.status(self.ctx)==0
        return dict(page=i,items=len(p.items),lines=self.lines,end=self.y,scale=self.f,
                    figures=self.plots,widest=self.max_w,min_font=self.min_font)


def render(pages,*,name="paper",preview="p"):
    runtime.check_space()
    doc=as_md(pages)
    root=runtime.ROOT/"next"
    scratch=runtime.ROOT/"cache"/"article"
    scratch.mkdir(exist_ok=True,parents=True)
    traits=[]
    # Shape the text at the actual print width and reject any off-page item.
    for i,p in enumerate(pages,1):
        surface=c.image(0,1,1)
        ctx=c.context(surface)
        try:
            for f in (1.,.99,.98,.97,.96,.95,.94,.93,.92,.91,.90,.89,.88):
                try:
                    props=Typesetter(ctx,f,True).page(p,i,len(pages))
                except ArithmeticError:
                    if f==.88:
                        raise
                    continue
                if props["end"]<=STOP:
                    traits.append(props)
                    break
            else:
                raise ArithmeticError(f"Page {i} needs {props['end']-STOP:.1f} fewer points")
        finally:
            c.done(ctx)
            c.release(surface)
    path=root/f"{name}_draft.pdf"
    tmp=path.with_suffix(".tmp")
    pdf=c.pdf(str(tmp).encode(),W,H)
    ctx=c.context(pdf)
    proof=[]
    try:
        for i,(p,t) in enumerate(zip(pages,traits),1):
            result=Typesetter(ctx,t["scale"]).page(p,i,len(pages))
            assert result["end"]<=STOP+1.,result
            proof.append(result)
            c.show(ctx)
        c.end(pdf)
        assert c.sstatus(pdf)==0
    finally:
        c.done(ctx)
        c.release(pdf)
    raw=tmp.read_bytes()
    assert raw.startswith(b"%PDF-") and b"/Font" in raw and b"/Subtype /Image" not in raw
    assert len(re.findall(rb"/Type\s*/Page\b",raw))==len(pages)
    tmp.replace(path)
    for i,(p,t) in enumerate(zip(pages,traits),1):
        surface=c.image(0,math.ceil(1.45*W),math.ceil(1.45*H))
        ctx=c.context(surface)
        c.scale(ctx,1.45,1.45)
        try:
            r=Typesetter(ctx,t["scale"]).page(p,i,len(pages))
            assert abs(r["end"]-t["end"])<=.5
            assert c.png(surface,str(scratch/f"{preview}{i:02}.png").encode())==0
        finally:
            c.done(ctx)
            c.release(surface)
    runtime.save_text(f"next/{name}_draft.md",doc)
    runtime.save(f"next/{name}_layout.json",dict(pages=proof,vector=True,sha256=runtime.digest(path)))
    return proof
