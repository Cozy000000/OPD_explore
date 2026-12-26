"""Small dependency-free vector PDF backend, backed by the system Cairo library."""
import ctypes as ct
from pathlib import Path
import math

from opd import runtime
runtime.configure()
DIR=runtime.ROOT/"next"/"figures"
L=ct.CDLL("libcairo.so.2")
P=ct.c_void_p
I=ct.c_int
D=ct.c_double
S=ct.c_char_p


def _fn(name,out,*args):
    f=getattr(L,"cairo_"+name)
    f.argtypes=list(args)
    f.restype=out
    return f


pdf=_fn("pdf_surface_create",P,S,D,D)
image=_fn("image_surface_create",P,I,I,I)
png=_fn("surface_write_to_png",I,P,S)
context=_fn("create",P,P)
done=_fn("destroy",None,P)
end=_fn("surface_finish",None,P)
release=_fn("surface_destroy",None,P)
status=_fn("status",I,P)
sstatus=_fn("surface_status",I,P)
show=_fn("show_page",None,P)
translate=_fn("translate",None,P,D,D)
scale=_fn("scale",None,P,D,D)
rotate=_fn("rotate",None,P,D)
rgb=_fn("set_source_rgba",None,P,D,D,D,D)
select=_fn("select_font_face",None,P,S,I,I)
font=_fn("set_font_size",None,P,D)
extents=_fn("text_extents",None,P,S,ct.POINTER(D))
write=_fn("show_text",None,P,S)
start=_fn("move_to",None,P,D,D)
lineto=_fn("line_to",None,P,D,D)
stroke=_fn("stroke",None,P)
fill=_fn("fill",None,P)
pathclose=_fn("close_path",None,P)
paint=_fn("paint",None,P)
rect=_fn("rectangle",None,P,D,D,D,D)
arc=_fn("arc",None,P,D,D,D,D,D)
width=_fn("set_line_width",None,P,D)
dashes=_fn("set_dash",None,P,ct.POINTER(D),I,D)
save=_fn("save",None,P)
restore=_fn("restore",None,P)

INK="#1A2531"
GRAY="#647180"
LIGHT="#D3DADF"
BLUE="#006AA6"
ORANGE="#BB5200"
GREEN="#00765D"
PURPLE="#704783"
RED="#9F3E45"
COLORS=[INK,BLUE,ORANGE,GREEN,PURPLE,GRAY,RED]
TITLES={"full":"Full","exact_160":"Corrected 160","exact_128":"Corrected 128",
        "iid_128":"IID 128","selfnorm_160":"Self-normalized 160","fixed_160":"Fixed 160",
        "lagged_160":"Lagged 160","fitted":"Fitted grid","grid4":"Uniform grid",
        "power":"Power law","transport":"Allocation 178","matched":"Same law, plain mean",
        "lowvar":"Allocation 192","adaptive":"Adaptive 178","guarded":"Adaptive 192",
        "quick":"Allocation 168","spectral":"Fixed risk grid","grid2":"Uniform halves",
        "adam_160":"AdamW correction","cone_160":"Feasible moments",
        "minimax":"Minimax","robust":"Risk-constrained",
        "unit":"Max. coverage","adjacent":"Adjacent caps",
        "unitmean":"Same caps, plain mean","cover32":"32-token grid"}


def ticks(lo,hi,n=5):
    if hi<=lo:
        raise ValueError("Degenerate axis")
    step=(hi-lo)/n
    power=10.**math.floor(math.log10(step))
    unit=next(q for q in (1.,1.5,2.,2.5,3.,4.,5.,6.,8.,10.) if q>=step/power)*power
    return [i*unit for i in range(math.floor(lo/unit),math.ceil(hi/unit)+1)]


class Canvas:
    def __init__(self,ctx,w,h):
        self.c=ctx
        self.w,self.h=w,h

    def color(self,c,alpha=1):
        rgb(self.c,*[int(c[i:i+2],16)/255 for i in (1,3,5)],alpha)

    def line(self,x,y,u,v,c=INK,lw=.7,dash=None):
        self.color(c)
        width(self.c,lw)
        a=(D*len(dash))(*dash) if dash else None
        dashes(self.c,a,len(dash) if dash else 0,0.)
        start(self.c,x,y)
        lineto(self.c,u,v)
        stroke(self.c)
        if dash:
            dashes(self.c,None,0,0.)

    def txt(self,x,y,s,size=9,align="center",c=INK,bold=False,angle=0):
        ctx=self.c
        save(ctx)
        self.color(c)
        select(ctx,b"Liberation Serif",0,int(bold))
        font(ctx,size)
        data=str(s).encode("utf8")
        e=(D*6)()
        extents(ctx,data,e)
        shift={"left":0,"right":1,"center":.5}[align]
        translate(ctx,x,y)
        if angle:
            rotate(ctx,angle*math.pi/180.)
        start(ctx,-e[0]-shift*e[2],size*.33)
        write(ctx,data)
        restore(ctx)

    def mark(self,x,y,c=BLUE,r=2.8,shape=0):
        self.color(c)
        if shape==0:
            arc(self.c,x,y,r,0,2*math.pi)
        elif shape==1:
            rect(self.c,x-r,y-r,2*r,2*r)
        else:
            sides=3 if shape==2 else 4
            for i in range(sides):
                ang=math.pi*(2*i/sides-.5)
                (start if i==0 else lineto)(self.c,x+1.35*r*math.cos(ang),y+1.35*r*math.sin(ang))
            pathclose(self.c)
        fill(self.c)

    def whisker(self,x1,x2,y,c=BLUE):
        self.line(x1,y,x2,y,c,1.)
        for xi in (x1,x2):
            self.line(xi,y-2,xi,y+2,c,.9)


def render(name,w,h,draw):
    runtime.check_space()
    DIR.mkdir(parents=True,exist_ok=True)
    for fmt in ("pdf","png"):
        filename=DIR/(name+"."+fmt)
        tmp=filename.with_suffix(".tmp")
        factor=300/72.
        surf=(pdf(str(tmp).encode(),w,h) if fmt=="pdf" else
              image(0,math.ceil(w*factor),math.ceil(h*factor)))
        ctx=context(surf)
        if fmt=="png":
            scale(ctx,factor,factor)
        try:
            rgb(ctx,1.,1.,1.,1.)
            paint(ctx)
            draw(Canvas(ctx,w,h))
            if fmt=="pdf":
                show(ctx)
            else:
                assert png(surf,str(tmp).encode())==0
            assert status(ctx)==0
            end(surf)
            assert sstatus(surf)==0
        finally:
            done(ctx)
            release(surf)
        assert tmp.stat().st_size>1000
        if fmt=="pdf":
            raw=tmp.read_bytes()
            assert b"/Font" in raw and b"/Subtype /Image" not in raw
        tmp.replace(filename)
        print("Rendered",filename,flush=True)
