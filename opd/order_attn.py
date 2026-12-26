"""Candidate for a shape-specific two-query decode on A800.

Explicit operation order is a *hypothesis*, tested against a pinned PyTorch
binary. Only live outputs are comparable. The three phases make arithmetic
differences diagnosable, including masked final tiles and denominator order.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _qk(Q,K,POS,COL,LIVE,S,T:tl.constexpr,P:tl.constexpr,F:tl.constexpr):
    bh=tl.program_id(0)
    tile=tl.program_id(1)
    last=tl.load(COL).to(tl.int32)
    length=tl.load(POS+bh//8).to(tl.int32)+1
    if (tile*F<length) & tl.load(LIVE+bh//8):
        n=tile*F+tl.arange(0,F)
        j=tl.arange(0,128)
        a=tl.arange(0,16)
        q=tl.load(Q+bh*256+(a[:,None]%2)*128+j[None,:])
        k=tl.load(K+bh*T*128+(last+1-length+n[:,None])*128+j[None,:],
                  mask=n[:,None]<length,other=0.)
        dots=tl.dot(q,tl.trans(k))
        dst=bh*2*P+a[:,None]*P+n[None,:]
        tl.store(S+dst,tl.where(n[None,:]<length,dots,-float("inf")),a[:,None]<2)


@triton.jit
def _order8(a):
    b0,b1=tl.split(tl.reshape(a,(2,4,4,2)))
    d0,d2=tl.split(tl.reshape(b0,(2,4,2,2)))
    d1,d3=tl.split(tl.reshape(b1,(2,4,2,2)))
    v0,v4=tl.split(d0)
    v1,v5=tl.split(d1)
    v2,v6=tl.split(d2)
    v3,v7=tl.split(d3)
    return v0,v1,v2,v3,v4,v5,v6,v7


@triton.jit
def _sum4(z,MODE:tl.constexpr):
    ev,od=tl.split(tl.reshape(z,(2,2,2)))
    a,c=tl.split(ev)
    b,d=tl.split(od)
    if MODE==0:
        return (a+c)+(b+d)
    if MODE==1:
        return (a+b)+(c+d)
    return (a+d)+(b+c)


@triton.jit
def _normalizer(S,POS,LIVE,PBF,RESCALE,P:tl.constexpr,
                FUSED:tl.constexpr,ORDER:tl.constexpr,SUM_FMA:tl.constexpr,
                INVERSE:tl.constexpr,SCALE:tl.constexpr):
    bh=tl.program_id(0)
    row=tl.arange(0,2)
    off=(2*bh+row)*P
    loc=(2*bh+row)*(P//64+1)
    last=tl.load(POS+bh//8).to(tl.int32)//64
    if tl.load(LIVE+bh//8):
        m=tl.full([2],-float("inf"),tl.float32)
        z=tl.zeros((2,4),tl.float32)
        for it in range(0,last+1):
            tile=last-it
            g=off[:,None]+tile*64+tl.arange(0,64)[None,:]
            scores=tl.load(S+g)
            peak=tl.maximum(m,tl.max(scores,1))
            scale=tl.exp2((m-peak)*SCALE)
            if FUSED==0:
                u=tl.fma(scores,SCALE,-(peak[:,None]*SCALE))
            elif FUSED==1:
                u=(scores-peak[:,None])*SCALE
            elif FUSED==2:
                u=scores*SCALE-peak[:,None]*SCALE
            else:
                u=tl.fma(-peak[:,None],SCALE,scores*SCALE)
            v=tl.exp2(u)
            tl.store(PBF+g,v)
            tl.store(RESCALE+loc+tile,scale)
            left,right=tl.split(tl.permute(tl.reshape(v,(2,8,4,2)),(0,2,1,3)))
            first=_order8(left)
            second=_order8(right)
            if SUM_FMA:
                z=tl.fma(z,scale[:,None],first[0])
            else:
                z=z*scale[:,None]+first[0]
            z=z+second[0]
            for j in tl.static_range(1,8):
                z=(z+first[j])+second[j]
            m=peak
        denom=_sum4(z,ORDER)
        if INVERSE==0:
            inv=1./denom
        elif INVERSE==1:
            inv=tl.div_rn(tl.full([2],1.,tl.float32),denom)
        else:
            inv=tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;",constraints="=f,f",
                        args=[denom],dtype=tl.float32,is_pure=True,pack=1)
        tl.store(RESCALE+loc+P//64,inv)


@triton.jit
def _pv(PBF,SCALE,V,POS,COL,LIVE,Y,T:tl.constexpr,P:tl.constexpr,D:tl.constexpr):
    bh=tl.program_id(0)
    dim=tl.program_id(1)*D+tl.arange(0,D)
    if tl.load(LIVE+bh//8):
        row=tl.arange(0,16)
        head=bh*2+row%2
        last=tl.load(COL).to(tl.int32)
        length=tl.load(POS+bh//8).to(tl.int32)+1
        start=bh*T+last+1-length
        end=(length-1)//64
        acc=tl.zeros((16,D),tl.float32)
        a=head*(P//64+1)
        for it in range(0,end+1):
            tile=end-it
            n=tile*64+tl.arange(0,64)
            v=tl.load(V+(start+n[:,None])*128+dim[None,:],n[:,None]<length,other=0.)
            p=tl.load(PBF+head[:,None]*P+n[None,:])
            alpha=tl.load(SCALE+a+tile)
            acc=tl.dot(p,v,acc*alpha[:,None])
        inv=tl.load(SCALE+a+P//64)
        tl.store(Y+bh*256+row[:,None]*128+dim[None,:],acc*inv[:,None],row[:,None]<2)
    else:
        for q in tl.static_range(2):
            tl.store(Y+bh*256+q*128+dim,0.)


BASE=dict(fused=0,order=0,sum_fma=False,inverse=0,scale=0.12751743082459854)
DEFAULT=dict(f=64,qw=2,d=32,vw=1,stages=3)


def scratch(q,k):
    b=len(q)
    cap=triton.cdiv(k.shape[2],128)*128
    assert q.shape==(b,8,2,128) and q.is_contiguous() and k.is_contiguous()
    assert q.dtype==k.dtype==torch.bfloat16
    f=q.new_empty((b*16,cap),dtype=torch.float32)
    return f,torch.empty_like(f,dtype=q.dtype),f.new_empty((b*16,cap//64+1)),torch.empty_like(q)


def qk(q,k,pos,col,live,buf,layout):
    cap=buf[0].shape[1]
    _qk[(len(q)*8,cap//layout["f"])](q,k,pos,col,live,buf[0],k.shape[2],cap,layout["f"],
                                             num_warps=layout["qw"])


def soft(pos,live,buf,variant):
    s,p,w,_=buf
    _normalizer[(len(pos)*8,)](s,pos,live,p,w,s.shape[1],
        variant["fused"],variant["order"],variant["sum_fma"],variant["inverse"],
        variant["scale"],num_warps=1,enable_fp_fusion=False)


def pv(v,pos,col,live,buf,layout):
    s,p,w,y=buf
    _pv[(len(pos)*8,128//layout["d"])](p,w,v,pos,col,live,y,v.shape[2],s.shape[1],layout["d"],
                                  num_warps=layout["vw"],num_stages=layout["stages"])
    return y


def compute(q,k,v,pos,col,live,variant,layout,buf=None):
    if buf is None:
        buf=scratch(q,k)
    qk(q,k,pos,col,live,buf,layout)
    soft(pos,live,buf,variant)
    return pv(v,pos,col,live,buf,layout)
