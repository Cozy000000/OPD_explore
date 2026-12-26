"""Frozen-head KL objectives and one-way messages for the forward direction.

In the mixture alpha always multiplies KL(student || teacher). The two
distributions are evaluated on one student-generated history at a time.
"""
import torch
import triton
import triton.language as tl

from .gemm import product
from .kernels import _contract


@triton.jit
def _mixture(Z,T,STATS,G,vocab,alpha:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)
    off=i*vocab
    c=tl.arange(0,B)
    mx=-float("inf")
    my=-float("inf")
    wx=0.
    wy=0.
    sx=0.
    sy=0.
    for a in range(0,vocab,B):
        j=c+a
        ok=j<vocab
        x=tl.load(Z+off+j,ok,other=-float("inf"))
        y=tl.load(T+off+j,ok,other=-float("inf"))
        xx=tl.maximum(mx,tl.max(x,axis=0))
        yy=tl.maximum(my,tl.max(y,axis=0))
        bx=tl.exp(mx-xx)
        by=tl.exp(my-yy)
        p=tl.exp(x-xx)
        q=tl.exp(y-yy)
        diff=tl.where(ok,x-y,0.)
        sx=bx*sx+tl.sum(p*diff,axis=0)
        sy=by*sy+tl.sum(q*diff,axis=0)
        wx=bx*wx+tl.sum(p,axis=0)
        wy=by*wy+tl.sum(q,axis=0)
        mx=xx
        my=yy
    mu=sx/wx
    delta=(my-mx)+(tl.log(wy)-tl.log(wx))
    tl.store(STATS+2*i,mu+delta)
    tl.store(STATS+2*i+1,-sy/wy-delta)
    for a in range(0,vocab,B):
        j=c+a
        ok=j<vocab
        x=tl.load(Z+off+j,ok,other=0.)
        y=tl.load(T+off+j,ok,other=0.)
        p=tl.exp(x-mx)/wx
        q=tl.exp(y-my)/wy
        rev=p*((x-y)-mu)
        tl.store(G+off+j,alpha*rev+(1.-alpha)*(p-q),ok)


@triton.jit
def _single(Z,W,STAT,vocab,entropy:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)
    off=i*vocab
    c=tl.arange(0,B)
    m=-float("inf")
    u=0.
    w=0.
    for a in range(0,vocab,B):
        j=c+a
        ok=j<vocab
        x=tl.load(Z+off+j,ok,other=-float("inf"))
        nxt=tl.maximum(m,tl.max(x,axis=0))
        p=tl.exp(x-nxt)
        scale=tl.exp(m-nxt)
        if entropy:
            u=u*scale+tl.sum(p*tl.where(ok,x,0.),axis=0)
        w=w*scale+tl.sum(p,axis=0)
        m=nxt
    value=m+tl.log(w)
    if entropy:
        value=value-u/w
    tl.store(STAT+i,value)
    for a in range(0,vocab,B):
        j=c+a
        ok=j<vocab
        x=tl.load(Z+off+j,ok,other=-float("inf"))
        tl.store(W+off+j,tl.exp(x-m)/w,ok)


@torch.no_grad()
def mixture(xs,xt,ws,wt,alpha,block=2048):
    assert 0.<=alpha<=1. and len(xs)==len(xt)>0 and len(ws)==len(wt)
    n,v=len(xs),len(ws)
    dy=torch.empty_like(xs,dtype=torch.float32)
    losses=xs.new_empty((n,2),dtype=torch.float32)
    for lo in range(0,n,block):
        r=slice(lo,lo+block)
        x,y=product(xs[r],ws,transpose=True),product(xt[r],wt,transpose=True)
        g=torch.empty_like(x,dtype=torch.bfloat16)
        _mixture[(len(x),)](x,y,losses[r],g,v,float(alpha),4096,num_warps=8)
        dy[r]=product(g,ws)
        del x,y,g
    return losses,dy


@torch.no_grad()
def moment(x,w,ws,entropy,block=1024):
    """Teacher emits qᵀW_s and sum H(q). Student uses pᵀW_s and sum log Z_s."""
    assert len(w)==len(ws) and len(x)>0
    result=x.new_empty((len(x),ws.shape[1]),dtype=torch.float32)
    scalars=x.new_empty(len(x),dtype=torch.float32)
    for lo in range(0,len(x),block):
        r=slice(lo,lo+block)
        logits=product(x[r],w,transpose=True)
        probs=torch.empty_like(logits)
        _single[(len(logits),)](logits,probs,scalars[r],len(w),entropy,4096,num_warps=8)
        result[r]=_contract(probs,ws,True)
        del logits,probs
    return result,scalars.sum()


def packet(target,entropy,half):
    x=target.bfloat16() if half else target
    return torch.cat((entropy.reshape(1).view(torch.uint8),x.reshape(-1).view(torch.uint8)))


def finish(hs,student,message,half):
    m,z=student
    ent=message[:4].view(torch.float32).reshape(())
    target=message[4:].view(torch.bfloat16 if half else torch.float32).reshape_as(m).float()
    value=(z-ent-(target*hs.float()).sum())/len(m)
    return value,(m-target)/len(m)


def baseline(xs,xt,ws,wt):
    """FP32 autodiff independently evaluates both directions on the same states."""
    h=xs.float().requires_grad_()
    sw,tw=ws.float(),wt.float()
    vals=[]
    def chunk(z,y):
        lp=(z@sw.T).log_softmax(1)
        lq=(y.float()@tw.T).log_softmax(1)
        return torch.stack([(lp.exp()*(lp-lq)).sum(1),(lq.exp()*(lq-lp)).sum(1)],dim=1)
    grad=[torch.empty_like(h) for _ in range(2)]
    for i in range(0,len(h),256):
        r=slice(i,i+256)
        u=h[r]
        y=chunk(u,xt[r])
        vals.append(y.detach())
        for k in range(2):
            grad[k][r]=torch.autograd.grad(y[:,k].sum(),u,retain_graph=k==0)[0]
        del y,u
    return torch.cat(vals),grad
