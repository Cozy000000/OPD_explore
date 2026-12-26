"""Forward KL for a trainable output head, with pipelined teacher preprocessing.

The separate teacher uses its base projection, W0, B, and optional H A^T.
It does not read A or the student hidden states. Only the student applies A.
"""
from dataclasses import dataclass

import torch

from . import target_plan as p,stream_plan as s
import triton
import triton.language as tl

from .direction_kernel import _single
from .gemm import product
from .kernels import _contract
from .head_probe import transfer
from .stream_model import receive


@dataclass
class Values:
    score: torch.Tensor
    base: torch.Tensor
    out: torch.Tensor
    matrix: torch.Tensor | None


def flatten(fields):
    return torch.cat([x.contiguous().reshape(-1).view(torch.uint8) for x in fields if x is not None])


def split(packet,shapes):
    fields=[]
    n=0
    for dims,dtype in shapes:
        if dims is None:
            fields.append(None)
            continue
        count=1
        for v in dims:
            count*=v
        length=dtype.itemsize*count
        fields.append(packet[n:n+length].view(dtype).reshape(dims))
        n+=length
    assert n==len(packet)
    return fields


def transmit(buf,who,wire,key):
    assert buf.is_contiguous()
    wire[key]+=buf.nbytes
    transfer(buf,who)


def single(z,entropy):
    if not z.is_cuda:
        lp=z.log_softmax(1)
        return lp.exp(),-(lp*lp.exp()).sum(1) if entropy else z.logsumexp(1)
    prob=torch.empty_like(z)
    row=z.new_empty(len(z))
    _single[(len(z),)](z,prob,row,z.shape[1],entropy,4096,num_warps=8)
    return prob,row


def contract(g,w):
    return _contract(g,w,True) if g.is_cuda else g@w


def rows(start):
    for lo in range(0,start,p.BLOCK):
        yield slice(lo,lo+p.BLOCK)


@triton.jit
def _forward(Z,T,STATS,G,vocab,B:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)
    off=i*vocab
    c=tl.arange(0,B)
    mx=-float("inf")
    my=-float("inf")
    wx=0.
    wy=0.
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
        sy=by*sy+tl.sum(q*diff,axis=0)
        wx=bx*wx+tl.sum(p,axis=0)
        wy=by*wy+tl.sum(q,axis=0)
        mx=xx
        my=yy
    delta=(my-mx)+(tl.log(wy)-tl.log(wx))
    tl.store(STATS+i,-sy/wy-delta)
    for a in range(0,vocab,B):
        j=c+a
        ok=j<vocab
        x=tl.load(Z+off+j,ok,other=0.)
        y=tl.load(T+off+j,ok,other=0.)
        p=tl.exp(x-mx)/wx
        q=tl.exp(y-my)/wy
        tl.store(G+off+j,p-q,ok)


def direct(h,y,args,both):
    w,_,t,a,b=args
    n=len(h)
    x=h.to(a.dtype)
    u=x@a.T
    loss=x.new_empty(n)
    dh,vb=torch.empty_like(x),torch.empty_like(u)
    gb=torch.zeros_like(b) if both else None
    for sl in rows(n):
        z=product(h[sl],w,transpose=True)
        z.addmm_(u[sl],b.T)
        l=product(y[sl],t,transpose=True)
        if z.is_cuda:
            # The direct baseline calculates the requested KL direction only.
            g=torch.empty_like(z)
            _forward[(len(z),)](z,l,loss[sl],g,len(w),4096,num_warps=8)

        else:
            lp,lq=z.log_softmax(1),l.log_softmax(1)
            loss[sl]=(lq.exp()*(lq-lp)).sum(1)
            g=lp.exp()-lq.exp()
        vb[sl]=g@b
        dh[sl]=contract(g,w)
        if both:
            gb.addmm_(g.T,u[sl])
        del g,l,z
    dh.addmm_(vb,a)
    return loss.sum()/n,dh/n,(vb.T@x)/n,gb/n if both else None


def separate(local,head,w,b,u,teacher,*,save=False):
    """Return s, R W0, R B, and optionally R^T U. R stands for p or q."""
    n=len(local)
    val=Values(b.new_empty(n),b.new_empty(n,w.shape[1]),b.new_empty(n,b.shape[1]),
               torch.zeros_like(b) if u is not None and (teacher or save) else None)
    saved=[]
    for sl in rows(n):
        z=product(local[sl],head,transpose=True)
        if not teacher:
            z.addmm_(u[sl],b.T)
        prob,score=single(z,teacher)
        val.score[sl]=score
        val.base[sl]=contract(prob,w)
        val.out[sl]=prob@b
        if val.matrix is not None:
            val.matrix.addmm_(prob.T,u[sl])
        if save and teacher:
            saved.append(prob)
        del z,prob
    return val,saved


def recover(x,u,a,learner,targets):
    n=len(x)
    score=(learner.score.sum()-targets.score.sum()-(x*targets.base).sum()-(u*targets.out).sum())/n
    vb=learner.out-targets.out
    dh=(learner.base-targets.base).addmm_(vb,a)
    gb=(learner.matrix-targets.matrix)/n if targets.matrix is not None else None
    return score,dh/n,(vb.T@x)/n,gb


def indices(tape,first,previous,end):
    j=tape.j[:tape.limit][None,:]
    valid=(j<=end[:,None])
    if not first:
        valid=valid & (j>previous[:,None])
    return (tape.base[:,None]+j)[valid]


def early_group(tape,ids,arm,teacher_args,both):
    if arm.startswith("late") or not len(ids):
        return None
    w,t,b=teacher_args
    h=tape.out.index_select(0,ids)
    return separate(h,t,w,b,None,True,save=both and arm!="refresh32")


def ingest(t,cuts,arm,both):
    """Interleave pre-filling teacher rows and making their sufficient statistics."""
    tape=t.tape
    header=receive((s.BATCH,t.width+1))
    token_bytes=header.nbytes
    tape.reset(header)
    prev=None
    groups=[]
    for i,j in zip((-1,*cuts),cuts):
        packet=receive((s.BATCH,1+j-max(0,i))) if j else None
        if j:
            token_bytes+=packet.nbytes
        end,y=tape.step(i,j,prev,packet)
        ids=indices(tape,i<0,prev,end)
        older=None if j==s.LIMIT else early_group(tape,ids,arm,(t.args[0],t.args[2],t.b),both)
        groups.append((ids,older))
        prev=end
    return y,token_bytes,groups


def teacher(tape,groups,U,teacher_args):
    """Index student features in release order, then return moments in response order."""
    w,t,b=teacher_args
    order=torch.argsort(torch.cat([ids for ids,_ in groups]))
    perm=torch.argsort(order)
    gb=torch.zeros_like(b) if U is not None else None
    target=[]
    cursor=0
    for ids,older in groups:
        n=len(ids)
        if not n:
            continue
        u=None if U is None else U.index_select(0,perm[cursor:cursor+n])
        cursor+=n
        if older is None:
            y=tape.out.index_select(0,ids)
            val,_=separate(y,t,w,b,u,True)
            if gb is not None:
                # Accumulate in the same segment order on all schedules.
                gb.add_(val.matrix)
        else:
            val,saved=older
            if gb is not None:
                part=torch.zeros_like(b)
                y=None if saved else tape.out.index_select(0,ids)
                for j,sl in enumerate(rows(n)):
                    if saved:
                        prob=saved[j]
                    else:
                        prob,_=single(product(y[sl],t,transpose=True),True)
                    part.addmm_(prob.T,u[sl])
                    del prob
                gb.add_(part)
        target.append(val)
    assert cursor==len(order) and (U is None or cursor==len(U))
    def pack(k):
        return torch.cat([getattr(obj,k) for obj in target]).index_select(0,order)
    return Values(pack("score").sum(),pack("base"),pack("out"),gb)


def target_packet(z,thin):
    return flatten([z.score,z.out,z.matrix,z.base.bfloat16() if thin else z.base])


def unpack_target(msg,n,thin,both):
    dtype=torch.float32
    ent,qb,gb,qw=split(msg,[((),dtype),((n,s.R),dtype),((s.V,s.R) if both else None,dtype),
                          ((n,s.D),torch.bfloat16 if thin else dtype)])
    return Values(ent,qw.float(),qb,gb)


@torch.no_grad()
def exchange(t,h,groups,head,arm):
    w,_,wt,a,b=t.args
    n=len(h)
    both=head=="both"
    count=dict(forward=0,reply=0,refresh=0)
    need=p.payload(n,head,arm)
    result=None
    if arm=="student":
        y=h.new_empty(n,s.T) if t.rank else h
        transmit(y,0,count,"reply")
        if t.rank:
            loss,dh,ga,gb=direct(h,y,t.args,both)
            result=loss,dh.bfloat16(),ga,gb
    elif arm=="teacher":
        x=h if t.rank else h.new_empty(n,s.D)
        transmit(x,1,count,"forward")
        if t.rank:
            msg=h.new_empty(need["reply"],dtype=torch.uint8)
        else:
            loss,dh,ga,gb=direct(x,h,t.args,both)
            result=loss,None,ga,gb
            msg=flatten([loss,ga,gb,dh.bfloat16()])
        transmit(msg,0,count,"reply")
        if t.rank:
            fp=torch.float32
            loss,ga,gb,dh=split(msg,[((),fp),((s.R,s.D),fp),((s.V,s.R) if both else None,fp),
                                      ((n,s.D),torch.bfloat16)])
            result=loss,dh,ga,gb
    else:
        thin=arm.endswith("16")
        if t.rank:
            x=h.float()
            u=x@a.T
        elif both:
            u=b.new_empty(n,s.R)
        if both:
            transmit(u,1,count,"forward")
        if t.rank:
            learner,_=separate(h,w,w,b,u,False,save=both)
            msg=h.new_empty(need["reply"],dtype=torch.uint8)
        else:
            terms=teacher(t.tape,groups,u if both else None,(w,wt,b))
            msg=target_packet(terms,thin)
        transmit(msg,0,count,"reply")
        if t.rank:
            loss,dh,ga,gb=recover(x,u,a,learner,unpack_target(msg,n,thin,both))
            result=loss,dh.bfloat16(),ga,gb
    return result,count
