"""Communication per batch for exact reverse KL with a known trainable LM head.

A is the input factor (r by d), B the output factor (M by r in relative
coordinates). The torch experiments below are CPU-only and intentionally small.
See docs/head_communication.md for hypotheses and the proof.
"""
from dataclasses import dataclass
from itertools import product

import torch
import torch.nn.functional as F

from . import runtime


MODES=("frozen","B","A","both","dense")
OUT="next/head_theory.json"


def cost(n,d,teacher,v,r,mode="both",kl=False):
    """Generic real-coordinate count. This is not a quantized link model."""
    m=v-1
    t=min(teacher,m)
    if min(n,teacher)<1 or d<2 or v<2 or not 1<=r<=d or mode not in MODES:
        raise ValueError("Invalid problem dimensions or output choice")
    active=d if mode=="dense" else r
    k,b=min(n,d),min(n,active)
    if mode=="frozen":
        return min(n*t,2*n*d+int(kl))
    if m<4*d+active or (n<3*active and mode!="A" and n*t>m*b):
        raise ValueError("Outside the proven sufficient conditions")
    extra={"A":r*k,"B":b*(m-d),"both":b*(m-d)+r*(k-b),"dense":k*(m-d)}[mode]
    return min(n*t,2*n*d+extra+int(kl))


def reference_table():
    d,t,v=1024,4096,151936
    def split(r):
        return next(k for k in range(1,100000) if cost(k,d,t,v,r)<k*t)
    rows=[]
    for r in (1,4,8,16,32,64,128):
        threshold=split(r)
        for n in (128,512,592,640,1024,4096,8192):
            row={key:cost(n,d,t,v,r,key) for key in MODES}
            rows.append(dict(n=n,r=r,first_saving=threshold,hidden=n*t,**row,
                both_with_loss=cost(n,d,t,v,r,kl=True),uncompressed=(2*n*d+r*(v+d))))
    return rows


@dataclass
class Model:
    h: torch.Tensor
    s: torch.Tensor
    t: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    u: torch.Tensor
    y: torch.Tensor


def draw(n,d,m,t,r,seed):
    g=torch.Generator(device="cpu").manual_seed(seed)
    def rand(*shape):
        return torch.randn(shape,dtype=torch.float64,generator=g)
    return Model(rand(n,d),rand(m,d)/d**.5,rand(m,t)/t**.5,rand(r,d)/d**.5,
                 rand(m,r)/r**.5,rand(n,d),rand(n,t))


def derivative(x,mode,with_loss=True):
    """Mixed partial with output multipliers first, then student hidden rows and KL."""
    h,s,t,u=x.h,x.s,x.t,x.u
    n,d=h.shape
    m,w=t.shape
    p=F.pad(h@s.T,(0,1)).softmax(1)
    q=F.pad(x.y@t.T,(0,1)).softmax(1)
    s=F.pad(s,(0,0,0,1))
    t=F.pad(t,(0,0,0,1))
    centered=s[None,:,:]-(p@s)[:,None,:]
    qform=centered*(centered@u[:,:,None])
    dy=-p[:,:,None]*(t[None,:,:]-(p@t)[:,None,:])
    dg=(centered.transpose(1,2)@dy).unbind()
    dh=(qform.transpose(1,2)@dy).unbind()
    pieces=[torch.block_diag(*dg)]
    if mode in ("B","both","dense"):
        v=h if mode=="dense" else h@x.a.T
        pieces.append(torch.einsum("ijt,ik->jkit",dy[:,:m],v).reshape(-1,n*w))
    if mode in ("A","both"):
        pieces.append(torch.einsum("jr,ijt,ik->rkit",x.b,dy[:,:m],h).reshape(-1,n*w))
    head=torch.cat(pieces[1:]) if len(pieces)>1 else None
    pieces.append(torch.block_diag(*dh))
    if with_loss:
        pieces.append(((q-p)@t).reshape(1,n*w))
    return torch.cat(pieces),head


def autodiff(x,mode):
    """Third derivatives via autograd of the full normalized KL. No centered formulas."""
    n,d=x.h.shape
    m=x.s.shape[0]
    a=x.a if mode!="dense" else torch.eye(d,dtype=x.a.dtype)
    b=x.b if mode!="dense" else x.s
    base=x.s-b@a
    def loss(h,b,a,y):
        student=F.pad(h@(base+b@a).T,(0,1)).log_softmax(dim=1)
        teacher=F.pad(y@x.t.T,(0,1)).log_softmax(dim=1)
        return (student.exp()*(student-teacher)).sum()
    sizes=[x.u.numel()]
    if mode in ("both","B","dense"):
        sizes.append(b.numel())
    if mode in ("both","A"):
        sizes.append(a.numel())
    sizes.extend([n*d,1])
    arg=torch.cat([x.u.flatten(),x.h.new_zeros(sum(sizes[1:-2])),x.h.flatten(),x.h.new_zeros(1)])
    def scalar(z,y):
        parts=list(z.split(sizes))
        h=parts[-2].view(n,d)
        (gh,gb,ga),value=torch.func.grad_and_value(loss,argnums=(0,1,2))(h,b,a,y)
        v=parts[0]@gh.flatten()+parts[-1][0]*value
        pos=1
        if mode in ("B","both","dense"):
            v=v+parts[pos]@gb.flatten()
            pos+=1
        if mode in ("A","both"):
            v=v+parts[pos]@ga.flatten()
        return v
    return torch.func.jacfwd(torch.func.grad(scalar),argnums=1)(arg,x.y).reshape(len(arg),-1)


def latent(x):
    z,t=x.h@x.s.T,x.y@x.t.T
    p=F.pad(z,(0,1)).softmax(1)[:,:-1]
    diff=z-t
    return p*(diff-(diff*p).sum(1,keepdim=True))


def reassemble(u,rhs,coef):
    q,r=torch.linalg.qr(u,mode="complete")
    n=u.shape[1]
    y=torch.linalg.solve_triangular(r[:n].T,rhs,upper=False)
    return q[:,:n]@y+q[:,n:]@coef


def protocol(x,mode):
    """Exercise the upper-bound return message via small complete orthogonal bases.

    For N < r on modes needing B the direct teacher-state route always wins.
    Orthogonal bases depend on public parameters only.
    """
    h,s,b,a=x.h,x.s,x.b,x.a
    n,d=h.shape
    m,r=b.shape
    v=latent(x)
    grad=v@s
    gb=v.T@(h@a.T)
    ga=(v@b).T@h
    target=v.T@h
    extra=0
    errs=[0.]
    def compare(pred,true):
        errs.append(float(torch.linalg.vector_norm(pred-true)/true.norm().clamp_min(1.e-28)))
    if mode=="frozen" or (mode in ("B","both") and n<r) or (mode=="dense" and n<d):
        return 0.,min(2*n*d if mode=="frozen" else n*m,n*x.t.shape[1])
    if mode=="A":
        packet=ga if n>=d else v@b
        extra+=packet.numel()
        compare(packet if n>=d else packet.T@h,ga)
    if mode in ("B","both","dense"):
        both=mode=="both"
        dense=mode=="dense"
        short=both and n<d
        basis=torch.cat((s,b),1) if short else s
        q=torch.linalg.qr(basis,mode="complete").Q[:,basis.shape[1]:]
        packet=q.T@(target if dense else gb)
        extra+=packet.numel()
        visible=h if dense else h@a.T
        rhs=grad.T@visible
        if short:
            vb=v@b
            extra+=vb.numel()
            rhs=torch.cat((rhs,vb.T@visible))
            compare(vb.T@h,ga)
        pred=reassemble(basis,rhs,packet)
        compare(pred,target if dense else gb)
        if both and not short:
            qa=torch.linalg.qr(a.T,mode="complete").Q[:,r:]
            packet_a=qa.T@ga.T
            extra+=packet_a.numel()
            compare(reassemble(a.T,(b.T@pred).T,packet_a).T,ga)
    return max(errs),min(2*n*d+extra,n*x.t.shape[1])


def grid():
    for d,r in ((2,1),(2,2),(3,1),(3,2),(3,3),(4,1),(4,3),(6,2)):
        m=5*d+1
        nlist=sorted({1,r,d,max(1,3*r-1),3*r,d+2*r,3*d,3*d+2,5*d+1})
        for n,t in product(nlist,sorted({d,2*d,2*d+1,3*d+1,m})):
            yield n,d,m,t,r


def verify():
    torch.set_num_threads(1)
    details=[]
    for i,(n,d,m,t,r) in enumerate(grid()):
        x=draw(n,d,m,t,r,100009+i)
        for mode in MODES:
            try:
                target=cost(n,d,t,m+1,r,mode)
                target_kl=cost(n,d,t,m+1,r,mode,True)
            except ValueError:
                continue
            z,head=derivative(x,mode)
            def rank(y):
                return int(torch.linalg.matrix_rank(y))
            numerical=rank(z[:-1])
            joint=rank(z)
            e,transmitted=protocol(x,mode)
            y=dict(case=i,n=n,d=d,t=t,m=m,r=r,mode=mode,predicted=target,predicted_kl=target_kl,
                 rank=numerical,rank_kl=joint,sent=transmitted,reconstruction=e)
            if mode in ("B","dense"):
                y.update(head_rank=rank(head),head_goal=min(n*t,m*min(n,d if mode=="dense" else r)))
            details.append(y)
    auto=[]
    for n,d,m,t,r in [(2,2,10,4,1),(4,3,16,11,2),(7,2,11,8,2),(10,3,16,12,3)]:
        x=draw(n,d,m,t,r,512280+n)
        for mode in MODES:
            error=(derivative(x,mode)[0]-autodiff(x,mode)).abs().max()
            auto.append(dict(mode=mode,shape=[n,d,m,t,r],error=float(error)))
    failures=[q for q in details if q["rank"]!=q["predicted"] or q["rank_kl"]!=q["predicted_kl"] or
            q["sent"]!=q["predicted"] or q.get("head_rank")!=q.get("head_goal")]
    from collections import Counter
    return dict(details=details,autodiff=auto,qwen=reference_table(),cases=len(details),
            strata=dict(Counter(v["mode"] for v in details)),failures=failures,
            head_only=sum("head_rank" in v for v in details),
            extra_loss=sum(v["predicted_kl"]>v["predicted"] for v in details),
            max_auto=max(v["error"] for v in auto),max_reconstruction=max(v["reconstruction"] for v in details))
