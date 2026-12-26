"""Directional budgets for exact reverse KL. See docs/directional.md for the proof."""
from dataclasses import replace

import torch
import torch.nn.functional as fn

from . import head_theory as base


def extra(m,d,M,r,mode):
    if m<0 or min(d,M,r)<1 or r>d:
        raise ValueError("invalid head dimensions")
    u=max(0,M-d)
    c=min(u,r)
    b,k=min(m,r),min(m,d)
    return dict(frozen=0,A=c*k,B=u*b,both=(u-c)*b+c*k,dense=u*k)[mode]


def cost(n,d,t,v,r,mode="both",*,limit=None,kl=False):
    """Minimum return coordinates. Supports no loss or a single global loss."""
    if n<1 or t<1 or limit is not None and limit<0:
        raise ValueError("invalid budget")
    m=n if limit is None else min(n,int(limit)//d)
    t=min(v-1,t)
    return min(n*t,(n-m)*t+m*d+extra(m,d,v-1,r,mode)+int(m>0 and kl))


def price(n,d,t,v,r,mode="both",*,gamma=1,kl=False):
    if gamma<0:
        raise ValueError("negative unit price")
    return min(n*min(v-1,t),(1+gamma)*n*d+extra(n,d,v-1,r,mode)+int(kl))


def tables(n):
    eye=torch.eye(n,dtype=torch.float64)
    all_rows=eye.sum(0,keepdim=True)
    odd=eye[::2].sum(0,keepdim=True)
    return dict(none=eye[:0],batch=all_rows,each=eye,group=torch.cat((all_rows,odd,2*odd)),
                first=eye[:1])


def jacobian(x,mode):
    """Differentiate normalized full logits, before taking linear combinations of losses."""
    n,d=x.h.shape
    A,B=(torch.eye(d,dtype=x.h.dtype),x.s) if mode=="dense" else (x.a,x.b)
    s0=x.s-B@A
    def loss(h,a,b,y):
        lp=fn.pad(h@(s0+b@a).T,(0,1)).log_softmax(1)
        lq=fn.pad(y@x.t.T,(0,1)).log_softmax(1)
        ell=(lp.exp()*(lp-lq)).sum(1)
        return ell.sum(),ell
    grad=torch.func.grad(loss,argnums=(0,1,2),has_aux=True)
    def response(y):
        (gh,ga,gb),ell=grad(x.h,A,B,y)
        parts=[gh.flatten()]
        if mode in ("B","both","dense"):
            parts.append(gb.flatten())
        if mode in ("A","both"):
            parts.append(ga.flatten())
        return torch.cat(parts+[ell])
    raw=torch.func.jacfwd(response)(x.y).flatten(1)
    analytic=base.derivative(x,mode)[0]
    J=raw[:-n]
    diff=max((analytic[:len(J)]-J).abs().max().item(),(raw[-n:].sum(0)-analytic[-1]).abs().max().item())
    return J,raw[-n:],diff


def verify_shape(index,shape):
    n,d,t,M,r=shape
    assert t<=M
    x=base.draw(n,d,M,t,r,196613+index)
    matrix=tables(n)
    sets=[[i for i in range(n) if bits>>i&1] for bits in range(1,2**n)]
    rows=[]
    def rank(a):
        return int(torch.linalg.matrix_rank(a)) if a.numel() else 0
    for mode in base.MODES:
        j,ell,diff=jacobian(x,mode)
        assert diff<1.e-12
        results=[]
        for cols in sets:
            m=len(cols)
            ids=[t*i+k for i in cols for k in range(t)]
            tab={}
            for label,C in matrix.items():
                loss_rank=rank(C[:,cols])
                combined=torch.cat((j,C@ell),0)[:,ids]
                q=rank(combined)
                expected=min(m*t,m*d+extra(m,d,M,r,mode)+loss_rank)
                assert q==expected,(shape,mode,label,cols,q,expected)
                tab[label]=q
            err=0.
            if tab["none"]<m*t:
                # Dense transmission also attains the A-only or joint bound when r exceeds M-d.
                test=replace(x,h=x.h[cols],u=x.u[cols],y=x.y[cols])
                packet="dense" if M-d<r and mode in ("both","A") else mode
                err,_=base.protocol(test,packet)
                assert err<1.e-9
            results.append(dict(mask=sum(1<<i for i in cols),ranks=tab,error=err))
        for kl,label in enumerate(["none","batch"]):
            frontier=[(0,n*t)]+[(u["mask"].bit_count()*d,(n-u["mask"].bit_count())*t+u["ranks"][label])
                          for u in results]
            for P in range(n*d+1):
                assert min(q for p,q in frontier if p<=P)==cost(n,d,t,M+1,r,mode,limit=P,kl=kl)
            for gamma in (0.,.125,.5,1.,1.5,4.):
                assert min(gamma*p+q for p,q in frontier)==price(n,d,t,M+1,r,mode,gamma=gamma,kl=kl)
        rows.append(dict(shape=list(shape),mode=mode,max_diff=diff,subsets=results))
    return rows


def run():
    torch.set_num_threads(1)
    cases=[(4,1,3,3,1),(3,3,2,2,1),(5,2,2,2,2),(4,3,4,4,3),(5,3,5,5,3),
           (6,2,3,3,2),(4,3,6,6,2),(6,3,6,7,2),(5,2,5,5,1),(6,2,7,7,1),
           (5,3,9,9,3),(4,1,5,6,1),(6,4,9,11,3),(5,4,10,10,4),(6,4,7,12,1),
           (6,3,12,12,2),(4,2,10,11,1),(5,2,12,13,2),(6,2,11,14,1),(6,2,7,16,2)]
    rows=[r for i,x in enumerate(cases) for r in verify_shape(i,x)]
    # A nongeneric student head with pairwise distinct rows and a stationary line.
    s=torch.tensor([[0.,0.],[1.,0.],[2.,0.],[0.,1.]],dtype=torch.float64)
    a=torch.tensor([1.,-2.,1.,0.],dtype=torch.float64)
    def grad(S,xy):
        return torch.func.grad(lambda h:(S@h).softmax(0)@a)(xy)
    points=torch.stack((torch.zeros(65),torch.linspace(-3.,3.,65)),1).double()
    equal=torch.vmap(grad,in_dims=(None,0))(s,points)
    s[2,1]+=.0101
    changed=torch.vmap(grad,in_dims=(None,0))(s,points)
    assert float(equal.abs().max())<1.e-14 and float(changed.norm(dim=1).min())>1.e-6
    concrete=[]
    for n in (512,8192):
        for m in sorted({0,394,395,512,n//2,n}):
            concrete.append(dict(n=n,m=m,P=m*1024,Q=cost(n,1024,4096,151936,8,limit=m*1024)))
    return dict(records=rows,examples=concrete,autodiff=len(rows),checks=sum(
        len(x["subsets"])*len(tables(x["shape"][0])) for x in rows),
        budgets=sum(2*(x["shape"][0]*x["shape"][1]+1) for x in rows),prices=12*len(rows),
        max_jacobian=max(x["max_diff"] for x in rows),
        max_protocol=max(k["error"] for x in rows for k in x["subsets"]),
        stationary_line=float(equal.abs().max()),perturbed=float(changed.norm(dim=1).min()))
