"""When the teacher must also recover a head gradient, the student pays for it.

The pricing functions apply to a positive reverse component and M >= d+r.
Pure forward is included only in the Jacobian and the stated short-batch regime.
"""
from itertools import product

import torch
from torch.nn.functional import pad

from . import head_theory as base, directional as rev


def dimension(M,d,r,mode):
    if d<1 or not 1<=r<=d or M<d+r:
        raise ValueError("need 1 <= r <= d, M >= d + r")
    return dict(frozen=0,A=r*d,B=M*r,both=r*(M+d-r),dense=M*d)[mode]


def valid(mode,mirror):
    return (mode in base.MODES and mirror in base.MODES and
            (mirror in ("frozen",mode) or mode=="dense" or mode=="both" and mirror in ("A","B")))


def point(n,d,t,v,r,m,mode="both",mirror="both",ell=0):
    if not valid(mode,mirror) or min(n,t)<1 or not 0<=m<=n or not 0<=ell<=m:
        raise ValueError("invalid subset, mirror or loss rank")
    t=min(t,v-1)
    p=m*d+min((n-m)*d,dimension(v-1,d,r,mirror))
    q=(n-m)*t+min(m*t,m*d+rev.extra(m,d,v-1,r,mode)+ell)
    return p,q


def limits(n,d,t,v,r,mode="both",mirror="both",kl=True):
    return point(n,d,t,v,r,0,mode,mirror),point(n,d,t,v,r,n,mode,mirror,int(kl))


def price(n,d,t,v,r,mode="both",mirror="both",kl=True,gamma=1):
    if gamma<0:
        raise ValueError("negative price")
    return min(gamma*p+q for p,q in limits(n,d,t,v,r,mode,mirror,kl))


def reply(n,d,t,v,r,limit,mode="both",mirror="both",kl=True):
    p0,_=point(n,d,t,v,r,0,mode,mirror)
    if limit<p0:
        return None
    if limit>=n*d:
        m=n
    else:
        m=(int(limit)-p0)//d
    return point(n,d,t,v,r,m,mode,mirror,int(kl and m>0))[1]


def analytical(x,alpha):
    h,S,T,Y=x.h,x.s,x.t,x.y
    p=pad(h@S.T,(0,1)).softmax(1)[:,:-1]
    q=pad(Y@T.T,(0,1)).softmax(1)[:,:-1]
    a=h@S.T-Y@T.T
    mu=(p*a).sum(1,keepdim=True)
    z=(1-alpha)*(p-q)+alpha*p*(a-mu)
    dp=p[:,:,None]*(S[None]-(p@S)[:,None])
    dmu=p@S+(a[:,:,None]*dp).sum(1)
    dz=(1-alpha+alpha*(a-mu))[:,:,None]*dp+alpha*p[:,:,None]*(S[None]-dmu[:,None])
    eye=torch.eye(h.shape[1],dtype=h.dtype)
    deriv=torch.einsum("ijk,ia->jaik",dz,h)+torch.einsum("ij,ak->jaik",z,eye)
    return z.T@h,deriv


def autograd(x,alpha):
    def f(h,S):
        lp=pad(h@S.T,(0,1)).log_softmax(1)
        lq=pad(x.y@x.t.T,(0,1)).log_softmax(1)
        return ((alpha*lp.exp()-(1-alpha)*lq.exp())*(lp-lq)).sum()
    fn=torch.func.grad(f,argnums=1)
    return fn(x.h,x.s),torch.func.jacfwd(fn,argnums=0)(x.h,x.s)


def check(x,alpha):
    h=x.h
    n,d=h.shape
    M,r=x.b.shape
    D,J=analytical(x,alpha)
    raw,ref=autograd(x,alpha)
    err=float(max((D-raw).abs().max(),(J-ref).abs().max()))
    assert err<3.e-12
    ja=torch.einsum("jl,jaik->laik",x.b,J).reshape(-1,n*d)
    jb=torch.einsum("jaik,la->jlik",J,x.a).reshape(-1,n*d)
    ranks={}
    small={}
    for name,result in (("A",ja),("B",jb),("both",torch.cat((ja,jb))),("dense",J.reshape(-1,n*d))):
        sv=torch.linalg.svdvals(result)
        wanted=min(n*d,dimension(M,d,r,name))
        actual=int(torch.linalg.matrix_rank(result))
        assert wanted==actual,(n,d,M,r,alpha,name,wanted,actual,sv)
        ranks[name]=actual
        small[name]=float(sv[actual-1]/sv[0])
    # Lossless in exact arithmetic for a chart of the r x d factor.
    ga=x.b.T@D
    gb=D@x.a.T
    _,_,vh=torch.linalg.svd(x.a,full_matrices=True)
    basis=vh[r:].T
    sent=ga@basis
    blocks=torch.cat((x.a.T,basis),dim=1)
    known=torch.cat((x.b.T@gb,sent),dim=1)
    recover=torch.linalg.solve(blocks.T,known.T).T
    recon=float((recover-ga).abs().max())
    assert gb.numel()+sent.numel()==dimension(M,d,r,"both")
    assert recon<5.e-10
    return dict(shape=[n,d,x.t.shape[1],M,r],alpha=alpha,ranks=ranks,smallest=small,
                error=err,reconstruction=recon)


def exercise():
    budgets=prices=0
    for d in range(1,6):
        for r in range(1,d+1):
            for M in (d+r,3*d+r):
                for n,t in product((1,3,9,14,31),(1,d,d+1,M,M+2)):
                    for mode,mirror in product(base.MODES,repeat=2):
                        if not valid(mode,mirror):
                            continue
                        for eta in (0,1):
                            pts=[point(n,d,t,M+1,r,m,mode,mirror,min(m,eta)) for m in range(n+1)]
                            for gamma in (0,.25,1,2,8):
                                assert price(n,d,t,M+1,r,mode,mirror,eta,gamma)==min(gamma*x+y for x,y in pts)
                                prices+=1
                            for lim in sorted({0,1,n*d,*[v+offset for v,_ in pts for offset in (-1,0,1) if v+offset>=0]}):
                                assert reply(n,d,t,M+1,r,lim,mode,mirror,eta)==min(
                                       (y for x,y in pts if x<=lim),default=None)
                                budgets+=1
    return budgets,prices


def run():
    torch.set_num_threads(1)
    out=[]
    dimensions=set()
    for d in (1,2,3,4,6):
        for r in {1,max(1,d//2),d}:
            for M in (d+r,2*d+r+2):
                n0=dimension(M,d,r,"both")//d
                for n in (1,r,r+1,d,M-1,M,M+1,n0,n0+1):
                    dimensions.add((n,d,M,r))
    for i,(n,d,M,r) in enumerate(sorted(dimensions)):
        t=(1,min(d+1,M),M)[i%3]
        x=base.draw(n,d,M,t,r,78981+i)
        for a in (0.,.125,.5,1.):
            out.append(check(x,a))
    budgets,prices=exercise()
    examples=[]
    for n in (128,394,395,512,591,592,1024,1194,1195,2048,8192):
        args=n,1024,4096,151936,8
        a,b=limits(*args)
        examples.append(dict(n=n,student_only=price(*args,mirror="frozen"),m0=list(a),mn=list(b),
                             synced=price(*args)))
    return dict(records=out,examples=examples,shapes=len(dimensions),jacobians=len(out),
                ranks=4*len(out),budgets=budgets,prices=prices,
                jacobian_error=max(z["error"] for z in out),
                decode_error=max(z["reconstruction"] for z in out),
                min_gap=min(min(z["smallest"].values()) for z in out))
