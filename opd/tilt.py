"""Communication at trainable heads. Exact contours for nonzero reverse weight,
and an asymptotic bit theorem for pure forward KL. Small CPU checks only."""
from itertools import combinations, product

import torch
import torch.nn.functional as fn

from . import head_theory as base, directional as rev


def routes(n,d,M,r,mode):
    """Overhead above n*d before the direct nt cap. Fixed, public charts."""
    if min(n,d,M,r)<1 or r>d or mode not in base.MODES:
        raise ValueError("invalid head")
    if mode=="frozen":
        return dict(moments=0)
    r=d if mode=="dense" else r
    b,k=min(n,r),min(n,d)
    u=max(0,M-d)
    c=min(r,u)
    if mode=="A":
        return dict(moments=c*n)
    if mode in ("dense","B"):
        return dict(all_q=n*u,subspace=b*u+r*(n-b))
    return dict(all_q=n*u,subspace=c*n+(u-c)*b+r*(n-b),
                dense=u*k+d*(n-k),nested=c*k+(u-c)*b+r*(n-b)+(d-r)*(n-k))


def increment(n,d,M,r,mode):
    u=max(0,M-d)
    c,b,k=min(r,u),min(r,n),min(d,n)
    v=min(r,u-c)
    w=min(c,d-v)
    return dict(frozen=0,A=n*c,B=u*b+min(r,u)*(n-b),dense=u*k+min(d,u)*(n-k),
                both=c*k+(u-c)*b+v*(n-b)+w*(n-k))[mode]


def forward(n,d,t,V,r,mode="both",ell=1,oneway=False):
    if not 0<=ell<=n or t<1:
        raise ValueError("invalid loss rank or teacher width")
    m=V-1
    extra=min(routes(n,d,m,r,mode).values())
    if oneway and mode in ("B","both","dense"):
        return n*min(m,t)
    return min(n*min(m,t),n*d+extra+ell)


def decomposition(x,mode):
    d=x.h.shape[1]
    a,b=(torch.eye(d,dtype=x.h.dtype),x.s) if mode=="dense" else (x.a,x.b)
    use_a=mode in ("A","both")
    use_b=mode in ("B","both","dense")
    return a,b,x.s-b@a,use_a,use_b


def derivatives(x,mode,alpha):
    """Third derivatives of the original normalized loss plus a formula check."""
    a,b,w,la,lb=decomposition(x,mode)
    n,d=x.h.shape
    m,t=x.t.shape
    rng=torch.Generator().manual_seed(56571+m+n+d)
    def coeff(ref,active):
        return torch.randn(ref.shape,dtype=ref.dtype,generator=rng) if active else torch.zeros_like(ref)
    ma,mb=coeff(a,la),coeff(b,lb)
    def loss(h,a,b,y):
        p=fn.pad(h@(w+b@a).T,(0,1)).log_softmax(1)
        q=fn.pad(y@x.t.T,(0,1)).log_softmax(1)
        ell=((alpha*p.exp()-(1-alpha)*q.exp())*(p-q)).sum(1)
        return ell.sum(),ell
    grad=torch.func.grad(loss,argnums=(0,1,2),has_aux=True)
    def outputs(h,y):
        (gh,ga,gb),ell=grad(h,a,b,y)
        return torch.cat([gh.flatten()]+([gb.flatten()] if lb else [])+([ga.flatten()] if la else [])+[ell])
    pure=alpha==0
    def augmented(y):
        y0=outputs(x.h,y)
        if not pure:
            return y0
        def target(h):
            (gh,ga,gb),_=grad(h,a,b,y)
            return (gh*x.u).sum()+(ga*ma).sum()+(gb*mb).sum()
        return torch.cat([torch.func.grad(target)(x.h).flatten(),y0])
    full=torch.func.jacfwd(augmented)(x.y).flatten(1)
    p=fn.pad(x.h@x.s.T,(0,1)).softmax(1)[:,:m]
    q=fn.pad(x.y@x.t.T,(0,1)).softmax(1)[:,:m]
    def jac(z):
        return z[:,:,None]*(x.t[None]-(z@x.t)[:,None])
    dy=-alpha*jac(p)-(1-alpha)*jac(q)
    pieces=[]
    if pure:
        pieces.append(torch.block_diag(*((b@ma+mb@a).T@dy).unbind()))
    pieces.append(torch.block_diag(*(x.s.T@dy).unbind()))
    if lb:
        pieces.append(torch.einsum("ijt,ik->jkit",dy,x.h@a.T).reshape(-1,n*t))
    if la:
        pieces.append(torch.einsum("jr,ijt,ik->rkit",b,dy,x.h).reshape(-1,n*t))
    delta=x.y@x.t.T-x.h@x.s.T
    grad_loss=alpha*((q-p)@x.t)+(1-alpha)*torch.einsum("ij,ijt->it",delta,jac(q))
    pieces.append(torch.block_diag(*grad_loss.unbind()))
    err=(full-torch.cat(pieces)).abs().max().item()
    return full[:-n],full[-n:],err


def rank(a):
    return int(torch.linalg.matrix_rank(a)) if a.numel() else 0


def padded(x,count):
    # Any independent completion works. SVD here identifies the input space
    # on the deliberately rank-deficient test cases, away from the tolerance.
    assert min(x.shape[0],x.shape[1])==count
    if not count:
        return x[:,:0],[],0.
    u=torch.linalg.svd(x,full_matrices=True).U[:,:count]
    piv=list(max(combinations(range(len(u)),count),key=lambda rows:abs(float(torch.linalg.det(u[list(rows)])))))
    basis=torch.linalg.solve(u[piv].T,u.T).T
    return basis,piv,float(basis.abs().max())


def flag(h,a):
    """Send two bounded charts. The student keeps the original pivot rows."""
    raw=h@a.T
    # A fixed complement gives d-r extra columns; together these span h.
    complement=torch.linalg.qr(a.T,mode="complete").Q[:,len(a):]
    z=h@complement
    n,d=h.shape
    b,k=min(n,len(a)),min(n,d)
    first,p,m1=padded(raw,b)
    rem=[i for i in range(n) if i not in p]
    residual=(z-first@z[p])[rem]
    reduced,t,m2=padded(residual,k-b)
    second=h.new_zeros(n,k-b)
    second[rem]=reduced
    basis=torch.cat((first,second),1)
    # A padding column can lie outside col(h); only containment is needed.
    ids=p+[rem[j] for j in t]
    beta=torch.linalg.solve(basis[ids],h[ids])
    return first,raw[p],basis,beta,max(m1,m2)


def experiment(x,route,degenerate):
    """Recover both factor and hidden gradients under the four protocols."""
    h,a,s,b=x.h,x.a,x.s,x.b
    n,d=h.shape
    M,r=b.shape
    if degenerate:
        h=h.clone()
        if degenerate==1:
            h[1:]=h[0]
        else:
            h.zero_()
    u,c=M-d,min(r,M-d)
    assert u>=1
    orth=torch.linalg.qr(torch.cat((s,b),1),mode="complete").Q
    E,F,W=orth[:,:d],orth[:,d:d+c],orth[:,d+c:]
    p=fn.pad(h@s.T,(0,1)).softmax(1)[:,:M]
    q=fn.pad(x.y@x.t.T,(0,1)).softmax(1)[:,:M]
    er=(q@E)
    U,R,K,Z,coef=flag(h,a)
    k,b0=K.shape[1],U.shape[1]
    if route=="dense":
        U=K
        R=Z@a.T
    def pull(P,raw=False):
        if raw:
            return (q@P).T@h
        return ((q@P).T@K)@Z
    def pull_x(P,raw=False):
        if raw:
            return (q@P).T@(h@a.T)
        return ((q@P).T@U)@R
    raw=route in ("all_q","subspace")
    # er is the teacher part of the hidden gradient in a public basis.
    qt_h=E@(er.T@h)+F@pull(F,raw)
    qt_x=E@(er.T@(h@a.T))+F@pull_x(F,raw)+W@pull_x(W,route=="all_q")
    ga=b.T@(p.T@h-qt_h)
    gb=p.T@(h@a.T)-qt_x
    gh=p@s-er@(E.T@s)
    D=(p-q).T@h
    err=max((ga-b.T@D).abs().max().item(),(gb-D@a.T).abs().max().item(),
            (gh-(p-q)@s).abs().max().item())
    size={"all_q":n*(c+W.shape[1]),"dense":u*k+k*(n-k),
          "subspace":n*c+W.shape[1]*b0+(n-b0)*b0,
          "nested":k*c+W.shape[1]*b0+(n-b0)*b0+(n-k)*(k-b0)}[route]
    assert size==routes(n,d,M,r,"both")[route]
    return dict(route=route,defect=degenerate,error=err,extra=size,max_entry=coef)


def loss_rank_table(raw,L,n,d,t,M,r,mode,alpha):
    out=[]
    for name,C in rev.tables(n).items():
        ell=rank(C)
        target=forward(n,d,t,M+1,r,mode,ell) if not alpha else min(n*t,n*d+rev.extra(n,d,M,r,mode)+ell)
        actual=rank(torch.cat((raw,C@L)))
        assert actual==target,(n,d,t,M,r,mode,name,alpha,target,actual)
        out.append(dict(loss=name,ell=ell,rank=actual))
    return out


def run():
    torch.set_num_threads(1)
    shapes=[(1,2,2,2,1),(4,1,3,3,1),(3,3,2,2,1),(5,2,2,2,2),(4,3,4,4,3),(5,3,5,5,3),
          (6,2,3,3,2),(4,3,6,6,2),(6,3,6,7,2),(5,2,5,5,1),(6,2,7,7,1),(5,3,9,9,3),
          (4,1,5,6,1),(6,4,9,11,3),(5,4,10,10,4),(6,4,7,12,1),(6,3,12,12,2),
          (4,2,10,11,1),(5,2,12,13,2),(6,2,11,14,1),(6,2,7,16,2),
          (7,3,9,11,2),(7,3,9,9,2),(7,3,7,7,2),(7,3,8,8,2),(7,3,10,10,3),
          (7,4,10,14,1),(8,4,16,17,2),(8,5,12,13,4),(8,5,14,16,3),(8,4,16,18,3)]
    stats=[]
    codecs=[]
    for i,dims in enumerate(shapes):
        n,d,t,M,r=dims
        x=base.draw(n,d,M,t,r,796601+i)
        for mode,alpha in product(base.MODES,(0.,.125,.5,.875)):
            out,L,err=derivatives(x,mode,alpha)
            assert err<3.e-12
            checks=loss_rank_table(out,L,n,d,t,M,r,mode,alpha)
            stats.append(dict(shape=list(dims),mode=mode,alpha=alpha,error=err,checks=checks))
        if M>d:
            for route,deg in product(routes(n,d,M,r,"both"),range(3)):
                rec=experiment(x,route,deg)
                assert rec["max_entry"]<=1.000001 and rec["error"]<1.e-10
                codecs.append(dict(shape=list(dims),**rec))
    tested=0
    for n,d,r,u in product(range(1,15),range(1,12),range(1,12),range(1,24)):
        if r>d:
            continue
        for mode in base.MODES:
            assert min(routes(n,d,d+u,r,mode).values())==increment(n,d,d+u,r,mode)
            tested+=1
    return dict(records=stats,charts=codecs,branch_checks=tested,shapes=len(shapes),autodiff=len(stats),
             ranks=sum(len(z["checks"]) for z in stats),max_matrix=max(z["error"] for z in stats),
             max_chart=max(z["error"] for z in codecs),max_coefficient=max(z["max_entry"] for z in codecs))
