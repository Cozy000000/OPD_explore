"""Communication for a public mixture of the two KL directions, fixed heads.

The upper-bound constructions below implement grid rounding. Counts are the
leading asymptotic terms, never estimates of GPU bytes or serialized bits.
"""
from itertools import product
import math

import numpy as np


def dimensions(n,d,t,ell):
    if min(n,d,t)<1 or ell<0 or ell>n:
        raise ValueError("Invalid input dimensions or loss rank")
    return n*min(d,t)+ell*(t>d),n*min(2*d,t)+ell*(t>2*d)


def leading_bits(n,d,t,ell,alpha,eps):
    if not 0<eps<1 or not 0<=alpha<=1:
        raise ValueError("Need a public convex coefficient and a positive tolerance below one")
    low,high=dimensions(n,d,t,ell)
    return low*math.log2(1/eps)+(high-low)*math.log2(max(1.,alpha/eps))


def prob(x):
    u=x.max(-1)
    lz=u+np.log(np.exp(x-u[:,None]).sum(-1))
    return np.exp(x-lz[:,None]),lz


def direct(s,t,h,y,c,a):
    z,b=h@s.T,y@t.T
    p,ls=prob(z)
    q,lt=prob(b)
    diff=(z-ls[:,None])-(b-lt[:,None])
    loss=(a*p*diff-(1-a)*q*diff).sum(1)
    g=((1-a)*(p-q)+a*p*(diff-(p*diff).sum(1)[:,None]))@s
    return g,c@loss


def terms(s,t,h,y,c):
    z,b=h@s.T,y@t.T
    p,_=prob(z)
    q,lt=prob(b)
    pa=p*(b-(p*b).sum(1)[:,None])
    return (q@s,c@((q*b).sum(1)-lt),pa@s,
             c@(lt-(p*b).sum(1)+(pa*z).sum(1)))


def recover(s,h,c,a,m,r):
    z=h@s.T
    p,ls=prob(z)
    dot=(p*z).sum(1)
    local=(1-a)*p@s+a*(p*(z-dot[:,None]))@s
    g=local-m
    return g,c@((1-a)*ls+a*(dot-ls)-(h*m).sum(1))+r


def protocol(s,t,h,y,c,a,eps):
    n,d=h.shape
    width=y.shape[1]
    ell=len(c)
    def fine(value):
        return np.rint(value/eps)*eps if eps else value
    delta=eps/max(eps,a) if eps else 0.
    def coarse(value):
        if delta==1.:
            return np.zeros_like(value)
        return np.rint(value/delta)*delta if delta else value
    if width<=d:
        return direct(s,t,h,fine(y),c,a)
    if width<=2*d:
        proxy=coarse(y)
        # Only the first two moments of the exact y are used on the sender.
        # They are independent of the private h. The receiver recomputes the
        # reference moments from the coarse message.
        q,ls=prob(y@t.T)
        qm,ce=q@s,c@((q*(y@t.T)).sum(1)-ls)
        m0,r0,m1,r1=terms(s,t,h,proxy,c)
        m=(1-a)*(m0+fine(qm-m0))+a*m1
        r=(1-a)*(r0+fine(ce-r0))+a*r1
    else:
        m0,r0,m1,r1=terms(s,t,coarse(h),y,c)
        m=fine((1-a)*m0+a*m1)
        r=fine((1-a)*r0+a*r1)
    return recover(s,h,c,a,m,r)


def mixed(s,t,h,y,c,a,u,lam):
    """Stack rows for u, h and aggregation multipliers. Factor alpha out of h."""
    n,d=h.shape
    w=y.shape[1]
    z,b=h@s.T,y@t.T
    p,_=prob(z)
    q,_=prob(b)
    coeff=c.T@lam
    out=np.zeros((2*n*d+len(c),n*w))
    for i in range(n):
        cat=s-p[i]@s
        tok=t-p[i]@t
        alt=t-q[i]@t
        dy=slice(i*w,(i+1)*w)
        du=slice(i*d,(i+1)*d)
        dh=slice((i+n)*d,(i+n+1)*d)
        out[du,dy]=(1-a)*(s.T*q[i])@alt+a*(cat.T*p[i])@tok
        g=cat@(u[i]+coeff[i]*h[i])
        out[dh,dy]=(cat.T*(p[i]*g))@tok
        wgrad=(1-a)*((q[i]*b[i])@alt)+a*((q[i]-p[i])@t+(p[i]*z[i])@tok)
        out[2*n*d:,dy]=np.outer(c[:,i],wgrad)
    return out


def autograd(s,t,h,y,c,a,u,lam):
    # Build the pairing from the actual objectives and derivatives, bypassing
    # the two moment identities and the closed-form mixed matrix.
    import torch
    S,T,C=map(torch.as_tensor,(s,t,c))
    n=h.size
    shape=h.shape
    def loss(x,Y):
        U,H,L=x[:n].view(shape),x[n:2*n].view(shape),x[2*n:]
        logp=(H@S.T).log_softmax(1)
        logq=(Y.view(y.shape)@T.T).log_softmax(1)
        f=(a*logp.exp()*(logp-logq)+(1-a)*logq.exp()*(logq-logp)).sum(1)
        g=torch.autograd.grad(f.sum(),H,create_graph=True)[0]
        return -(U*g).sum()+L@(C@(f-(g*H).sum(1)))
    x=torch.tensor(np.r_[u.ravel(),h.ravel(),lam])
    return torch.autograd.functional.hessian(loss,(x,torch.tensor(y.ravel())))[0][1].numpy()


def fixture(rng,n,d,t,v,ell):
    s=rng.normal(size=(v,d))/d**.5
    head=rng.normal(size=(v,t))/t**.5
    h=.4*rng.normal(size=(n,d))
    y=.4*rng.normal(size=(n,t))
    c=np.linalg.qr(rng.normal(size=(n,ell)),mode="reduced")[0].T
    return s,head,h,y,c,rng.normal(size=h.shape),rng.normal(size=ell)


def error(v,w):
    return float(np.max(np.abs(np.concatenate([(a-b).ravel() for a,b in zip(v,w)]))))


def cases():
    for d in (1,2,4):
        for v in sorted({2,d+1,d+2,2*d+1,2*d+2,3*d+4}):
            for t in sorted({min(x,v-1) for x in (1,d,d+1,2*d,2*d+1,v-1)}):
                for n in (1,3):
                    for ell in range(n+1):
                        yield n,d,t,v,ell


def experiment():
    rng=np.random.default_rng(7151)
    ranks=[]
    auto=[]
    coarse=[]
    for k,case in enumerate(cases()):
        n,d,t,v,ell=case
        s,w,h,y,c,u,lam=fixture(rng,*case)
        low,high=dimensions(n,d,t,ell)
        for alpha in (0.,1./256,.125,1.):
            res=mixed(s,w,h,y,c,alpha,u,lam)
            actual=res.copy()
            actual[h.size:2*h.size]*=alpha
            rank=int(np.linalg.matrix_rank(actual))
            norm=int(np.linalg.matrix_rank(res))
            assert (rank,norm)==(low if alpha==0 else high,high),(case,alpha,rank,norm,low,high)
            gold=direct(s,w,h,y,c,alpha)
            err=error(gold,protocol(s,w,h,y,c,alpha,0.))
            assert err<1.e-10
            ranks.append(dict(case=list(case),alpha=alpha,rank=rank,normalized=norm,
                              expected=[low,high],error=err))
            if k%23==0 or (n,d,t,v,ell)==(3,2,5,10,2):
                check=autograd(s,w,h,y,c,alpha,u,lam)
                auto.append(dict(index=len(ranks)-1,error=float(np.max(np.abs(check-actual)))))
    for t,ell,exponent in product((1,2,3,4,5,6),(0,1,3),(0.,.5,1.,2.)):
        n,d=3,2
        s,w,h,y,c,_,_=fixture(rng,n,d,t,13,ell)
        for precision in (6,10,14,18,22,26):
            eps=2.**(-precision)
            a=eps**exponent
            gold=direct(s,w,h,y,c,a)
            err=error(gold,protocol(s,w,h,y,c,a,eps))
            coarse.append(dict(n=n,d=d,t=t,ell=ell,exponent=exponent,precision=precision,
                alpha=a,eps=eps,bits=leading_bits(n,d,t,ell,a,eps),ratio=err/eps))
    return dict(ranks=ranks,auto=auto,coarse=coarse,
             exact=max(z["error"] for z in ranks),max_auto=max(z["error"] for z in auto),
             max_ratio=max(z["ratio"] for z in coarse))
