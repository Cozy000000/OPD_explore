"""Teacher-only communication for a mixture of KL losses, in the high precision limit.

The student cannot influence the message. Reference routines use rounded
floats so that the arithmetic can be checked without an entropy coder.
"""
import math
import numpy as np
from .kl_orientation import cases,dimensions,direct,error,fixture,prob,recover,terms


def leading(n,d,t,k,alpha,eps):
    if not 0<eps<1 or not 0<=alpha<=1:
        raise ValueError("Invalid precision or mixing weight")
    low=dimensions(n,d,t,k)[0]
    return low*math.log2(1/eps)+(n*t-low)*math.log2(max(1.,alpha/eps))


def moments(s,t,y,c):
    a=y@t.T
    q,z=prob(a)
    return q@s,c@((q*a).sum(1)-z)


def encode(s,t,y,c,alpha,eps):
    """Return a message computed using only public quantities and the teacher input."""
    n,w=y.shape
    scaled=lambda x,step:np.rint(x/step)*step if step else x
    if w<=s.shape[1] or alpha==1. or (eps==0. and alpha>0.):
        return (scaled(y,eps),)
    # Pure forward KL uses no coarse message, including at eps=0.
    if alpha<=eps:
        return (None,*(scaled(x,eps) for x in moments(s,t,y,c)))
    proxy=scaled(y,eps/alpha)
    exact=moments(s,t,y,c)
    reference=moments(s,t,proxy,c)
    return (proxy,*(scaled(a-b,eps) for a,b in zip(exact,reference,strict=True)))


def decode(s,t,h,c,alpha,msg):
    if len(msg)==1:
        return direct(s,t,h,msg[0],c,alpha)
    proxy,m,r=msg
    if proxy is None:
        proxy=np.zeros((len(h),t.shape[1]))
    else:
        m0,r0=moments(s,t,proxy,c)
        m,r=m+m0,r+r0
    _,_,mr,rr=terms(s,t,h,proxy,c)
    return recover(s,h,c,alpha,(1-alpha)*m+alpha*mr,(1-alpha)*r+alpha*rr)


def coefficients(s,t,y,c,alpha):
    m,r=moments(s,t,y,c)
    _,z=prob(y@t.T)
    return np.r_[(1-alpha)*m.ravel(),(1-alpha)*r+alpha*(c@z),alpha*y.ravel()]


def evaluation(s,t,h,c):
    """Matrix Psi(h) on an unrestricted coefficient vector, including entropy."""
    n,d=h.shape
    w=t.shape[1]
    k=len(c)
    z=h@s.T
    p,_=prob(z)
    a=np.eye(n*d+k,n*d+k+n*w)
    for i in range(n):
        q=slice(n*d+k+i*w,n*d+k+(i+1)*w)
        b=(s.T*p[i])@(t-p[i]@t)
        a[i*d:(i+1)*d,q]=b
        a[n*d:,q]=np.outer(c[:,i],h[i]@b-p[i]@t)
    return a


def evaluate():
    rng=np.random.default_rng(10103)
    stack=[]
    tests=[]
    for case in cases():
        n,d,w,v,k=case
        s,t,h,y,c,_,_=fixture(rng,*case)
        dim=n*d+k+n*w
        mats=[evaluation(s,t,rng.normal(size=h.shape),c) for _ in range(2*w+5)]
        singular=np.linalg.svd(np.vstack(mats),compute_uv=False)
        rank=int(np.linalg.matrix_rank(np.vstack(mats)))
        assert rank==dim,(case,rank,dim)
        matrix=evaluation(s,t,h,c)
        worst=0.
        for a in (0.,2.**-16,.5,1.):
            value=matrix@coefficients(s,t,y,c,a)
            out=recover(s,h,c,a,value[:n*d].reshape(n,d),value[n*d:])
            gold=direct(s,t,h,y,c,a)
            worst=max(worst,error(gold,out),error(gold,decode(s,t,h,c,a,encode(s,t,y,c,a,0.))))
        stack.append(dict(case=list(case),rank=rank,queries=len(mats),minimum=float(singular[-1]),error=worst))
        if n==3 and d==2 and v==10:
            # Reuse each one-way transcript for independent private student inputs.
            probes=[h,rng.normal(size=h.shape),-h]
            for p in (6,14,22):
                eps=2.**-p
                for a in (0.,eps*eps,eps,eps**.5,.25,1.):
                    data=encode(s,t,y,c,a,eps)
                    err=max(error(direct(s,t,x,y,c,a),decode(s,t,x,c,a,data)) for x in probes)
                    tests.append(dict(case=list(case),alpha=a,eps=eps,bits=leading(n,d,w,k,a,eps),ratio=err/eps))
    return dict(stack=stack,tests=tests,max_error=max(row["error"] for row in stack),
                max_ratio=max(row["ratio"] for row in tests))
