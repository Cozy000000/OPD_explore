"""Moment formulas for a single optimizer boundary with independently sampled microbatches.

Use the same uniform draw across both ranks of each microbatch. Keep model
parameters fixed while accumulating. These functions need only Python.
"""
from math import fsum,sqrt

MEAN=64.*sum(1./sqrt(j) for j in range(1,5))
ENDS=(132,133,192,256)
MASS=(178.5-MEAN,MEAN-178.,.25,.25)


def _check(p):
    if not p or abs(fsum(p)-1.)>1.e-10 or not all(0.<=v<=1. for v in p):
        raise ValueError("Invalid categorical law")


def uniforms(size,rng):
    """One random uniform draw per stratum, then permute the microbatch assignments."""
    if type(size) is not int or size<1:
        raise ValueError("Need a positive integer accumulation count")
    vals=[(j+rng.random())/size for j in range(size)]
    rng.shuffle(vals)
    return vals


def strata(m,p=MASS):
    _check(p)
    if type(m) is not int or m<2:
        raise ValueError("Need at least two draws to pair strata")
    edges=[fsum(p[:j]) for j in range(len(p)+1)]
    edges[-1]=1.
    return [[max(0.,min(i+1.,m*b)-max(float(i),m*a))
                for a,b in zip(edges,edges[1:])] for i in range(m)]


def joint(m,p=MASS):
    """Distribution of the two stops at different slots after shuffling strata."""
    q=strata(m,p)
    return [[(m*m*a*b-fsum(r[i]*r[j] for r in q))/(m*(m-1))
             for j,b in enumerate(p)] for i,a in enumerate(p)]


def risks(g,m=4,p=MASS):
    """g is the unnormalized Gram matrix of errors in (microbatch, stop) order.

    Return two exact mean squared errors of the averaged gradient conditional
    on the m forced complete histories. The mean squared bias is common.
    """
    n=len(p)
    jnt=joint(m,p)
    if len(g)!=n*m or not all(len(r)==n*m for r in g):
        raise ValueError("Wrong Gram shape")
    same=fsum(g[t*n+i][t*n+i]*a for t in range(m) for i,a in enumerate(p))
    def pairs(joint_law,same_batch):
        return fsum(g[t*n+i][u*n+j]*v for t in range(m) for u in range(m) if (t==u)==same_batch
                    for i,row in enumerate(joint_law) for j,v in enumerate(row))
    product=[[a*b for b in p] for a in p]
    base=pairs(product,False)
    independent=(same+base)/(m*m)
    balanced=(same+pairs(jnt,False))/(m*m)
    bias=(pairs(product,True)+base)/(m*m)
    eps=1.e-11*max(1.,same)
    if bias < -eps or min(independent,balanced)<bias-eps or balanced>independent*m/(m-1)+eps:
        raise ArithmeticError("Invalid quadratic form or coupling bound")
    return dict(iid=max(0.,independent),stratified=max(0.,balanced),bias_squared=max(0.,bias))


def cost(m=4,p=MASS,h=ENDS):
    """Variance of the total planned rounds over an accumulation window."""
    z=strata(m,p)
    avg=fsum(a*b for a,b in zip(p,h))
    iid=m*fsum(a*(b-avg)**2 for a,b in zip(p,h))
    def variance(probs):
        a=fsum(b*r for b,r in zip(h,probs))
        return fsum(r*(b-a)**2 for b,r in zip(h,probs))
    sv=fsum(variance(row) for row in z)
    return dict(total=m*avg,iid_sd=sqrt(iid),stratified_sd=sqrt(sv),variance_drop=1.-sv/iid if iid else 0.)
