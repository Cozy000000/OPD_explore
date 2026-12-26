"""An exact cost frontier between unrestricted bias and exact mean preservation.

gamma = lambda/(1+lambda) indexes MSE + lambda * squared bias.
gamma=1 is the separate exactly unbiased endpoint. The solved grid needs W>=K.
"""
import numpy as np

from .transport import schedule,deficit,prefix_kernel,risk_metrics


def cdf(k,eta,gamma):
    if k<2 or not 0.<=eta<=1. or not 0.<=gamma<=1.:
        raise ValueError("Expected K >= 2 and risk and bias parameters in [0,1]")
    r=np.arange(1.,k)
    return np.minimum(1.,eta*r/((k-r)+gamma*eta*r))


def closed(k,eta,gamma,stride=1):
    """Attain all necessary bounds simultaneously on an equally spaced grid."""
    p=np.diff(np.r_[0.,cdf(k,eta,gamma),1.])
    slope=(1.-gamma*eta)/k
    z=np.tril(np.full((k,k),slope),-1)
    z+=np.diag(1.-np.arange(k)*slope)
    rule=schedule(p,z,stride)
    rule.update(gamma=gamma,eta=eta)
    return rule


def calibrated(k,t,gamma,stride=1):
    """Minimize regularized risk subject to mean block cost <= t."""
    lo,hi=0.,1.
    def cost(x):
        return k-cdf(k,x,gamma).sum()
    if not cost(hi)-1.e-12<=t<=k:
        raise ValueError("Depth requires a risk outside [0,1]")
    for _ in range(80):
        eta=(lo+hi)/2.
        if cost(eta)>t:
            lo=eta
        else:
            hi=eta
    return closed(k,hi,gamma,stride)


def assess(s,counts=None):
    p=np.array(s["prob"])
    z=np.array(s["rows"])
    k=len(p)
    if counts is None:
        counts=np.ones(k)
    ct=np.array(counts,dtype=float)
    # B_j are row kernels on tokens. Entries of weights are relative to 1/N.
    weights=z@prefix_kernel(ct)
    d=(weights-1.)*np.sqrt(ct/ct.sum())[None,:]
    diff=p@d
    bias2=diff@diff
    cost=(d.T*p)@d
    def bound(c):
        return float(max(0.,np.linalg.eigvalsh((c+c.T)/2)[-1]))
    mse=bound(cost)
    gamma=s.get("gamma",0.)
    if gamma<1.:
        joint=bound(cost+(gamma/(1.-gamma))*np.outer(diff,diff))
    else:
        if bias2>1.e-17:
            raise ArithmeticError("Biased rule at the unbiased endpoint")
        joint=mse
    keep=p>0.
    live=ct>0.
    return dict(mse=mse,bias2=float(bias2),joint=joint,
                worst_tv=float(abs(p@weights-1.)@ct/(2.*ct.sum())),
                max_weight=float(weights[keep][:,live].max()),
                mean_error=float(abs(weights[keep]@ct/ct.sum()-1.).max()))


def frontier(pilot,original,guard,spectral):
    fit=[r for r in pilot if r["seed"] in (19,29)]
    valid=[r for r in pilot if r["seed"]==41]
    d=original["transport"]["rounds"]
    rules={}
    for name,gamma in (("unrestricted",0.),("penalty1",.5),("penalty4",.8),
                       ("penalty19",.95),("analytic",1.)):
        s=calibrated(4,d/64,gamma,64)
        rules[name]=s
    if abs(rules["analytic"]["eta"]-spectral["rho"])>1.e-9:
        raise ValueError("Unexpected disagreement at the unbiased endpoint")
    for name in ("power","matched","transport","minimax","robust"):
        plan=(guard if name in guard else original)[name]
        rules[name]=schedule(plan["prob"],plan["rows"],plan["stride"])
    for name,s in rules.items():
        s["validation"]=risk_metrics(valid,s)
        s["fit"]=risk_metrics(fit,s)
        s["bounds"]=assess(s)
        s["minimum_tv"]=deficit(s["prob"],4.)
    return rules
