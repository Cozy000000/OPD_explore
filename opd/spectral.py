"""Causal stopping with a pathwise bound on MSE / population token variance.

No teacher scores or future EOS are used by the schedule. The risk parameter
rho is the fraction of the total token variance, not a relative error target.
"""
from itertools import combinations

import numpy as np

from .horizon import Horizon


def cutoff(cuts,step,n,alive,rho,cap=None):
    """Largest cumulative probability for the simultaneous telescope on this grid."""
    if (not 0.<rho<=1. or not n or n<alive*step or step not in cuts or
        alive<0 or (cap is not None and cuts[0]*cap<cuts[-1])):
        raise ValueError("Infeasible checkpoint, risk or leverage")
    if not alive or step==cuts[-1]:
        return 1.
    upper=n+(cuts[-1]-step)*alive
    if cap is None:
        return rho*n/(upper-(1.-rho)*n)
    # Longest admissible continuation makes both constraints tightest.
    inv=1.
    for i in range(len(cuts)-1,cuts.index(step),-1):
        before=n+(cuts[i-1]-step)*alive
        after=n+(cuts[i]-step)*alive
        inv=max(inv*after/before,inv+upper*(after-before)/(rho*before*after),
                inv/(1.-upper/(cap*after)))
    return 1./inv


def integrate(lengths,cuts,rho,cap=None,*,adaptive=True):
    """Offline reference. Online use requires only cutoff and Horizon.observe."""
    state=Horizon(cuts[-1])
    for step in cuts:
        n=sum(min(step,k) for k in lengths)
        a=sum(k>step for k in lengths)
        f=(cutoff(cuts,step,n,a,rho,cap) if adaptive else
           cutoff(cuts,step,step,1,rho,cap))
        rule=state.observe(step,n,a,f)
        if rule.mass>0.:
            yield rule
        if rule.cdf>=1.:
            return


def _batch(rows):
    lengths=np.array([r["lengths"] for r in rows],dtype=np.int64)
    gram=np.array([r["gram"] for r in rows])
    gram/=gram.sum((1,2))[:,None,None]
    return lengths,gram,rows[0]["stride"]


def metric(batch,cuts,rho,cap=4,adaptive=True):
    """Vectorized pilot calculation via prefix sums and the variance identity."""
    lens,gram,stride=batch
    cuts=np.array(cuts)
    k=len(cuts)
    assert not np.any(cuts%stride) and cuts[-1]==gram.shape[-1]*stride
    counts=np.minimum(lens[:,:,None],cuts).sum(1).astype(float)
    alive=(lens[:,:,None]>cuts).sum(1)
    cdf=np.ones_like(counts)
    if adaptive:
        n,a=counts,alive
    else:
        n,a=cuts[None,:],np.ones((1,k))
    for j in range(k-1):
        inv=np.ones(len(n))
        upper=n[:,j]+(cuts[-1]-cuts[j])*a[:,j]
        for i in range(k-1,j,-1):
            before=n[:,j]+(cuts[i-1]-cuts[j])*a[:,j]
            after=n[:,j]+(cuts[i]-cuts[j])*a[:,j]
            inv=np.maximum(inv*after/before,
                           np.maximum(inv+upper*(after-before)/(rho*before*after),
                                      inv/(1.-upper/(cap*after))))
        cdf[:,j]=np.where(alive[:,j]==0,1.,1./inv)
    mass=np.diff(cdf,axis=1,prepend=0.)
    nrel=counts[:,-1:]/counts
    prefix=nrel[:,:,None]*(np.arange(gram.shape[-1])*stride<cuts[:,None])
    diff=np.diff(prefix,axis=1)
    dist=(diff@gram*diff).sum(-1)
    m2=np.divide(cdf[:,1:]*cdf[:,:-1]*dist,mass[:,1:],
                 out=np.zeros_like(dist),where=mass[:,1:]>0.)
    rounds=(mass*np.minimum(cuts,lens.max(1,keepdims=True))).sum(1)
    tokens=(mass*counts).sum(1)
    return dict(mse=float(m2.sum(1).mean()),rounds=float(rounds.mean()),
                tokens=float(tokens.mean()),tokens_per_round=float(tokens.mean()/rounds.mean()),
                probabilities=mass.mean(0).tolist())


def fit(rows,depth,*,adaptive=True,grid=None,cap=4):
    """Choose the minimum pilot MSE with a fixed expected decoding depth."""
    from scipy.optimize import brentq
    train=_batch([r for r in rows if r["seed"] in (19,29)])
    valid=_batch([r for r in rows if r["seed"]==41])
    assert len(train[0])==16 and len(valid[0])==8
    candidates=[]
    if grid is None:
        nodes=range(64,256,32)
        grids=[p+(256,) for i in range(1,len(nodes)+1) for p in combinations(nodes,i)]
    else:
        grids=[grid]
    for cuts in grids:
        def loss(x):
            return metric(train,cuts,x,cap,adaptive)["rounds"]-depth
        if loss(1.)>1.e-9 or loss(1.e-6)<0:
            continue
        rho=brentq(loss,1.e-6,1.) if loss(1.)<0. else 1.
        data=metric(train,cuts,rho,cap,adaptive)
        candidates.append((data['mse'],cuts,rho,data))
    if not candidates:
        raise ValueError("No grid realizes this budget")
    _,cuts,rho,data=min(candidates)
    return dict(cuts=cuts,rho=rho,cap=cap,adaptive=adaptive,grids=len(grids),
                feasible=len(candidates),depth=depth,fit=data,
                validation=metric(valid,cuts,rho,cap,adaptive))


def experiments(pilot):
    from .transport import power
    depth=float(64*np.arange(1,5)@power())
    result={"spectral":fit(pilot,depth,adaptive=False,grid=(64,128,192,256)),
            "adaptive":fit(pilot,depth),"guarded":fit(pilot,192.)}
    for name,s in result.items():
        s["worst_rounds"]=sum(r.cut*r.mass for r in integrate(
            [256],s["cuts"],s["rho"],s["cap"],adaptive=s["adaptive"]))
    return result
