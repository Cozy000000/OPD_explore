"""Exact small path adversaries and an independent pilot check."""
import itertools
import unittest

import numpy as np
from scipy.optimize import linprog

from opd import runtime
from opd.analysis import read
from opd.spectral import cutoff,integrate,experiments


def inspect_path(lengths,cuts,rho,cap,adaptive):
    st=list(integrate(lengths,cuts,rho,cap,adaptive=adaptive))
    pos=np.array([j+1 for l in lengths for j in range(l)])
    n=len(pos)
    p=np.array([r.mass for r in st])
    w=np.array([np.where(pos>r.cut,0.,np.where(
        pos<=r.previous_cut,r.old,r.new)) for r in st])
    err=max(abs(p.sum()-1.),float(abs(w.sum(1)-1.).max()),
            float(abs(p@w-1./n).max()),float(-w.min()))
    lev=float((w*np.array([r.upper for r in st])[:,None]).max())
    # Test arbitrary real gradient signals by the largest eigenvalue of
    # the covariance relative to the uniform population second moment.
    c=(w-1./n)*p[:,None]**.5
    eig=float(np.linalg.eigvalsh(n*c@c.T)[-1])
    # For a block-constant signal the variance ratio is a weighted average
    # of the successive inverse-CDF slopes, so every maximum is attainable.
    ratios=[n*(1./x.seen-1./y.seen)/(1./x.cdf-1./y.cdf)
            for x,y in zip(st,st[1:])]
    slope=max([0.]+ratios)
    return max(err,abs(eig-slope)),lev,eig


def lp(cuts,index,n,alive,rho,cap):
    """Maximize this prefix's CDF via independent LP in 1/F on a longest extension."""
    left=cuts[index:]
    ns=np.array([n+(s-left[0])*alive for s in left])
    u=ns[-1]
    rows,rhs=[],[]
    for j in range(1,len(left)):
        a=np.zeros(len(left))
        a[j-1]=-1.
        a[j]=1.
        rows.append(a.copy())
        rhs.append(-u*(1./ns[j-1]-1./ns[j])/rho)
        rows.append(a*np.where(np.arange(len(left))==j,ns[j]/ns[j-1],1.))
        rhs.append(0.)
        if cap:
            a[j-1]*=1.-u/(cap*ns[j])
            rows.append(a.copy())
            rhs.append(0.)
    opt=linprog(np.eye(len(left))[0],A_ub=rows,b_ub=rhs,
               bounds=[(1,None)]*(len(left)-1)+[(1,1)],method="highs")
    if not opt.success:
        raise ValueError(opt.message)
    return 1/opt.fun


class Spectral(unittest.TestCase):
    def test_bound(self):
        tests=0
        worst=dict(error=0.,leverage=0.,risk=0.,equality=0.,lp=0.)
        points=set()
        for limit in (3,4,6,8):
            for cap in (None,2,4):
                start=1 if cap is None else int(np.ceil(limit/cap))
                for stride in (1,2):
                    cuts=tuple(range(start,limit,stride))+(limit,)
                    for rho in (.07,.42,1.):
                        for lengths in itertools.product(range(1,limit+1),repeat=3):
                            for adaptive in (True,False):
                                err,lev,risk=inspect_path(lengths,cuts,rho,cap,adaptive)
                                worst["risk"]=max(worst["risk"],risk-rho)
                                worst["error"]=max(worst["error"],err)
                                if cap is not None:
                                    worst["leverage"]=max(worst["leverage"],lev-cap)
                                if cap is None and min(lengths)==limit:
                                    worst["equality"]=max(worst["equality"],abs(risk-rho))
                                tests+=1
                            if lengths[0]!=1:
                                continue
                            for i,s in enumerate(cuts[:-1]):
                                n=sum(min(k,s) for k in lengths)
                                a=sum(k>s for k in lengths)
                                if a>0:
                                    points.add((cuts,i,n,a,rho,cap))
        for cuts,i,n,a,rho,cap in points:
            bound=cutoff(cuts,cuts[i],n,a,rho,cap)
            direct=lp(cuts,i,n,a,rho,cap)
            worst["lp"]=max(worst["lp"],abs(bound-direct))
        print(tests,len(points),worst,flush=True)
        self.assertLess(max(worst.values()),1.e-8)
        runtime.save("next/spectral_checks.json",dict(paths=tests,lp=len(points),maxima=worst))

    def test_fit(self):
        pilot=read("next/pilot.json")
        plans=experiments(pilot)
        for name,c in plans.items():
            print(name,c["cuts"],c["rho"],c["fit"],c["validation"],flush=True)
            for subset,seeds in (("fit",(19,29)),("validation",(41,))):
                data=[]
                for r in pilot:
                    if r["seed"] not in seeds:
                        continue
                    g=np.array(r["gram"])
                    counts=np.array(r["counts"])
                    n=counts.sum()
                    mse=rounds=tokens=0.
                    for s in integrate(r["lengths"],c["cuts"],c["rho"],c["cap"],
                                       adaptive=c["adaptive"]):
                        w=np.array([s.coeff(j+1) if j<s.cut else 0.
                                    for j in range(0,256,32)])
                        delta=n*w-1.
                        mse+=s.mass*(delta@g@delta)/g.sum()
                        self.assertAlmostEqual(w@counts,1.)
                        self.assertLessEqual(n*w.max(),c["cap"]+1.e-9)
                        rounds+=s.mass*min(max(r["lengths"]),s.cut)
                        tokens+=s.mass*s.seen
                    data.append([mse,rounds,tokens])
                np.testing.assert_allclose(np.mean(data,0),
                       [c[subset][s] for s in ("mse","rounds","tokens")],atol=1.e-9)
            self.assertAlmostEqual(c["depth"],c["fit"]["rounds"])
        runtime.save("next/spectral.json",plans)
