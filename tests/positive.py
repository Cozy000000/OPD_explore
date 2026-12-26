"""Independent raw-cell LP and token-space tests of positive causal weights."""
from itertools import product
from math import ceil
import unittest

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from opd import positive as z,runtime


class RawLP:
    """Unknowns are unnormalized flows from stopping rows to individual rounds."""
    def __init__(self,k,w,lam):
        self.k=k
        self.stops=np.arange(ceil(k/w),k+1)
        m=len(self.stops)
        n=int(m+self.stops.sum())
        eq=np.zeros((k+m,n))
        eq[:m,:m]=-np.eye(m)
        ub=np.zeros((2*(n-m),n))
        y=m
        for i,h in enumerate(self.stops):
            for j in range(h):
                eq[i,y]=1.
                eq[m+j,y]=1.
                r=2*(y-m)
                ub[r,[y,i]]=[1.,-w/k]
                ub[r+1,[y,i]]=[-1.,lam/h]
                y+=1
        self.depth=np.pad(self.stops.astype(float),(0,n-m))
        self.eq=eq
        self.b=np.r_[np.zeros(m),np.full(k,1./k)]
        self.ub=csr_matrix(ub)
        self.zero=np.zeros(len(ub))
    def solve(self,obj=0.,mu=None,law=None):
        eq=self.eq
        b=self.b
        if mu is not None:
            eq=np.vstack((eq,self.depth))
            b=np.r_[b,mu]
        if law is not None:
            eq=np.vstack((eq,np.eye(len(self.stops),len(self.depth))))
            b=np.r_[b,law]
        return linprog(obj+self.depth*0.,self.ub,self.zero,csr_matrix(eq),b,method="highs",
                       options={"primal_feasibility_tolerance":1.e-9,"dual_feasibility_tolerance":1.e-9})


def contract(rows,lens):
    """Compute the maximum risk in token coordinates, without the planner's block map."""
    positions=np.concatenate([np.arange(v) for v in lens])
    n=len(positions)
    w=np.zeros((len(rows),n))
    p=np.array([v.p for v in rows])
    floor=np.inf
    for i,row in enumerate(rows):
        mask=positions<row.cut
        short=[min(v,row.cut) for v in lens]
        r=np.array(z.token_weights(row,short))
        w[i,mask]=r[positions[mask]]
        floor=min(floor,w[i,mask].min()*mask.sum())
    x=np.sqrt(p[:,None]*n)*(w-1./n)
    risk=np.linalg.eigvalsh(x@x.T)[-1]
    return dict(risk=float(risk),floor=float(floor),cap=float(w.max()*n),
                mass=float(abs(w.sum(1)-1.).max()),bias=float(abs((p[:,None]*w).sum(0)*n-1).max()),
                trace=float(np.sum(x*x)))


class Visibility(unittest.TestCase):
    def test_flow(self):
        worst=dict(least=0.,visible=0.,normalization=0.)
        rng=np.random.default_rng(844301)
        n=means=feasible=checks=0
        for k in (2,3,4,5,6,7,8,10,12,16,21):
            for w,lam in product(sorted({1.,1.2,1.75,2.,2.8,4.,float(k),k+1.5}),
                                 (0.,.1,4/17,.5,.91,1.)):
                test=RawLP(k,w,lam)
                res=test.solve(test.depth)
                self.assertTrue(res.success)
                bound=z.least_mean(k,w,lam)
                worst["least"]=max(worst["least"],abs(bound-res.fun))
                n+=1
                for _ in range(3):
                    p=rng.dirichlet(np.ones(len(test.stops)))
                    h=test.stops
                    r=np.arange(k)[:,None]
                    need=1.-r[:,0]/k
                    suff=np.clip(np.minimum((h-r)*w/k,1.-lam*r/h),0.,1.)
                    valid=bool(np.min(suff@p-need)>=-1.e-9)
                    res=test.solve(law=p)
                    self.assertEqual(valid,res.success,(k,w,lam,p,res.message))
                    checks+=1
                    feasible+=int(valid)
                for mu in set([bound,bound+(k-bound)*.27,bound+(k-bound)*rng.random()]):
                    rows=z.plan(k,w,mu,lam)
                    self.assertEqual([r.cut for r in rows],sorted({r.cut for r in rows}))
                    worst["normalization"]=max(worst["normalization"],abs(sum(r.p for r in rows)-1.),
                                             abs(sum(r.cut*r.p for r in rows)-mu))
                    means+=1
                    for length in range(1,k):
                        res=test.solve(-np.minimum(length,test.depth),mu=mu)
                        self.assertTrue(res.success,(k,w,lam,mu,res.message))
                        actual=sum(row.p*min(length,row.cut) for row in rows)
                        worst["visible"]=max(worst["visible"],abs(res.fun+actual))
                        n+=1
        print(n,means,checks,feasible,worst,flush=True)
        self.assertLess(max(worst.values()),1.e-6)
        runtime.save("next/positive_lp.json",dict(lp=n,means=means,suffix=checks,feasible=feasible,worst=worst))

    def test_paths(self):
        rng=np.random.default_rng(6224)
        worst=dict(floor=0.,mass=0.,cap=0.,bias=0.,risk=0.)
        trials=0
        for k,w,lam in product((2,3,4,5,8,13,32,71,256),(1.,1.5,2.,2.31,4.,8.,79.),
                               (0.,.01,4/17,4/13,.4,.7,.96,1.)):
            mu=z.least_mean(k,w,lam)
            for depth in (mu,mu+(k-mu)*rng.random(),k):
                rows=z.plan(k,w,depth,lam)
                for lens in ([k]*2,[1,k],[1],rng.integers(1,k+1,size=7).tolist()):
                    r=contract(rows,lens)
                    worst["mass"]=max(worst["mass"],r["mass"])
                    worst["bias"]=max(worst["bias"],r["bias"])
                    worst["floor"]=max(worst["floor"],lam-r["floor"])
                    worst["cap"]=max(worst["cap"],r["cap"]-w)
                    worst["risk"]=max(worst["risk"],r["risk"]+lam-1.)
                    trials+=1
        print(trials,worst,flush=True)
        self.assertLess(max(worst.values()),1.e-8)
        runtime.save("next/positive_paths.json",dict(eos=trials,worst=worst))

    def test_sharp(self):
        cases=0
        err=0.
        for k in (4,8,9,16,32,65,128,256):
            for w in (2.,3.,4.,8.):
                for m in range(1,int(k/w)+1):
                    rho=(k-w*m)/(k-m)
                    mu=z.least_mean(k,w,rho)
                    rows=z.plan(k,w,mu,rho)
                    if rows[0].cut>k-m:
                        continue
                    v=contract(rows,[k])
                    err=max(err,abs(v["risk"]+rho-1.))
                    cases+=1
        print(cases,err,flush=True)
        self.assertLess(err,1.e-8)
        self.assertGreater(cases,300)
        runtime.save("next/positive_sharp.json",dict(cases=cases,error=err))

    def test_limits(self):
        mu=64.*sum(i**-.5 for i in range(1,5))
        self.assertEqual([r.cut for r in z.plan(256,4.,mu,0.)],[132,133,192,256])
        self.assertEqual([r.cut for r in z.plan(256,4.,mu,4/17)],[112,113,151,152,204,256])
        self.assertAlmostEqual(z.max_fraction(256,4.,mu),.39835772852634577)
        self.assertAlmostEqual(z.least_mean(256,4.,1.),256.)
        self.assertEqual(z.plan(1,4.,1.,0.)[0].terms,((1,1.),))
        for args in [(0,1.,0.,.2),(2,.1,2.,.7),(10,2.,8.,1.),(8,2.,9.,.4),
                     (8,2.,8.,-.1),(2,2.,float("nan"),.1)]:
            with self.assertRaises(ValueError):
                z.plan(*args)
