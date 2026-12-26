"""Check the sharp regularized-bias bound by an independent indicator basis calculation."""
import itertools
import unittest
import numpy as np
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from opd import runtime
from opd.analysis import read
from opd.bias_tradeoff import assess,closed,cdf,frontier


class BiasTradeoff(unittest.TestCase):
    @threadpool_limits.wrap(limits=1)
    def test_extremes(self):
        errors=[]
        excess=[]
        first_order=[]
        trials=0
        lifts=0
        adversary=0
        for k in range(2,11):
            x=np.arange(1,k)/k
            h=np.tri(k-1,k)
            centered=h-x[:,None]
            gram=centered@centered.T/k
            for gamma in (0.,.1,.5,.8,.95,.999,1.):
                for eta in (0.,.05,.2,.49,.75,.9,1.):
                    law=closed(k,eta,gamma)
                    p,z=np.array(law["prob"]),np.array(law["rows"])
                    self.assertLess(abs(p.sum()-1.),1.e-10)
                    self.assertGreaterEqual(p.min(),0.)
                    self.assertGreaterEqual(z.min(),0.)
                    self.assertLess(abs(z.sum(1)-1.).max(),1.e-10)
                    self.assertTrue(np.all(np.triu(z,1)==0.))
                    # Every scalar vector is a constant + prefix indicators.
                    err=z@centered.T
                    mean=p@err
                    risk=(err.T*p)@err
                    if gamma<1.:
                        risk+=gamma/(1.-gamma)*np.outer(mean,mean)
                    else:
                        errors.append(abs(mean).max())
                    f=cdf(k,eta,gamma)
                    # Use the divided form only for finite penalties. With gamma=1
                    # and these unsaturated cuts, the denominator is also positive.
                    w=f/(1.-gamma*f)
                    observed=(1-x[:,None])*(1-x[None,:])*np.minimum.outer(w,w)
                    errors.append(float(abs(observed-risk).max()))
                    excess.append(float(np.linalg.eigvalsh(risk-eta*gram)[-1]))
                    errors.append(abs(assess(law)["joint"]-eta))
                    trials+=1
                    for q,s in zip(x,f):
                        if s>=1-1.e-10:
                            continue
                        fbad=s+.01*(1.-s)
                        u=1.-q
                        if gamma<1:
                            def value(v):
                                return fbad*u*u+(1-fbad)*v*v+gamma/(1-gamma)*(fbad*u+(1-fbad)*v)**2
                            opt=minimize_scalar(value,bracket=(-1.,1.))
                            val=opt.fun
                        else:
                            # Unbiased long-branch error forced by the mean.
                            val=fbad*u*u/(1.-fbad)
                        first_order.append(abs(val-fbad*u*u/(1.-gamma*fbad)))
                        self.assertGreater(val,eta*q*(1-q))
                        adversary+=1
                    for lens in itertools.combinations_with_replacement(range(1,k+1),3):
                        ct=[sum(i>=j for i in lens) for j in range(1,k+1)]
                        d=assess(law,ct)
                        excess.append(d["joint"]-eta)
                        self.assertLessEqual(d["max_weight"],k+1.e-8)
                        self.assertLess(d["mean_error"],1.e-8)
                        lifts+=1
        self.assertLess(max(errors),1.e-10)
        self.assertLess(max(excess),1.e-9)
        self.assertLess(max(first_order),1.e-9)
        result=dict(policies=trials,variable_checks=lifts,infeasible_tests=adversary,
                    max_equality=float(max(errors)),max_excess=float(max(excess)),
                    max_lower_gap=float(max(first_order)))
        print(result,flush=True)
        runtime.save("next/bias_checks.json",result)

    def test_solutions(self):
        r=frontier(read("next/pilot.json"),read("next/transport.json"),
                   read("next/minimax.json"),read("next/spectral.json")["spectral"])
        for name,plan in r.items():
            b=plan["bounds"]
            self.assertAlmostEqual(plan["rounds"],r["analytic"]["rounds"],places=6)
            self.assertLessEqual(plan["minimum_tv"],b["worst_tv"]+1.e-8)
            self.assertLess(b["max_weight"],4.000001)
            self.assertLess(b["mean_error"],1.e-8)
            if "gamma" in plan:
                self.assertAlmostEqual(b["joint"],plan["eta"],places=8)
            print(name,[round(b[key],5) for key in ("worst_tv","mse","joint")],
                  round(plan["validation"]["mse"],6),flush=True)
        runtime.save("next/bias_laws.json",r)
