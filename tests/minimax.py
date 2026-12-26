"""Validate the all-long lower bound and the causal lift on unequal EOS patterns."""
import itertools
import unittest
import numpy as np
from threadpoolctl import threadpool_limits

from opd import runtime
from opd.analysis import read
from opd.minimax import plan,spectrum,lifted_bound,cutoff_lower,check_lower,experiments
from opd.transport import prefix_kernel


class Minimax(unittest.TestCase):
    @threadpool_limits.wrap(limits=1)
    def test_small(self):
        trials=[]
        for k,w in [(2,2),(3,3),(4,4),(5,5),(4,2),(6,3),(6,2),(8,4)]:
            low=(k+k//w)/2
            for c in (0.,.2,.6,.8,1.):
                t=low+(k-low)*c
                r=plan(k,w,t,tol=5.e-6,maxiter=350)
                self.assertLess(r["gap"],1.e-5)
                self.assertLess(abs(check_lower(r)-r["lower"]),1.e-8)
                if k==w:
                    self.assertAlmostEqual(cutoff_lower(k,t),r["upper"],delta=1.e-5)
                if c==0:
                    self.assertAlmostEqual(r["upper"],1.,places=6)
                if c==1:
                    self.assertAlmostEqual(r["upper"],0.,places=6)
                p,z=np.asarray(r["prob"]),np.asarray(r["rows"])
                self.assertLessEqual(abs(p@z-1/k).max(),1.e-7)
                self.assertAlmostEqual(lifted_bound([7]*k,p,z),r["upper"],places=7)
                self.assertLessEqual(r["residual"],1.e-7)
                trials.append({key:r[key] for key in ("prob","leverage","depth","upper","lower","residual","gap")})
        runtime.save("next/minimax_small.json",trials)
        self.assertEqual(len(trials),40)

    @threadpool_limits.wrap(limits=1)
    def test_design(self):
        pilot=read("next/pilot.json")
        original=read("next/transport.json")["transport"]
        baseline=read("next/spectral.json")["spectral"]
        plans=experiments(pilot,original,baseline)
        rows=0
        error=0.
        for key,x in plans.items():
            print(key,x["gap"],x["worst"],x["fit"]["mse"],x["validation"]["mse"],flush=True)
            self.assertLess(x["gap"],3.e-6)
            self.assertLessEqual(x["max_weight"],4.000001)
            self.assertLess(x["residual"],1.e-7)
            self.assertLessEqual(x["worst"],baseline["rho"]+1.e-8)
            self.assertAlmostEqual(x["rounds"],original["rounds"],places=6)
            p,z=np.asarray(x["prob"]),np.asarray(x["rows"])
            for lens in itertools.combinations_with_replacement(range(1,17),4):
                ct=np.minimum(2,np.maximum(0,np.asarray(lens)[:,None]-np.arange(8)*2)).sum(0)
                risk=lifted_bound(ct,p,z)
                error=max(error,risk-x["worst"])
                w=z@prefix_kernel(ct)
                self.assertLessEqual(abs(p@w-1.).max(),1.e-7)
                self.assertLessEqual(abs(w[p>0]@ct/ct.sum()-1.).max(),1.e-7)
                self.assertGreaterEqual(w.min(),-1.e-9)
                self.assertLessEqual(w.max(),4.000001)
                rows+=1
        self.assertLess(error,1.e-9)
        runtime.save("next/minimax.json",plans)
        runtime.save("next/minimax_checks.json",dict(lift_checks=rows,max_slack_error=error,
                     pilot_worst=float(spectrum(original["prob"],original["rows"])[0][-1])))
