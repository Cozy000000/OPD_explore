"""Integrate the schedule by token coefficients, independently of the edge costs."""
import itertools
import unittest

import numpy as np

from opd import runtime
from opd.analysis import read
from opd.horizon import Horizon
from opd.grid_search import select


def audit(lengths,cuts,cap):
    limit=cuts[-1][0]
    seen=0
    n=sum(lengths)
    s=Horizon(limit)
    rules=[]
    for c,f in cuts:
        nr=sum(min(l,c) for l in lengths)
        active=sum(l>c for l in lengths)
        rule=s.observe(c,nr,active,f)
        rules.append(rule)
        if rule.cdf>=1:
            break
    prob=np.array([r.mass for r in rules])
    coeff=np.array([[r.coeff(k) if k<=r.cut else 0. for k in range(1,limit+1)]
                    for r in rules])
    counts=np.array([sum(l>=k for l in lengths) for k in range(1,limit+1)])
    assert abs(prob.sum()-1.)<1.e-10
    assert coeff.min()>=0. and coeff.max()*n<=cap+1.e-10
    err=max(float(abs((prob@coeff)[counts>0]*n-1.).max()),
            float(abs(coeff@counts-1.).max()))
    return prob,coeff*n,err


class Grid(unittest.TestCase):
    def test_plans(self):
        pilot=read("next/pilot.json")
        output=select(pilot)
        self.assertEqual(output["choices"],22602)
        error=[]
        for name in ["reference","best","full","uniform4"]:
            result=output[name]
            for phase,ss in [("fit",(19,29)),("validation",(41,))]:
                risk=[]
                for r in pilot:
                    if r["seed"] not in ss:
                        continue
                    p,c,err=audit(r["lengths"],result[phase]["schedule"],4)
                    error.append(err)
                    z=c[:,::32]-1.
                    gram=np.asarray(r['gram'])
                    risk.append(p @ np.diag(z@gram@z.T)/gram.sum())
                self.assertAlmostEqual(float(np.mean(risk)),result[phase]['mse'],places=10)
        for l in (4,8,12):
            for lengths in itertools.product(range(1,l+1),repeat=3):
                for w in (2,4):
                    grid=[(l*j//w,j/w) for j in range(1,w+1)]
                    _,_,err=audit(lengths,grid,w)
                    error.append(err)
        output['checks']=dict(cases=len(error),max_error=max(error))
        self.assertLess(max(error),1e-10)
        runtime.save("next/grid.json",output)
