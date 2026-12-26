"""Independent TV linear programs, causal kernels, and a numerical convex certificate."""
import itertools
import unittest
import numpy as np

from opd import runtime
from opd.analysis import read
from opd.transport import deficit, tv_lp, power, prefix_kernel, experiments, ordinary


class Transport(unittest.TestCase):
    def test_deficit(self):
        rng=np.random.default_rng(12021)
        gaps=[]
        lifts=[]
        for k in range(2,11):
            for w in {1.,1.5,2.,3.,4.,float(k)}:
                start=int(np.ceil(k/w))-1
                for _ in range(12):
                    p=np.r_[np.zeros(start),rng.dirichlet(.6*np.ones(k-start))]
                    predicted=deficit(p,w)
                    value,m=tv_lp(p,w)
                    gaps.append(abs(value-predicted))
                    self.assertLessEqual(float(m.max()),1.+1e-9)
                    for lengths in [rng.integers(1,k+1,6),np.array([k]*3)]:
                        counts=np.array([sum(lengths>=j) for j in range(1,k+1)])
                        lift=prefix_kernel(counts)
                        lifted=m@lift
                        self.assertLess(np.max(lifted-w*p[:,None]),1.e-7)
                        tv=float(abs(lifted.sum(0)-1)@counts/sum(counts)/2.)
                        lifts.append(max(0.,tv-predicted))
                        if lengths.min()==k:
                            self.assertAlmostEqual(predicted,tv,places=7)
        self.assertLess(max(gaps),1.e-7)
        self.assertLess(max(lifts),1.e-7)
        with self.assertRaises(ValueError):
            deficit([.5,.5],1.)
        self.assertAlmostEqual(deficit(power(),4),1-2**(-.5)-.25)
        record=dict(programs=len(gaps),variable_or_full_checks=len(lifts),
                    max_gap=max(gaps),max_tv_violation=max(lifts),
                    power=[dict(k=k,alpha=a,deficit=deficit(power(k,a),k)) for k in (4,7,8)
                           for a in (.25,.5,1.)])
        runtime.save("next/deficits.json",record)

    def test_design(self):
        pilot=read("next/pilot.json")
        plans=experiments(pilot)
        for key,plan in plans.items():
            p,z=map(np.asarray,(plan["prob"],plan["rows"]))
            k=len(p)
            self.assertLess(abs(p.sum()-1.),1.e-8)
            self.assertLess(np.max(abs(np.triu(z,k=1))),1.e-12)
            self.assertLess(np.max(abs(z[p>0].sum(1)-1.)),1.e-7)
            if "certificate" not in plan:
                continue
            self.assertLess(plan["certificate"]["gap"],1.e-5)
            self.assertLess(plan["max_residual"],1.e-8)
            self.assertLess(np.max(abs(p@z-1/k)),1.e-8)
            self.assertLess(np.max(z),4./k+1.e-7)
            for lengths in itertools.product(range(1,k+1),repeat=3):
                counts=[sum(l>=i for l in lengths) for i in range(1,k+1)]
                m=z@prefix_kernel(counts)
                self.assertLess(float(abs(p@m-1).max()),1.e-7)
                self.assertGreaterEqual(float(m.min()),-1.e-9)
                self.assertLessEqual(float(m.max()),4.000001)
                np.testing.assert_allclose(m[p>0]@counts,sum(counts),atol=1e-6)
            print(key,plan["certificate"]["gap"],plan["validation"],flush=True)
        runtime.save("next/transport.json",plans)
