"""Verify the coupling by independent tuple enumeration, then measure its Gram form."""
from itertools import product,permutations
from math import fsum,prod,factorial
import os
import random
import unittest
import numpy as np

from opd import runtime,strata as z,strata_trial as a,strata_report as report
from opd.analysis import read
from opd.coverage_reference import LAW,sample_stop
from opd.distributed import launch
from opd.study_check import accumulation_errors


def enumerate_expectation(errors,prob):
    m,n,_=errors.shape
    q=np.asarray(z.strata(m,prob))
    cases=list(product(range(n),repeat=m))
    independent=np.array([prod(prob[j] for j in h) for h in cases])
    stratified=np.zeros(len(cases))
    for order in permutations(range(m)):
        stratified+=np.array([prod(q[i,j] for i,j in zip(order,h)) for h in cases])/factorial(m)
    vectors=np.array([errors[range(m),case,:].mean(0) for case in cases])
    assert abs(stratified.sum()-1.)<1.e-10
    np.testing.assert_allclose(stratified@vectors,independent@vectors,atol=1.e-12)
    return independent@(vectors**2).sum(1),stratified@(vectors**2).sum(1),np.linalg.norm(independent@vectors)**2


class Accumulation(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0identity(self):
        data=np.random.default_rng(4713)
        worst=0.
        count=0
        for m in (2,3,4,5):
            for n in (2,3,4):
                if (m,n)==(5,4):
                    continue
                for j in range(8):
                    p=z.MASS if n==4 and not j else tuple(data.dirichlet(np.ones(n)))
                    x=data.normal(size=(m,n,5))
                    u=data.normal(size=(m,n,1))
                    x+=u
                    q=x.reshape(m*n,-1)
                    result=z.risks(q@q.T,m,p)
                    check=enumerate_expectation(x,p)
                    e=max(abs(c-d) for c,d in zip(result.values(),check))
                    worst=max(worst,e)
                    self.assertLess(e,1.e-10)
                    if m==4 and n==4 and not j:
                        np.testing.assert_allclose(accumulation_errors(q@q.T),check[:2],rtol=1.e-10)
                    count+=1
        for b,balanced in [([1,1,-1,-1],1.),([1]*4,0.)]:
            e=np.outer(b,[-1.,-1.,-1.,3.]).reshape(-1)
            g=z.risks(np.outer(e,e))
            self.assertAlmostEqual(g["iid"],.75)
            self.assertAlmostEqual(g["stratified"],balanced)
        self.assertEqual(tuple(zip(z.ENDS,z.MASS)),LAW)
        rng=random.Random(4701)
        for j in range(4096):
            vals=z.uniforms(4,rng)
            self.assertEqual(sorted(int(x*4) for x in vals),[0,1,2,3])
            self.assertIn(sum(sample_stop(x) for x in vals),(712,713))
        h=z.cost()
        frac=h["total"]-712
        self.assertAlmostEqual(h["stratified_sd"]**2,frac*(1.-frac))
        print("Independent enumeration",count,worst,h,flush=True)
        runtime.save("next/accumulation_checks.json",dict(test_cases=count,max_error=worst,cost=h))

    def test_0protocol(self):
        self.assertTrue((a.BASE/"accumulation_checks.json").is_file())
        spec=a.protocol()
        all_seeds=[x for task in a.TASKS for group in spec["random"][task] for x in group]
        self.assertEqual(len(set(all_seeds)),96)
        for k in ("unitmean","l2"):
            from opd.online import cover_policy
            law=sorted((r["cut"],r["p"]) for r in cover_policy(k))
            np.testing.assert_allclose(law,LAW,rtol=0.,atol=1.e-9)
        path=a.FILE+"protocol.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(spec,read(path))
        else:
            self.assertFalse(any((runtime.ROOT/(a.FILE+k+".json")).is_file() for k in a.TASKS))
            runtime.save(path,spec)

    def test_1gsm(self):
        self.test_0protocol()
        launch(a.run,"gsm")
        g=report.analyze("gsm")
        self.assertEqual(g["micro"],96)
        print(g["stages"],flush=True)

    def test_2math(self):
        self.test_0protocol()
        launch(a.run,"math")
        g=report.snapshot()
        self.assertTrue(g["complete"])
        self.assertEqual(g["tasks"]["math"]["micro"],96)
        print(g["tasks"]["math"]["stages"],flush=True)
        report.export(g)
        runtime.save(a.FILE+"summary.json",g)
