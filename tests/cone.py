"""Sharp lower bound on the continuation probability for valid AdamW moments."""
import os
import unittest
import torch

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.transition import split,propose,reachable
from .transition import _run


class Domain(unittest.TestCase):
    def test_bound(self):
        torch.manual_seed(1416)
        errors=[]
        worst=[]
        adversarial=[]
        equalities=[]
        count=0
        def vec():
            return torch.randn(1024,dtype=torch.float64)
        for beta1,beta2 in ((.9,.999),(.95,.99),(.8,.92)):
            c,d=1.-beta1,1.-beta2
            cfg=dict(beta1=beta1,beta2=beta2)
            for t in (2,3,6,7,10,20,51,100,512):
                k,l=reachable(t,**cfg)
                oldk=reachable(t-1,**cfg)[0]
                # Tightness of the history cone by equality in Cauchy-Schwarz.
                j=torch.arange(t,dtype=torch.float64)
                gstar=(beta1/beta2)**j
                y=c*(beta1**j*gstar).sum()
                z=d*(beta2**j*gstar.square()).sum()
                equalities.append(abs(float(z-k*y.square())))
                theta,m,p,g=vec(),vec(),vec()*4.,vec()
                v=oldk*m.square()+torch.clamp_min(vec(),0.)*.1
                # An impossible continuation leaves a negative leading quadratic coefficient.
                self.assertLess(.99*l*d-k*c*c,0.)
                with self.assertRaises(ValueError):
                    split(theta,m,v,p,None,t,1-.99*l,True,cone=True,**cfg)
                for q in (l,l+.01*(1-l),l+.2*(1-l),l+.6*(1-l),.99):
                    f=1.-q
                    early=split(theta,m,v,p,None,t,f,True,cone=True,**cfg)
                    if q>l:
                        worst_g=k*c*(beta1*m-f*early[1])/(d*(q-l))
                    else:
                        worst_g=g
                    for obs in (g,torch.zeros_like(g),worst_g):
                        full=propose(theta,m,v,obs,t,**cfg)
                        late=split(theta,m,v,obs,p,t,f,False,cone=True,**cfg)
                        for a,b,z in zip(early,late,(*full,obs)):
                            errors.append(float((a*f+b*q-z).abs().max()))
                        for a in (early,late):
                            worst.append(float((k*a[1].square()-a[2]).max()))
                        count+=1
                    if q>l:
                        outside=(beta2*v-k/(q-l)*(beta1*m-f*early[1]).square())/f+1.e-4
                        unconstrained=(beta2*v+d*worst_g.square()-f*outside)/q
                        m_l=(beta1*m+c*worst_g-f*early[1])/q
                        adversarial.append(float((unconstrained-k*m_l.square()).max()))
        errors_record=dict(cases=count,max_error=max(errors),max_violation=max(0.,max(worst)),
                           cauchy_error=max(equalities),adversary_tests=len(adversarial),
                           worst_outside=max(adversarial),
                           threshold=[reachable(t)[1] for t in range(1,22)])
        print(errors_record,flush=True)
        self.assertLess(max(errors),1.e-9)
        self.assertLess(max(worst),1.e-12)
        self.assertLess(max(adversarial),-1.e-7)
        self.assertLess(max(equalities),1.e-12)
        self.assertGreater(reachable(6)[1],.25)
        self.assertLess(reachable(7)[1],.25)
        runtime.save("next/cone_checks.json",errors_record)

    def test_gpu(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(_run,"cone_160")
        data=read("next/cone_gpu.json")
        self.assertEqual(len(data),6)
        for r in data:
            self.assertEqual(max(r["domain_violations"].values()),0.)
            for k,x in r["methods"]["transition"].items():
                with self.subTest(seed=r["seed"],step=r["warmup"],stat=k):
                    self.assertLess(x["rel_l2"],.01)
                    self.assertGreater(x["cosine"],.9999)
