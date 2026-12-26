"""Projection, trace lower bound, exact mean, gradients and the held-out GPU protocol."""
import itertools
import unittest
import numpy as np
import torch

from opd import runtime
from opd.analysis import read
from opd import balance as b,coverage_reference as ref
from opd.online import Frontier


class Controls(unittest.TestCase):
    def test_protocol(self):
        plan=b.protocol()
        path="next/balance_protocol.json"
        if (runtime.ROOT/path).exists():
            self.assertEqual(read(path),plan)
        else:
            for name in (*b.TASKS,"speed"):
                self.assertFalse((b.ROOT/f"balance_{name}.json").exists())
            runtime.save(path,plan)
        for u in (0.,.32,.52,.79,.999999):
            self.assertEqual(Frontier("unit",1,0,u=u).target,Frontier("l2",1,0,u=u).target)
        self.assertFalse(set(b.TRIAL)&set(b.TIMED))
        self.assertEqual(len(set(b.TRIAL+b.TIMED)),16)
        self.assertLess(max(abs(b.PROB-np.array([r["p"] for r in read("next/token_plans.json")["unit"]]))),1.e-12)

    def test_projection(self):
        tests=list(itertools.combinations_with_replacement(
            [1,44,120,131,132,133,134,159,191,192,193,226,255,256],3))
        rng=np.random.default_rng(241223)
        tests.extend([rng.integers(k,257,size=32).tolist() for k in (1,125,185) for _ in range(128)])
        tests.extend([[j] for j in range(1,257)])
        maximum=dict(mean=0.,bisection=0.,mass=0.,cap=0.,trace_delta=0.)
        clipped=decreased=0
        for lengths in tests:
            z,d=b.solve(lengths)
            clipped+=int(d["clipped"])
            decreased+=d["l2"]["trace"]<d["unit"]["trace"]-1.e-12
            seq=torch.tensor(lengths)
            position=torch.arange(256).expand(len(seq),256)
            active=position<seq[:,None]
            avg=torch.zeros_like(position,dtype=torch.double)
            for i,(h,p) in enumerate(ref.LAW):
                seen=active&(position<h)
                w=ref.weights(seen,h,balanced=True)
                g=torch.bucketize(position[seen],torch.tensor([132,133,192]),right=True)
                maximum["bisection"]=max(maximum["bisection"],float(abs(w[seen]-torch.tensor(z[i])[g]).max()))
                maximum["mass"]=max(maximum["mass"],abs(float(w.sum())-1.))
                maximum["cap"]=max(maximum["cap"],float(w.max()*sum(lengths))-4.)
                self.assertTrue(torch.all(w>=0))
                avg+=p*w
            maximum["mean"]=max(maximum["mean"],float(abs(avg*sum(lengths)-active.double()).max()))
            maximum["trace_delta"]=max(maximum["trace_delta"],d["l2"]["trace"]-d["unit"]["trace"])
        self.assertLess(max(maximum.values()),5.e-10)
        self.assertTrue(0<clipped<len(tests))
        self.assertGreater(decreased,100)
        # Very different tails with identical prefix through the third stop.
        x,y=[b.solve(l)[0] for l in ([192,193,199,40,149],[256,241,231,40,149])]
        np.testing.assert_array_equal(x[:3],y[:3])
        with self.assertRaises(ValueError):
            b.solve([257])
        results=dict(paths=len(tests),branches=4*len(tests),clips=clipped,
                     improved=decreased,errors=maximum,replay=b.length_replay())
        print(results,flush=True)
        runtime.save("next/balance_checks.json",results)

    def test_gradient(self):
        torch.manual_seed(20261224)
        stats=[]
        for batch in range(24):
            lengths=torch.randint(1,257,(7,))
            if batch<6:
                lengths.fill_([132,133,191,192,193,256][batch])
            if batch>=18:
                lengths[:5]=torch.randint(192,257,(5,))
            positions=torch.arange(256)[None,:]
            active=positions<lengths[:,None]
            h=torch.randn(len(lengths),256,7,dtype=torch.double,requires_grad=True)
            W=torch.randn(19,7,dtype=torch.double,requires_grad=True)
            target=torch.randn(len(lengths),256,19,dtype=torch.double).log_softmax(-1)
            p=(h@W.T).log_softmax(-1)
            kl=(p.exp()*(p-target)).sum(-1)
            def values(l):
                dh,dw=torch.autograd.grad(l,(h,W),retain_graph=True)
                return (l.detach(),dh,dw)
            truth=values(kl[active].mean())
            avg=[torch.zeros_like(x) for x in truth]
            for cut,prob in ref.LAW:
                valid=active&(positions<cut)
                val=ref.loss(kl.masked_fill(~valid,float("nan")),valid,cut,balanced=True)
                for dest,x in zip(avg,values(val)):
                    dest+=prob*x
            stats.append([float((x-y).abs().max()) for x,y in zip(truth,avg)])
        peak=np.max(stats,axis=0)
        self.assertLess(max(peak),5.e-12)
        runtime.save("next/balance_autograd.json",dict(positions=256,classes=19,cases=len(stats),
            branches=4*len(stats),fields=["kl","hidden","head"],max_abs=peak.tolist(),errors=stats))
