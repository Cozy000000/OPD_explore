"""Independent double-precision full-softmax checks for the small public reference."""
import unittest
from unittest.mock import patch

import torch
from opd import runtime
from opd.analysis import read
from opd import coverage_reference as ref
from opd.online import prefix_combination,Frontier


class Standalone(unittest.TestCase):
    def test_gradients(self):
        torch.manual_seed(6551)
        oracle=read("next/token_plans.json")["unit"]
        reference=[]
        integrals=0
        for j in range(24):
            n=1+j%9
            lengths=torch.randint(1,257,(n,))
            if j<8:
                lengths.fill_([1,132,133,134,191,192,193,256][j])
            elif j==8:
                lengths=torch.tensor([1,82,131,132,133,176,192,193,256])
            rows=torch.arange(256).expand(n,-1)
            full=rows<lengths[:,None]
            teacher=torch.randn(n,256,19,dtype=torch.double).log_softmax(-1)
            h=torch.randn(n,256,7,dtype=torch.double,requires_grad=True)
            w=torch.randn(19,7,dtype=torch.double,requires_grad=True)
            logp=(h@w.T).log_softmax(-1)
            per=(logp.exp()*(logp-teacher)).sum(-1)
            def measure(y):
                u,v=torch.autograd.grad(y,(h,w),retain_graph=True)
                return torch.cat((y.detach()[None],u.flatten(),v.flatten()))
            gold=measure(per[full].mean())
            out=torch.zeros_like(gold)
            matched=torch.zeros_like(gold)
            cumulative=0.
            covered=0.
            for t,(stop,p) in zip(oracle,ref.LAW,strict=True):
                self.assertAlmostEqual(t["p"],p,places=12)
                u=cumulative+p/2
                self.assertEqual(ref.sample_stop(u),t["cut"])
                self.assertEqual(Frontier("unit",7,0,u=u).target,stop)
                cumulative+=p
                active=full & (rows<stop)
                weight=ref.weights(active,stop)
                self.assertFalse(weight.requires_grad)
                self.assertAlmostEqual(weight.sum().item(),1.,places=12)
                self.assertTrue(weight.min()>=0)
                self.assertLessEqual(float(weight.max()*full.sum()),4.0000001)
                positions=rows[active]
                with patch("opd.online.dist.all_reduce", side_effect=lambda x:None):
                    gpu_formula=prefix_combination(positions,active.sum(),t["terms"])
                self.assertLess(float((weight[active]-gpu_formula.double()).abs().max()),1.e-7)
                masked=per.masked_fill(~active,float("nan"))
                out+=p*measure(ref.loss(masked,active,stop))
                matched+=p*measure(per[active].mean())
                covered+=p*int(active.sum())
                integrals+=1
            self.assertAlmostEqual(cumulative,1.,places=14)
            diff=(out-gold).abs()
            self.assertLess(float(diff.max()),1.e-11)
            reference.append(dict(lengths=lengths.tolist(),kl_error=float(diff[0]),
                               hidden_error=float(diff[1:1+h.numel()].max()),
                               head_error=float(diff[1+h.numel():].max()),
                               plain_error=float((matched-gold).abs().max()),observed=covered))
        self.assertGreater(max(z["plain_error"] for z in reference),1.e-4)
        metrics={k:max(z[k] for z in reference) for k in ("kl_error","hidden_error","head_error")}
        print(metrics,flush=True)
        runtime.save("next/coverage_reference.json",dict(checks=integrals,errors=metrics,tests=reference))

    def test_groups(self):
        n=torch.tensor([3,254,135,256,73,162])
        data=torch.arange(256)[None,:]<n[:,None]
        values=torch.linspace(-2.,3.,data.numel()).view_as(data).double()
        for h,_ in ref.LAW:
            mask=data.clone()
            mask[:,h:]=False
            goal=ref.loss(values,mask,h)
            group=object()
            def emulate(x,group):
                x.copy_(torch.tensor([mask[:,:t].sum() for t,_ in ref._terms(h)]))
            with patch.object(ref.dist,"all_reduce",side_effect=emulate),patch.object(
                    ref.dist,"get_world_size",return_value=2):
                for avg in (True,False):
                    pieces=[ref.loss(u,v,h,process_group=group,average_gradients=avg)
                            for u,v in zip(values.chunk(2),mask.chunk(2))]
                    self.assertAlmostEqual(float(sum(pieces)/(2 if avg else 1)),float(goal),places=12)
        with self.assertRaises(ValueError):
            ref.weights(data,132)
        with self.assertRaises(ValueError):
            ref.weights(torch.zeros_like(data),256)
        with self.assertRaises(ValueError):
            ref.weights(data.roll(1,1),256)
        with self.assertRaises(ValueError):
            ref.sample_stop(1.)
