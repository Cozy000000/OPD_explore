"""Calibrate the frozen forward-KL message, then change the objective at fixed step count."""
from collections import Counter
from itertools import product
import unittest

from opd import runtime,direction_plan as p,direction_worker as launch
from opd.analysis import read


class Direction(unittest.TestCase):
    def test_0equations(self):
        import torch
        from opd import direction_kernel as kl
        torch.set_num_threads(1)
        rng=torch.Generator().manual_seed(59117)
        records=[]
        for n,d,w,v in product((1,7,32),(2,17),(4,25),(7,71,509)):
            def rand(*shape):
                return torch.randn(shape,generator=rng)
            x,y=rand(n,d),rand(n,w)
            s,t=rand(v,d)/d**.5,rand(v,w)/w**.5
            stats,grads=kl.baseline(x,y,s,t)
            z=x@s.T
            teacher=y@t.T
            prob,q=z.softmax(1),teacher.softmax(1)
            diff=z-teacher
            dx=(prob*(diff-(prob*diff).sum(1,keepdim=True)))@s
            err=[]
            for a in p.ALPHA.values():
                pred=a*dx+(1-a)*((prob-q)@s)
                target=a*grads[0]+(1-a)*grads[1]
                err.append(float((pred-target).abs().max()))
            entropy=-(q*teacher.log_softmax(1)).sum()
            for half in (False,True):
                raw=kl.packet(q@s,entropy,half)
                self.assertEqual(raw.nbytes,n*d*(2 if half else 4)+4)
                loss,g=kl.finish(x,(prob@s,z.logsumexp(1).sum()),raw,half)
                a=abs(float(loss-stats[:,1].mean()))
                b=float((g-grads[1]/n).abs().max())
                self.assertLess(max(a,b),.02 if half else 4.e-6)
                self.assertLess(max(err),5.e-6)
                records.append(dict(shape=[n,d,w,v],bytes=raw.nbytes,half=half,
                              loss_error=a,grad_error=b,direction_errors=err))
        self.assertEqual(len(records),72)
        print("CPU",len(records),max(v["grad_error"] for v in records if not v["half"]))
        runtime.save("next/directions/cpu.json",records)

    def test_0spec(self):
        self.assertEqual(len(read(p.ROOT/"cpu.json")),72)
        self.assertEqual(len(set(sum(map(list,p.SEEDS.values()),[]))),24)
        counts=Counter(p.route(i) for i in range(12))
        self.assertEqual(len(counts),6)
        self.assertEqual(set(counts.values()),{2})
        for n in p.SIZES:
            self.assertEqual(p.payload(n,"moment32"),p.payload(n,"roundtrip"))
            self.assertLess(p.payload(n,"moment16"),p.payload(n,"moment32"))
        for i in range(4):
            self.assertEqual(set(Counter(p.order(j)[i] for j in range(p.REPEATS)).values()),{3})
        spec=p.protocol()
        if (runtime.ROOT/p.PROTO).is_file():
            self.assertEqual(read(p.PROTO),spec)
        else:
            self.assertFalse(list(p.ROOT.glob("link_*.json")))
            self.assertFalse(list((p.ROOT/"train").glob("*.json")))
            runtime.save(p.PROTO,spec)

    def test_1gsm_link(self):
        launch.launch("gsm",-1)

    def test_2math_link(self):
        launch.launch("math",-1)

    def test_3a(self):
        launch.launch("gsm",0)

    def test_3b(self):
        launch.launch("math",0)

    def test_3c(self):
        launch.launch("gsm",1)

    def test_3d(self):
        launch.launch("math",1)

    def test_3e(self):
        launch.launch("gsm",2)

    def test_3f(self):
        launch.launch("math",2)

    def test_3g(self):
        launch.launch("gsm",3)

    def test_3h(self):
        launch.launch("math",3)

    def test_4gsm(self):
        launch.launch("gsm",4)

    def test_5math(self):
        launch.launch("math",4)

    def test_6summary(self):
        from opd import direction_results as r
        data=r.aggregate()
        self.assertEqual(data["fits"],72)
        self.assertEqual(data["training_steps"],14400)
        self.assertEqual(data["exchanges"],1152)
        self.assertEqual(data["answers"],36*(1319+1024))
        r.export(data)
        for k,x in data["tasks"].items():
            print(k,[(key,c["delta"],c["sign"]["holm"]) for key,c in x["primary"].items()],flush=True)
