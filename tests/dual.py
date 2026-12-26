"""Dual-sided exact LM-head calls on current sampled prefixes."""
from collections import Counter
import unittest

from opd import runtime,dual_plan as p,dual_worker as worker
from opd.analysis import read


class Concurrent(unittest.TestCase):
    def test_0equations(self):
        import torch
        from opd import dual_engine as engine
        from unittest.mock import patch
        torch.set_num_threads(1)
        self.assertEqual([p.split(n) for n in (1,16,1024,1025,1536,2048,3071,3072,4096)],
                         [0,0,0,1024,1024,1024,1024,2048,2048])
        counts=Counter()
        for n in range(16,4097):
            m=p.split(n)
            self.assertEqual(m%1024,0)
            self.assertTrue(0<=m<n)
            counts[m]+=1
            for mode in p.ARMS:
                z=p.fields(n,mode)
                self.assertTrue(all(x>=0 for x in z.values()))
                if mode in p.DUAL:
                    self.assertEqual(z["refresh"],4*8*(151936+1024))
                    self.assertEqual(z["reply"],(n-m)*8192+4*(m*1033+(151936*8 if m else 0)))
        print("splits",counts)
        # Use process() with a torch reference to test non-divisible slices and dB ordering.
        def product(x,y,transpose):
            self.assertTrue(transpose)
            return x@y.T
        class Rows:
            def __getitem__(self,shape):
                def launch(z,t,loss,grad,*args,**kwargs):
                    v=z.softmax(-1)
                    loss.copy_((v*(z.log_softmax(-1)-t.log_softmax(-1))).sum(1))
                    grad.copy_(v*((z-t)-(v*(z-t)).sum(1,keepdim=True)))
                return launch
        rng=torch.Generator().manual_seed(44261)
        def draw(*shape):
            return torch.randn(*shape,dtype=torch.float64,generator=rng)/2
        d,w,v,r=11,22,35,5
        W,T,A,B=draw(v,d),draw(v,w),draw(r,d),draw(v,r)
        args=W,W,T,A,B
        with patch.object(p,"BLOCK",8),patch.object(p.s,"D",d),patch.object(p.s,"R",r), \
              patch.object(engine.h,"product",product),patch.object(engine.h,"_row_stats",Rows()):
            for n in range(9,42):
                q=p.split(n)
                h,t=draw(n,d),draw(n,w)
                ha=h@A.T
                a,b=[engine.allocate(n,B) for _ in range(2)]
                engine.process(a,h,t,ha,args,0,False)
                buf=engine.process(b,h[q:],t[q:],ha[q:],args,q,True)
                engine.process(b,h[:q],t[:q],ha[:q],args,0,False)
                for grad,features in buf:
                    b.gb.addmm_(grad.T,features)
                self.assertTrue(all(torch.equal(getattr(a,f),getattr(b,f)) for f in vars(a)))
                def objective(x,aa,bb):
                    z=(x@W.T+(x@aa.T)@bb.T).log_softmax(1)
                    return (z.exp()*(z-(t@T.T).log_softmax(1))).sum()
                out=torch.func.grad(objective,argnums=(0,1,2))(h,A,B)
                for y,g in zip([b.gh+b.vb@A,b.vb.T@h,b.gb],out,strict=True):
                    self.assertLess(float((y-g).abs().max()),1.e-11)

    def test_0protocol(self):
        q=p.protocol()
        self.assertEqual(len(set(sum(q["seeds"].values(),[]))),24)
        self.assertTrue(all(runtime.digest(runtime.PROJECT/f)==v for f,v in q["sources"].items()))
        for i in range(12):
            orders=list(zip(*(p.order(i,j) for j in range(p.STEPS))))
            self.assertTrue(all(Counter(slot)=={m:4 for m in p.ARMS} for slot in orders))
        if (runtime.ROOT/p.PROTO).exists():
            self.assertEqual(read(p.PROTO),q)
        else:
            self.assertFalse(list(p.ROOT.glob("gsm-*.json")))
            self.assertFalse(list(p.ROOT.glob("math-*.json")))
            runtime.save(p.PROTO,q)

    def test_1a(self):
        worker.launch("gsm",0)

    def test_1b(self):
        worker.launch("math",0)

    def test_1c(self):
        worker.launch("gsm",1)

    def test_1d(self):
        worker.launch("math",1)

    def test_1e(self):
        worker.launch("gsm",2)

    def test_1f(self):
        worker.launch("math",2)

    def test_1g(self):
        worker.launch("gsm",3)

    def test_1h(self):
        worker.launch("math",3)

    def test_2results(self):
        from opd import dual_results as r
        d,steps=r.analyze()
        self.assertEqual((d["states"],d["calls"]),(576,3456))
        r.export(d,steps)
        for k,z in d["tasks"].items():
            print(k,z["match"],[(name,a["gain_pct"],a["ci95_pct"]) for name,a in z["contrasts"].items()])
