"""Before any width trials, test the actual message paths on CPU, then seal the protocol."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import unittest
from unittest.mock import patch

from opd import runtime, width_plan as p, width_worker
from opd.analysis import read


class Boundaries(unittest.TestCase):
    def test_0exchange(self):
        import torch
        from opd import width_engine as e
        torch.set_num_threads(1)
        sent = [Queue(),Queue()]
        def transfer(x,source):
            # Directions are known from the actor thread, including the zero-prefix case.
            if tid.rank==source:
                sent[source].put(x.clone())
            else:
                v = sent[source].get(timeout=20)
                self.assertEqual(v.dtype,x.dtype)
                self.assertEqual(v.shape,x.shape)
                x.copy_(v)
        def tile(xs,xt,w,t,tau,mode,compensate):
            self.assertEqual((tau,mode,compensate),(1.,0,False))
            with torch.enable_grad():
                h = xs.float().requires_grad_()
                a = (h@w.float().T).log_softmax(1)
                b = (xt.float()@t.float().T).log_softmax(1)
                vals = (a.exp()*(a-b)).sum(1)
                return vals.detach()[None],torch.autograd.grad(vals.sum(),h)[0]
        def run(rank,mode):
            tid.rank = rank
            return e.exchange(rank,x if rank else y,w,t,mode)
        import threading
        tid = threading.local()
        rng = torch.Generator().manual_seed(1947)
        def draw(*shape):
            return (torch.randn(*shape,generator=rng)*.7).bfloat16()
        count = 0
        with patch.object(e,"transfer",transfer),patch.object(e,"_tile",tile), \
             patch.object(p,"BLOCK",8),patch.object(p,"WIDE",16),ThreadPoolExecutor(2) as pool:
            for d,u in ((4,16),(4,20),(10,16),(10,20)):
                w,t = draw(31,d),draw(31,u)
                for n in (1,6,8,9,15,16,17,24,27,32,35):
                    x,y = draw(n,d),draw(n,u)
                    gold,ref = e.project(x,y,w,t,n,p.BLOCK)
                    for mode in p.ARMS:
                        a,b = [pool.submit(run,q,mode) for q in (0,1)]
                        loss,grad,wire = b.result(timeout=25)
                        self.assertEqual(a.result(timeout=25),(None,None,wire))
                        self.assertTrue(all(z.empty() for z in sent))
                        self.assertEqual(wire,p.fields(n,mode,d,u))
                        self.assertLess(abs(float(gold.sum()/n-loss)),1.e-5)
                        if p.tile(mode)==8:
                            self.assertTrue(torch.equal(grad,ref))
                        else:
                            self.assertLess(float((grad-ref).abs().max()),1.e-3)
                        count += 1
        print("exchanges",count)

    def test_0protocol(self):
        q = p.protocol()
        self.assertEqual(list(q["cuts"]),[160,256])
        self.assertEqual(len(set(sum(q["seeds"].values(),[]))),48)
        for i in range(12):
            self.assertTrue(all(Counter(slot)=={m:4 for m in p.ARMS}
                                for slot in zip(*(p.order(i,j) for j in range(p.STEPS)))))
        for task,(_,_,d,u) in p.MODELS.items():
            for n in range(1,8193):
                m = p.prefix(n,"dual")
                self.assertTrue(0<=m<n and m%p.BLOCK==0)
                a,b,c,z = [p.fields(n,r,d,u) for r in p.ARMS[:4]]
                self.assertEqual(sum(a.values()),2*n*u)
                self.assertEqual(sum(b.values()),4*n*d+4)
                self.assertEqual(c,z)
                self.assertEqual(sum(z.values()),2*(n-m)*u+4*m*(d+1))
            print(task,"vector change %",round(100*(2*d/u-1),3))
        if (runtime.ROOT/p.PROTO).exists():
            self.assertEqual(read(p.PROTO),q)
        else:
            self.assertFalse(list(p.ROOT.glob("*.json")))
            runtime.save(p.PROTO,q)

    def test_1a(self):
        width_worker.launch("8-06")

    def test_1b(self):
        width_worker.launch("14-4")

    def test_1c(self):
        width_worker.launch("8-4")

    def test_1d(self):
        width_worker.launch("14-06")

    def test_2results(self):
        from opd import width_results as r
        d,rows = r.analyze()
        self.assertEqual((d["states"],d["calls"],d["probes"],d["link_calls"]),
                         (1152,6912,3456,17280))
        r.export(d,rows)
        for k,z in d["tasks"].items():
            print(k,z["match"],[(lab,round(x["gain_pct"],3),x["ci95_pct"]) for lab,x in z["contrasts"].items()])
