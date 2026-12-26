"""Public copies on both GPUs, from the communication lower bound to actual tensors."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import threading
import unittest
from unittest.mock import patch

from opd import runtime, replica_plan as p, replica_worker
from opd.analysis import read


class Replica(unittest.TestCase):
    def test_0exchange(self):
        import torch
        from opd import replica_engine as e
        torch.set_num_threads(1)
        rng=torch.Generator().manual_seed(492416)
        def draw(*dims):
            return torch.randn(*dims,generator=rng)/2
        def product(a,b,transpose):
            self.assertTrue(transpose)
            return a.float()@b.float().T
        class Kernel:
            def __getitem__(self,grid):
                def launch(z,t,loss,grad,*args,**kwargs):
                    p=z.softmax(1)
                    loss.copy_((p*(z.log_softmax(1)-t.log_softmax(1))).sum(1))
                    diff=z-t
                    grad.copy_(p*(diff-(p*diff).sum(1,keepdim=True)))
                return launch
        streams=[Queue(),Queue()]
        local=threading.local()
        def transfer(buf,source):
            if local.rank==source:
                streams[source].put(buf.clone())
            else:
                pkt=streams[source].get(timeout=20)
                self.assertEqual(pkt.shape,buf.shape)
                self.assertEqual(pkt.dtype,buf.dtype)
                buf.copy_(pkt)
        def run(rank,mode):
            local.rank=rank
            return e.deliver(rank,x if rank else y,args,mode)
        steps=0
        d,u,v,r=6,11,33,2
        w=draw(v,d).bfloat16()
        args=w,w.float(),draw(v,u).bfloat16(),draw(r,d),draw(v,r)
        with patch.multiple(e.h,transfer=transfer,product=product,_row_stats=Kernel(),BLOCK=8), \
             patch.multiple(p.s,D=d,T=u,V=v,R=r),patch.object(p.dual,"BLOCK",8),ThreadPoolExecutor(2) as pool:
            for n in (1,5,8,9,12,15,16,19,23,24,26,32,35):
                x,y=draw(n,d).bfloat16(),draw(n,u).bfloat16()
                ref=e.h.compute(x,y,*args)
                for mode in p.MODES:
                    a,b=[pool.submit(run,q,mode) for q in (0,1)]
                    gh,ga,gb,loss,count=b.result(timeout=25)
                    _,aa,ab,_,other=a.result(timeout=25)
                    self.assertTrue(all(z.empty() for z in streams))
                    self.assertEqual(count,other)
                    self.assertEqual(count,p.fields(n,mode,d,u,v,r))
                    self.assertTrue(torch.equal(ref.h.bfloat16(),gh) and torch.equal(ref.loss,loss))
                    self.assertTrue(torch.equal(ga,ref.a) and torch.equal(gb,ref.b))
                    if mode=="single":
                        self.assertTrue(aa is None and ab is None)
                    else:
                        self.assertTrue(torch.equal(aa,ga) and torch.equal(ab,gb))
                    steps+=1
        print("simulated two-party calls",steps)

    def test_0protocol(self):
        q=p.protocol()
        self.assertTrue(all(runtime.digest(runtime.PROJECT/f)==v for f,v in q["sources"].items()))
        self.assertEqual(len(set(q["seeds"])),12)
        for i in range(12):
            self.assertEqual(sorted(p.sizes(i)),list(p.SIZES))
            self.assertTrue(all(Counter(slot)=={m:1 for m in p.MODES}
                                for slot in zip(*(p.order(i,j) for j in range(p.REPS)))))
        for n in range(1,8193):
            rate={m:sum(p.fields(n,m).values()) for m in p.MODES}
            self.assertEqual(rate["remote"]<rate["repeat"],n>=797)
            self.assertEqual(rate["remote"]<rate["single"],n>=1196)
            self.assertEqual(rate["refresh"]<=rate["repeat"],n>=2390)
            self.assertEqual(rate["refresh"]-rate["single"],4894720)
            self.assertEqual(rate["serial"],rate["dual"])
        if (runtime.ROOT/p.PROTO).exists():
            self.assertEqual(read(p.PROTO),q)
        else:
            self.assertFalse(list(p.ROOT.glob("call-*.json")))
            runtime.save(p.PROTO,q)

    def test_1six(self):
        replica_worker.launch()

    def test_2results(self):
        from opd import replica_results as r
        result,trace=r.analyze()
        self.assertEqual((result["cases"],result["calls"]),(192,6912))
        r.export(result,trace)
        for n in p.PRIMARY:
            z=result["sizes"][str(n)]
            print(n,z["matched"],[(tag,round(x["gain_pct"],3)) for tag,x in z["contrasts"].items()])
