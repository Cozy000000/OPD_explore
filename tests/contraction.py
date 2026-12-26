"""Evaluate the dual result against two less expensive, explicitly approximate baselines."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

from opd import runtime, contract_plan as p, contract_worker
from opd.analysis import read


class Strong(unittest.TestCase):
    def test_0algebra(self):
        import torch
        from opd import contract_engine as e
        torch.set_num_threads(1)
        rng=torch.Generator().manual_seed(101131)
        def draw(*dims):
            return torch.randn(*dims,generator=rng)/2
        class Kernel:
            def __getitem__(self,grid):
                def launch(z,t,loss,grad,*args,**kwargs):
                    ps=z.softmax(1)
                    loss.copy_((ps*(z.log_softmax(1)-t.log_softmax(1))).sum(1))
                    dz=z-t
                    grad.copy_(ps*(dz-(ps*dz).sum(1,keepdim=True)))
                return launch
        def cpu(grad,w,residual):
            if residual:
                self.assertEqual(grad.dtype,torch.float32)
                top=grad.bfloat16().float()
                sub=(grad-top).bfloat16().float()
                return top@w.float()+sub@w.float()
            self.assertEqual(grad.dtype,torch.bfloat16)
            return grad.float()@w.float()
        channel=[Queue(),Queue()]
        local=threading.local()
        def transfer(buf,source):
            if local.rank==source:
                channel[source].put(buf.clone())
            else:
                val=channel[source].get(timeout=20)
                self.assertEqual((val.shape,val.dtype),(buf.shape,buf.dtype))
                buf.copy_(val)
        def run(rank,args):
            local.rank=rank
            return e.dual.distribute(rank,x if rank else y,args,False,dict(forward=0,reply=0,refresh=0))
        counter=0
        summary={k:[] for k in ("one","two")}
        with patch.multiple(e.h,transfer=transfer,_row_stats=Kernel(),BLOCK=8),patch.object(p.dual,"BLOCK",8), \
             patch.object(e,"_contract",cpu),ThreadPoolExecutor(2) as pool:
            for d,u,v,r in ((5,7,19,2),(8,16,64,4),(11,21,127,3),(15,20,255,8)):
                w=draw(v,d).bfloat16()
                test=SimpleNamespace(args=(w,w.float(),draw(v,u).bfloat16(),draw(r,d),draw(v,r)),fp32_base=w.float())
                with patch.multiple(p.s,D=d,T=u,V=v,R=r):
                    for n in (1,5,8,9,12,15,16,19,23,24,26,32,35):
                        x,y=draw(n,d).bfloat16(),draw(n,u).bfloat16()
                        for m in p.PRECISIONS:
                            e.choose(test,m)
                            out=e.h.compute(x,y,*test.args)
                            if m=="full":
                                ref=out
                            else:
                                for a,b in ((ref.a,out.a),(ref.b,out.b),(ref.loss,out.loss)):
                                    self.assertTrue(torch.equal(a,b))
                                summary[m].append(e.deviation(out.h,ref.h)["rel_l2"])
                            teacher,student=[pool.submit(run,rank,test.args) for rank in (0,1)]
                            gh,ga,gb,loss=student.result(timeout=25)
                            self.assertIsNone(teacher.result(timeout=25))
                            self.assertTrue(all(ch.empty() for ch in channel))
                            self.assertTrue(torch.equal(gh,out.h.bfloat16()) and torch.equal(ga,out.a))
                            self.assertTrue(torch.equal(gb,out.b) and torch.equal(loss,out.loss))
                            counter+=1
        self.assertEqual(counter,156)
        self.assertLess(max(summary["two"]),max(summary["one"])/50)
        report=dict(cases=counter,max_error={k:max(v) for k,v in summary.items()},relative=summary)
        print("CPU contraction arithmetic",counter,report["max_error"])
        runtime.save("next/contraction/cpu.json",report)

    def test_0protocol(self):
        q=p.protocol()
        self.assertEqual(len(set(sum(q["seeds"].values(),[])+sum(q["paired"].values(),[]))),48)
        self.assertTrue(all(runtime.digest(runtime.PROJECT/f)==v for f,v in q["sources"].items()))
        for i in range(12):
            self.assertTrue(all(Counter(slot)=={m:4 for m in p.MODES}
                                for slot in zip(*(p.order(i,j) for j in range(p.TRIALS)))))
        self.assertTrue(all(Counter(z)=={m:4 for m in p.FITS} for z in zip(*q["route"])))
        if (runtime.ROOT/p.PROTO).exists():
            self.assertEqual(read(p.PROTO),q)
        else:
            self.assertFalse(list((p.ROOT/"paired").glob("*.json")))
            self.assertFalse(list((p.ROOT/"train").glob("*.json")))
            runtime.save(p.PROTO,q)

    def test_1a(self):
        contract_worker.launch("gsm",0)

    def test_1b(self):
        contract_worker.launch("math",0)

    def test_1c(self):
        contract_worker.launch("gsm",1)

    def test_1d(self):
        contract_worker.launch("math",1)

    def test_1e(self):
        contract_worker.launch("gsm",2)

    def test_1f(self):
        contract_worker.launch("math",2)

    def test_1g(self):
        contract_worker.launch("gsm",3)

    def test_1h(self):
        contract_worker.launch("math",3)

    def test_1i(self):
        contract_worker.launch("gsm","score")

    def test_1j(self):
        contract_worker.launch("math","score")

    def test_2results(self):
        from opd import contract_results as r
        report,rows=r.analyze()
        self.assertEqual((report["calls"],report["fits"],report["answers"]),(3456,72,84348))
        r.export(report,rows)
        for k,x in report["tasks"].items():
            print(k,x["paired"]["equal"],{m:round(z["gain_pct"],3) for m,z in x["paired"]["contrasts"].items()})
            print(k,x["fits"]["means"])
