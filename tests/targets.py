"""CPU arithmetic and six-device paired forward updates."""
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from opd import runtime,target_plan as p,target_worker as worker
from opd.analysis import read


class Forward(unittest.TestCase):
    def test_0packets(self):
        import torch
        from opd import target_engine as e
        torch.set_num_threads(1)
        rng=torch.Generator().manual_seed(446371)
        def tensor(*shape):
            return torch.randn(*shape,dtype=torch.float64,generator=rng)/2
        B,L,d,t,v,r=4,13,11,17,57,3
        w,y,a,b=tensor(v,d),tensor(v,t),tensor(r,d),tensor(v,r)
        args=w,w,y,a,b
        data=[]
        with patch.object(p,"BLOCK",8),patch.object(p.s,"D",d),patch.object(p.s,"T",t), \
               patch.object(p.s,"V",v),patch.object(p.s,"R",r):
            for case in range(42):
                ends=torch.randint(0,L,(B,),generator=rng)
                if case in (0,1):
                    ends.fill_(case*(L-1))
                tape=SimpleNamespace(out=tensor(B*L,t),j=torch.arange(L),base=L*torch.arange(B),limit=L)
                valid=e.indices(tape,True,None,ends)
                ht=tape.out[valid]
                h=tensor(len(valid),d)
                n=len(h)
                u=h@a.T
                def full(x,A,C):
                    ls=(x@w.T+(x@A.T)@C.T).log_softmax(1)
                    lt=(ht@y.T).log_softmax(1)
                    return (lt.exp()*(lt-ls)).sum()/n
                grad,value=torch.func.grad_and_value(full,argnums=(0,1,2))(h,a,b)
                for head in p.BOTH:
                    both=head=="both"
                    truth=(value,grad[0],grad[1],grad[2] if both else None)
                    direct=e.direct(h,ht,args,both)
                    student,_=e.separate(h,w,w,b,u,False,save=both)
                    def diff(z):
                        return max(float((g-f).abs().max()) for g,f in zip(z,truth,strict=True) if f is not None)
                    def new(arm):
                        prev=None
                        groups=[]
                        for row in (2,7,9,L):
                            end=ends.clamp_max(row)
                            ix=e.indices(tape,prev is None,prev,end)
                            older=None if row==L else e.early_group(tape,ix,arm,(w,y,b),both)
                            groups.append((ix,older))
                            prev=end
                        self.assertTrue(torch.equal(torch.cat([ix for ix,_ in groups]).sort().values,valid))
                        return e.teacher(tape,groups,u if both else None,(w,y,b))
                    for arm in p.modes(head):
                        wire=p.payload(n,head,arm)
                        raw=direct
                        if arm in ("student","teacher"):
                            self.assertEqual(sum(wire.values()),2*n*t if arm=="student" else 4*n*d+4*(r*d+both*r*v+1))
                        else:
                            z=new(arm)
                            raw=e.recover(h,u,a,student,z)
                            target=e.Values(z.score.float(),z.base.float(),z.out.float(),z.matrix.float() if both else None)
                            thin=arm.endswith("16")
                            msg=e.target_packet(target,thin)
                            self.assertEqual(msg.nbytes,wire["reply"])
                            self.assertEqual(wire["forward"]+wire["refresh"],4*r*(n+v)*both)
                            result=e.unpack_target(msg,n,thin,both)
                            self.assertTrue(torch.equal(result.base,target.base.bfloat16().float() if thin else target.base))
                            self.assertTrue(torch.equal(result.out,target.out))
                            if both:
                                self.assertTrue(torch.equal(result.matrix,target.matrix))
                            if arm=="late32":
                                baseline=raw
                            self.assertTrue(all(torch.equal(q,c) for q,c in zip(raw,baseline) if q is not None))
                        err=diff(raw)
                        self.assertLess(err,1.e-11)
                        data.append(dict(case=case,head=head,arm=arm,n=n,wire=wire,error=err))
        print(len(data),"packet checks",max(x["error"] for x in data))
        runtime.save(p.ROOT+"/cpu.json",data)

    def test_0protocol(self):
        from opd import target_engine,target_trial
        self.assertEqual(len(read(p.ROOT+"/cpu.json")),504)
        q=p.protocol()
        self.assertEqual(len(set(sum(q["seeds"].values(),[]))),24)
        self.assertTrue(all(runtime.digest(runtime.PROJECT/f)==v for f,v in q["sources"].items()))
        for head in p.BOTH:
            for i in range(12):
                cols=list(zip(*(p.order(head,i,j) for j in range(p.STEPS))))
                self.assertTrue(all(Counter(slot)=={k:4 for k in p.modes(head)} for slot in cols))
        if (runtime.ROOT/p.PROTO).exists():
            self.assertEqual(read(p.PROTO),q)
        else:
            self.assertFalse(list((runtime.ROOT/p.ROOT).glob("gsm-*.json")))
            self.assertFalse(list((runtime.ROOT/p.ROOT).glob("math-*.json")))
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
        from opd import target_results as r
        x,rows=r.analyze()
        self.assertEqual((x["states"],x["calls"]),(1152,6912))
        r.export(x,rows)
        for key,g in x["groups"].items():
            print(key,g["matches"],[(a,v["gain_pct"],v.get("sign",{}).get("holm")) for a,v in g["contrasts"].items()])
