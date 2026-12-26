"""Verify actual frozen checkpoint matrices without GPU or model loading."""
import math
import struct
import unittest
from opd import runtime
from opd.analysis import read


class Heads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from threadpoolctl import threadpool_limits
        cls.limit=threadpool_limits(limits=2,user_api="blas")
        from opd import checkpoint as m
        cls.m=m
        cls.limit2=threadpool_limits(limits=2,user_api="blas")

    @classmethod
    def tearDownClass(cls):
        cls.limit2.restore_original_limits()
        cls.limit.restore_original_limits()

    def test_0binary(self):
        for p in self.m.PRIMES:
            table=self.m.field(p)
            for i,v in enumerate(table.tolist()):
                x=struct.unpack(">f",struct.pack(">I",i<<16))[0]
                if math.isfinite(x):
                    a,b=x.as_integer_ratio()
                    self.assertEqual(a*pow(b,-1,p)%p,v)
                else:
                    self.assertEqual(v,-1)

    def test_0matrix(self):
        m=self.m
        np=m.np
        gen=np.random.default_rng(2612264)
        def naive(a,p):
            v=a.tolist()
            det=1
            for k in range(len(a)):
                row=next((r for r in range(k,len(a)) if v[r][k]),None)
                if row is None:
                    return 0
                if row!=k:
                    v[row],v[k]=v[k],v[row]
                    det=-det
                det=det*v[k][k]%p
                for r in range(k+1,len(a)):
                    t=v[r][k]*pow(v[k][k],-1,p)
                    v[r]=[(x-t*y)%p for x,y in zip(v[r],v[k])]
            return det
        for p in (3,11,251):
            for n in (1,4,9,17,33,65,70,131):
                a=gen.integers(0,p,(n,n))
                if n>1:
                    a[0,0]=0
                for block in (1,7,64):
                    self.assertEqual(m.eliminate(a,p,block)["det"],naive(a,p))
                if n>1:
                    a[-1]=a[0]
                    self.assertEqual(m.eliminate(a,p,7)["det"],0)
        for v,d,t in ((11,2,4),(47,5,8),(103,3,19),(251,3,3)):
            bits=gen.integers(0,0x7f80,(v,t+d),dtype=np.uint16)
            s,y=(np.ascontiguousarray(z) for z in (bits[:,:d],bits[:,d:]))
            for p in (7,251):
                gram,_=m.moments(s,y,p,9)
                exact=np.zeros_like(gram)
                for i in range(v):
                    a=m.field(p)[s[i]].tolist()
                    b=m.field(p)[y[i]].tolist()
                    x=[1]+[pow(a[0],k//d,p)*a[k%d]%p for k in range(t)]
                    exact+=np.outer(x,[1]+b)
                self.assertTrue(np.array_equal(exact%p,gram))

    def test_0protocol(self):
        m=self.m
        if (runtime.ROOT/m.PROTO).exists():
            self.assertEqual(read(m.PROTO),m.protocol())
        else:
            self.assertFalse(list(m.ROOT.glob("pair-*.json")))
            runtime.save(m.PROTO,m.protocol())

    def test_1all(self):
        m=self.m
        self.assertEqual(read(m.PROTO),m.protocol())
        for i,(t,s) in enumerate(m.PAIRS):
            if not (runtime.ROOT/m.part(i)).exists():
                print(t.name,s.name,"CPU only",flush=True)
                q=m.run(i)
                runtime.save(m.part(i),q)
            a=read(m.part(i))["attempts"][-1]
            print(i,a["prime"],a["det"],len(a["pivots"]),flush=True)
        d=m.aggregate()
        runtime.save(m.SUMMARY,d)
        self.assertEqual(len(m.snapshot()),4)

    def test_2article(self):
        from opd import checkpoint_notes
        self.assertEqual(self.m.snapshot(),self.m.aggregate()["summary"])
        runtime.save_text("next/checkpoint_ranks.md",checkpoint_notes.article(self.m.snapshot()))

    def test_3recompute(self):
        m=self.m
        # Read each tensor through the official loader as an independent check of the byte offsets.
        import torch
        from safetensors import safe_open
        import hashlib
        from threadpoolctl import threadpool_limits
        torch.set_num_threads(2)
        meta=m.aggregate()
        for src in m.TEACHERS+m.STUDENTS:
            z=m.layout(src)
            with safe_open(z["path"],framework="pt",device="cpu") as f:
                x=f.get_tensor(z["tensor"])
                self.assertEqual(x.dtype,torch.bfloat16)
                self.assertEqual(list(x.shape),z["shape"])
                sha=hashlib.sha256(memoryview(x.view(torch.int16).numpy()).cast("B")).hexdigest()
                self.assertEqual(sha,meta["tensors"][src.name])
                del x
        with threadpool_limits(limits=2,user_api="blas"):
            for i,record in enumerate(meta["cases"]):
                source=m.heads(record["student"])
                target=m.heads(record["teacher"])
                q=record["attempts"][-1]
                p=q["prime"]
                # Independently rebuild student monomials directly from unreduced integers.
                import numpy as np
                n=record["t"]+1
                out=np.zeros((n,n),dtype=np.float64)
                lookup=m.field(p)
                for j in range(0,len(source),3072):
                    x=lookup[source[j:j+3072]].astype(np.int64)
                    y=lookup[target[j:j+3072]].astype(np.int64)
                    blocks=[np.ones((len(x),1),dtype=np.int64),x]
                    for z in range(1,(n-2)//x.shape[1]+1):
                        blocks.append((x*x[:,0:1]**z)%p)
                    assert (p-1)**len(blocks)<2**63
                    left=np.column_stack(blocks)[:,:n].astype(np.float64)
                    right=np.column_stack([np.ones(len(x)),y])
                    out+=left.T@right
                gram=out.astype(np.int64)%p
                self.assertEqual(hashlib.sha256(gram.astype(np.uint8).tobytes()).hexdigest(),q["sha256"])
                # Transpose, change elimination panel width and check the determinant itself.
                result=m.eliminate(gram.T.copy(),p,panel=47)
                self.assertEqual(result["det"],q["det"])
                print(i,p,q["det"],"transpose verified",flush=True)
