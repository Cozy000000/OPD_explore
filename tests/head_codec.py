"""Verify exact subspace returns on both sides of n=d, and both wire formats."""
import unittest

import torch

from opd import head_codec as c,head_theory as h,runtime
from opd.analysis import read


class Compact(unittest.TestCase):
    def test_geometry(self):
        torch.set_num_threads(1)
        records=[]
        for seed in range(5):
            gen=torch.Generator().manual_seed(726+seed)
            def rand(*shape):
                return torch.randn(*shape,dtype=torch.float64,generator=gen)
            for d,r in ((3,1),(4,3),(6,6),(9,2),(16,4)):
                m=d*6+2
                w=rand(m,d)/d**.5
                basis=c.base_frame(w)
                ident=torch.eye(m,dtype=w.dtype)
                reflection=ident-basis.d@basis.core@basis.d.T
                torch.testing.assert_close(reflection.T@reflection,ident)
                for n in sorted({r,d-1,d,d+1,d*3}):
                    if n<r:
                        continue
                    a,b=rand(r,d)/d**.5,rand(m,r)/r**.5
                    x=rand(n,d)
                    t=rand(n,m)
                    z=x@(w+b@a).T
                    p=z.softmax(-1)
                    val=(p*(z.log_softmax(1)-t.log_softmax(1))).sum()
                    v=p*(z-t-((z-t)*p).sum(1,keepdim=True))
                    g=c.Grad(val,v@(w+b@a),(v@b).T@x,v.T@(x@a.T),v@b)
                    codec=c.Codec(basis,a,b,n<d)
                    got=codec.recover(x,val,*codec.encode(g))
                    def error(pred,truth=g):
                        return max(float((getattr(pred,f)-getattr(truth,f)).norm()/
                                getattr(truth,f).norm().clamp_min(1.e-15)) for f in ("h","a","b"))
                    e=error(got)
                    self.assertLess(e,1.e-10)
                    extra=r*(m-1-d)+r*(min(d,n)-r)
                    self.assertEqual(codec.words(n,True,torch.float32),1+n*d+extra)
                    output={}
                    for label,wire in (("fp32",torch.float32),("bf16",torch.bfloat16)):
                        for key,compact in (("compact",True),("plain",False)):
                            pkt=codec.pack(g,compact,wire)
                            out=codec.unpack(x,pkt,compact)
                            self.assertEqual(out.loss,val.float())
                            output[label+"_"+key]=error(out)
                    records.append(dict(n=n,d=d,r=r,v=m,seed=seed,geometry=e,**output))
        worst={k:max(x[k] for x in records) for k in ("geometry","fp32_plain","fp32_compact","bf16_plain","bf16_compact")}
        self.assertLess(worst["fp32_compact"],1.e-4)
        runtime.save("next/head_codec.json",dict(maxima=worst,details=records))
        print(len(records),worst,flush=True)

    def test_notes(self):
        checks=read(h.OUT)
        self.assertFalse(checks["failures"])
        root=runtime.PROJECT/"docs"
        frozen=(root/"proof.md").read_text()
        main=(root/"head_communication.md").read_text().replace("](proof.md)","](frozen_head.md)")
        main+=("\n\n### 已完成的数值对照\n\n"
            f"五类输出共 {checks['cases']:,} 组，分别计算梯度和附加全批 KL 时的混合矩阵秩，全部符合预测。"
            f"其中 {checks['extra_loss']} 组因附加 KL 而增加一个坐标。"
            f"另核对 {checks['head_only']} 组仅返回输出头或输出因子梯度的秩。"
            f"{len(checks['autodiff'])} 组独立自动微分的最大绝对误差为 {checks['max_auto']:.3g}，"
            f"小矩阵正交协议复原的最大相对误差为 {checks['max_reconstruction']:.3g}。"
            "所有数值均在 CPU FP64 上计算，见[逐例记录](head_theory.json)。\n")
        runtime.save_text("next/frozen_head.md",frozen)
        runtime.save_text("next/head_communication.md",main)
