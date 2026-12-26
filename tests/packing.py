import unittest

import torch
from torch.nn import functional as F

from opd import runtime
from opd.measure import deviation
from opd.models import Questions,load_model,hidden,lora_parameters
from opd.fast_decode import FastSampler
from opd.packed import compact,packed_hidden,Varlen
from opd.rollout_pilot import per_token
from tests.decode_probe import init_gpu


class PackTest(unittest.TestCase):
    def test_varlen(self):
        init_gpu()
        torch.cuda.manual_seed(73)
        lengths=[33,100,1,99,7,284]
        cu=torch.tensor([0]+lengths,device='cuda',dtype=torch.int32).cumsum(0,dtype=torch.int32)
        q,k,v=[torch.randn((sum(lengths),h,128),device='cuda',
                           dtype=torch.bfloat16,requires_grad=True) for h in (16,8,8)]
        y=Varlen.apply(q,k,v,cu,max(lengths))
        oracle=[]
        for qi,ki,vi in zip(*[t.split(lengths) for t in (q,k,v)]):
            output=F.scaled_dot_product_attention(qi.transpose(0,1)[None].float(),
                ki.transpose(0,1)[None].float().repeat_interleave(2,1),
                vi.transpose(0,1)[None].float().repeat_interleave(2,1),is_causal=True)
            oracle.append(output[0].transpose(0,1))
        y0=torch.cat(oracle)
        d=torch.randn_like(y)
        grads=torch.autograd.grad(y,(q,k,v),d)
        reference=torch.autograd.grad(y0,(q,k,v),d.float())
        for a,b in zip((y,*grads),(y0,*reference)):
            relative=deviation(a,b)
            print("varlen",relative,flush=True)
            self.assertLess(relative["rel_l2"],.01)
            self.assertGreater(relative["cosine"],.9999)

    def test_qwen(self):
        init_gpu()
        q=Questions()
        s=load_model(runtime.STUDENT,True)
        t=load_model(runtime.TEACHER)
        sampler=FastSampler(s,16,q.max_prompt)
        sampler.capture()
        tr=sampler.generate(*q.batch(q.order(13,16)),1138)
        data=compact(tr)
        normal=tr.inputs()
        params=lora_parameters(s)

        def evaluate(packed):
            ev=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
            ev[0].record()
            with torch.no_grad():
                y=packed_hidden(t,data,False) if packed else hidden(t,normal)
            ev[1].record()
            x=packed_hidden(s,data,True) if packed else hidden(s,normal)
            ev[2].record()
            losses,dh=per_token(x,y,s.lm_head.weight,t.lm_head.weight)
            gs=torch.autograd.grad(x,params,(dh/len(dh)).to(x.dtype))
            ev[3].record()
            torch.cuda.synchronize()
            return (y,x.detach(),losses,dh,torch.cat([g.flatten() for g in gs])),[
                a.elapsed_time(b) for a,b in zip(ev,ev[1:])]

        for _ in range(2):
            a,ta=evaluate(False)
            b,tb=evaluate(True)
        print("padded/packed",ta,tb,flush=True)
        rows={name:deviation(j,i) for name,i,j in zip(
            ["teacher","student","loss","dx","lora"],a,b)}
        print(rows,flush=True)
        runtime.save("next/packed_check.json",dict(
            padded_ms=ta,packed_ms=tb,comparison=rows,padded=int(normal[0].numel()),
            compact=len(data[0]),mean_kl=[float(a[2].mean()),float(b[2].mean())]))
        self.assertTrue(all(row["cosine"]>.99 for row in rows.values()))
