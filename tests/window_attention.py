"""Decode attention correctness for left padding, cache end and mixed live lengths."""
import unittest
from statistics import median
import torch
from torch.nn import functional as F

from opd import runtime
from opd.measure import deviation
from opd.window_attention import attention, offsets
from .decode_probe import init_gpu


def microbench(fn):
    graph=torch.cuda.CUDAGraph()
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph,stream=side):
        for _ in range(20):
            fn()
    for _ in range(3):
        graph.replay()
    events=[torch.cuda.Event(enable_timing=True) for _ in range(21)]
    for e in events:
        e.record()
        graph.replay()
    torch.cuda.synchronize()
    return median([a.elapsed_time(b)*1000/20 for a,b in zip(events,events[1:])])


@torch.no_grad()
def cases(engine):
    init_gpu()
    results=[]
    torch.cuda.manual_seed(12345)
    for b,t,last in [(16,464,0),(16,464,161),(16,464,360),(16,464,463),(8,720,652),(32,480,352)]:
        q=torch.randn((b,8,2,128),device="cuda",dtype=torch.bfloat16)
        k,v=[torch.randn((b,8,t,128),device="cuda",dtype=q.dtype) for _ in range(2)]
        pad=torch.randint(0,min(128,last+1),(b,1),device="cuda")
        pad[0]=0
        pos=last-pad
        col=pos.new_tensor([last])
        j=torch.arange(t,device="cuda")
        valid=(j>=pad) & (j<=last)
        mask=torch.where(valid[:,None,None,:],0.,-3.38e38)
        scores=q.float()@k.transpose(-2,-1).float()*(128**-.5)
        gold=(scores+mask).softmax(-1)@v.float()
        mask=mask.bfloat16()
        off=offsets(b,t,pos,col)
        def fn():
            if engine=="fast":
                return F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
            return attention(engine,q,k,v,pos,col,off)
        out=fn()
        err=deviation(out,gold)
        if err['rel_l2']>=.01 or not torch.isfinite(out).all():
            raise ArithmeticError(f"{engine} b={b} t={t} last={last} {err}")
        us=microbench(fn)
        results.append(dict(b=b,t=t,last=last,mean_length=float((pos+1).float().mean()),
                            us=us,error=err))
        print(engine,b,t,last,round(us,3),err['rel_l2'],flush=True)
    runtime.save(f"next/attention_{engine}.json",results)
    return results


class AttentionTest(unittest.TestCase):
    def test_existing(self):
        cases("fast")

    def test_live(self):
        for block in (16,32,64):
            cases(f"window{block}")

    def test_varlen(self):
        cases("flash")
