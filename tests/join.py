"""Fuse immutable QKV and both refreshed LoRA down-projections in the decode GEMM."""
import os
import time
import unittest
from statistics import median

import torch
from torch.nn.functional import linear,pad

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.models import Questions,load_model
from .decode_probe import init_gpu
from .fast_decode import Fast
from .trim import compare


@torch.no_grad()
def route(batch):
    torch.cuda.manual_seed(90+batch)
    def rand(n):
        return torch.randn(n,1024,device="cuda",dtype=torch.bfloat16)
    inputs=[rand(batch) for _ in range(28)]
    base=[rand(4096) for _ in inputs]
    left=[rand(16) for _ in inputs]
    def independent():
        return [(linear(x,w),linear(x,a)) for x,w,a in zip(inputs,base,left)]
    def bench(op):
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            op()
            op()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=side):
            op()
        times=[torch.cuda.Event(enable_timing=True) for _ in range(60)]
        for e in times:
            e.record()
            graph.replay()
        torch.cuda.synchronize()
        vals=[x.elapsed_time(y)*1.e3 for x,y in zip(times[4:],times[5:])]
        return median(vals)
    g=independent()
    result=[]
    old=bench(independent)
    for width in (4112,4128,4160,4224,4352,4608):
        weights=[pad(torch.cat((w,a)),(0,0,0,width-4112)) for w,a in zip(base,left)]
        def joined():
            return [linear(x,w) for x,w in zip(inputs,weights)]
        diff=torch.stack([torch.stack([(y[:,:4096]!=q).sum(),(y[:,4096:4112]!=a).sum()])
                          for (q,a),y in zip(g,joined())]).sum(0).tolist()
        us=bench(joined)
        result.append(dict(batch=batch,width=width,old_us=old,new_us=us,
                           qkv_diff=diff[0],left_diff=diff[1]))
        print("QKV",batch,width,diff,round(old,2),round(us,2),flush=True)
    return result


def width_for(batch):
    rows=read("next/join_screen.json")
    candidates=[r for r in rows if r["batch"]==batch and r["qkv_diff"]==r["left_diff"]==0]
    if not candidates:
        return None
    return min(candidates,key=lambda r:r["new_us"])["width"]


@torch.no_grad()
def probe(width,parallel=None,*,label=None,**options):
    init_gpu()
    q=Questions()
    model=load_model(runtime.STUDENT,True)
    samplers=[Fast(model,16,q.max_prompt,engine="flash"),
              Fast(model,16,q.max_prompt,engine="flash",join_width=width,parallel=parallel,**options)]
    for g in samplers:
        g.logits=torch.empty(16,len(model.lm_head.weight),device="cuda",dtype=model.dtype)
        g.capture()
    a,b=samplers
    data=[]
    for seed in (19,29,41):
        if seed!=19:
            torch.cuda.manual_seed(seed+31208)
            for layer in model.model.layers:
                for proj in (layer.self_attn.q_proj,layer.self_attn.v_proj):
                    proj.a.normal_(0.,.01)
                    proj.b.normal_(0.,.005)
        args=q.batch(q.order(seed,16))
        results=[]
        times=[]
        for g in samplers:
            torch.cuda.synchronize()
            t=time.perf_counter()
            results.append(g.generate(*args,seed).pack())
            torch.cuda.synchronize()
            times.append(time.perf_counter()-t)
        for g in samplers:
            g.limit=1
            g.generate(*args,seed)
            g.limit=256
        diffs=[]
        for i in range(1,256):
            b.alive.copy_(a.alive)
            b.token.copy_(a.token)
            alive=a.alive.clone()
            for g in samplers:
                g.graph.replay()
            diffs.append(torch.stack([alive.sum(),((a.logits!=b.logits)&alive[:,None]).sum()]))
        n,bad=torch.stack(diffs).sum(0).tolist()
        row=dict(width=width,seed=seed,active=n,mismatch=bad,same=bool(torch.equal(*results)),
                 baseline_s=times[0],candidate_s=times[1])
        data.append(row)
        print(row,flush=True)
    label=label or ('parallel_'+parallel if parallel else 'join')
    runtime.save(f"next/{label}_probe.json",data)
    return data


class Join(unittest.TestCase):
    def test_screen(self):
        init_gpu()
        result=[]
        for batch in (16,32,8):
            result.extend(route(batch))
        runtime.save("next/join_screen.json",result)
        self.assertEqual(len(result),18)

    def test_probe(self):
        width=width_for(16)
        if width is None:
            self.skipTest("No bitwise-compatible QKV shape")
        data=probe(width)
        self.assertTrue(all(r["same"] and not r["mismatch"] for r in data))

    def test_wall(self):
        width=width_for(16)
        if width is None or not all(r["same"] and not r["mismatch"] for r in read("next/join_probe.json")):
            self.skipTest("No bitwise-compatible sampler")
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(compare,None,width,"flash","join")
        self.assertEqual(read("next/join_summary.json")["pairs"],36)
