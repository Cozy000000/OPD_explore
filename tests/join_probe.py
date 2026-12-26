"""Separate pointer packing, BF16 reduction and rotary kernels on real activations."""
import unittest

import torch
from torch.nn.functional import linear,pad
from opd import runtime
from opd.models import load_model,Questions
from opd.fast_decode import FastSampler,residual,_qkv
from tests.decode_probe import init_gpu
from tests.join import width_for


def diff(x,y):
    assert x.shape==y.shape
    return [int((x!=y).sum()),float(abs(x.float()-y.float()).max()),
            float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1.e-20))]


@torch.no_grad()
def diagnostics():
    init_gpu()
    width=width_for(16)
    q,model=Questions(),load_model(runtime.STUDENT,True)
    samplers=[FastSampler(model,16,q.max_prompt,engine="flash",join_width=n) for n in (4096,width)]
    a,b=samplers
    for s in samplers:
        s.capture()
    torch.cuda.manual_seed(29+31208)
    for layer in model.model.layers:
        for proj in (layer.self_attn.q_proj,layer.self_attn.v_proj):
            proj.a.normal_(0.,.01)
            proj.b.normal_(0.,.005)
    inputs=q.batch(q.order(29,16))
    for s in samplers:
        s.limit=1
        s.generate(*inputs,29)
        s.limit=256
    for (w,_,l,r),(w2,_,l2,r2) in zip(a.packed,b.packed):
        assert torch.equal(w,w2[:4096])
        assert torch.equal(l,l2) and torch.equal(l,w2[4096:4112])
        assert torch.equal(r,r2)
    assert torch.equal(a.token,b.token)
    y=model.model.embed_tokens(a.token).view(16,1024)
    _,x=residual(y,None,model.model.layers[0].input_layernorm.weight)
    def call_qkv(s,ids,z,layer=0):
        att=model.model.layers[layer].self_attn
        q=ids.new_empty((16,8,2,128))
        k,v=[ids.new_zeros((16,8,s.max_len,128)) for _ in (0,1)]
        _qkv[(16,32)](ids,z,s.packed[layer][-1],att.q_norm.weight,att.k_norm.weight,
            s.cos,s.sin,s.pos,s.col,q,k,v,s.max_len,s.join_width,num_warps=2)
        return q,k[:,:,int(s.col)],v[:,:,int(s.col)]
    data=[]
    for i in (0,1,9,18,27):
        w,_,l,r=a.packed[i]
        w2=b.packed[i][0]
        h=linear(x,w)
        z=linear(x,l)
        y=linear(x,w2)
        fa=call_qkv(a,h,z,i)
        fb=call_qkv(b,y,y,i)
        t=pad(torch.cat([h,z],1),(0,width-4112))
        fc=call_qkv(b,t,t,i)
        rec=dict(layer=i,base=diff(h,y[:,:4096]),left=diff(z,y[:,4096:4112]),
                 real=[diff(u,v) for u,v in zip(fa,fb)],isolated=[diff(u,v) for u,v in zip(fa,fc)])
        print(rec,flush=True)
        data.append(rec)
    e=diff(a.decode_logits(),b.decode_logits())
    rows=[]
    for i in range(28):
        col=int(a.col)
        ks=diff(a.cache.key_cache[i][:,:,col],b.cache.key_cache[i][:,:,col])
        vs=diff(a.cache.value_cache[i][:,:,col],b.cache.value_cache[i][:,:,col])
        rows.append([ks,vs])
    print("all",e,"first cache diff",[(i,z) for i,z in enumerate(rows) if z[0][0]+z[1][0]][:2],flush=True)
    # Use the actual model's BF16 down factors, including outlier hidden channels.
    widths=(4112,4128,4160,4224,4352,4608)
    diffs={}
    for size in widths:
        totals=torch.zeros((2,),device="cuda",dtype=torch.long)
        for i,(w,_,l,_) in enumerate(a.packed):
            joined=pad(torch.cat([w,l],0),(0,0,0,size-4112))
            for _ in range(10):
                act=(torch.randn_like(x).float()*model.model.layers[i].input_layernorm.weight.float()).bfloat16()
                out=linear(act,joined)
                totals[0]+=(linear(act,w)!=out[:,:4096]).sum()
                totals[1]+=(linear(act,l)!=out[:,4096:4112]).sum()
        diffs[size]=totals.tolist()
    print("BF16 data",diffs,flush=True)
    runtime.save("next/join_diagnostics.json",dict(layers=data,logits=e,cache=rows,widths=diffs))


class Debug(unittest.TestCase):
    def test_isolate(self):
        diagnostics()
