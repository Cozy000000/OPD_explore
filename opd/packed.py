"""Padding-free variable-length Qwen prefill for the two training backbones.

Tensors are packed in row-major order. Never mix attention across prompts.
The PyTorch ATen FlashAttention interface is the one from torch 2.7.1+cu126.
"""
import torch
from .models import Trajectory,hidden


class Varlen(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,cu,maxlen):
        y,lse,rng,unused,_=torch.ops.aten._flash_attention_forward(
            q,k,v,cu,cu,maxlen,maxlen,0.,True,False)
        ctx.save_for_backward(q,k,v,y,lse,cu,rng,unused)
        ctx.maxlen=maxlen
        return y

    @staticmethod
    def backward(ctx,dy):
        q,k,v,y,lse,cu,rng,unused=ctx.saved_tensors
        grads=torch.ops.aten._flash_attention_backward(
            dy.contiguous(),q,k,v,y,lse,cu,cu,ctx.maxlen,ctx.maxlen,0.,True,rng,unused)
        return *grads,None,None


def compact(traj):
    lengths = traj.prompt+traj.response-1
    cap = int(lengths.max())
    j = torch.arange(cap,device=lengths.device)
    valid = j[None,:]<lengths[:,None]
    live = (j[None,:]>=traj.prompt[:,None]-1)[valid]
    pos = j.expand(len(lengths),-1)[valid]
    ids=traj.ids[:,:cap][valid]
    cu = torch.nn.functional.pad(lengths.cumsum(0,dtype=torch.int32),(1,0))
    return ids,pos,cu,cap,live


def packed_hidden(model,data,fp32_residual):
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    ids,pos,cu,cap,live = data
    core = model.model
    x = core.embed_tokens(ids)
    cos,sin = core.rotary_emb(x,pos[None,:])
    if fp32_residual:
        x=x.float()
    for layer in core.layers:
        y = layer.input_layernorm(x)
        a = layer.self_attn
        shape = (len(y),-1,a.head_dim)
        q = a.q_norm(a.q_proj(y).view(shape))
        k = a.k_norm(a.k_proj(y).view(shape))
        v = a.v_proj(y).view(shape)
        q,k = apply_rotary_pos_emb(q,k,cos[0],sin[0],unsqueeze_dim=1)
        z = Varlen.apply(q,k,v,cu,cap)
        x = x+a.o_proj(z.reshape(len(x),-1))
        x = x+layer.mlp(layer.post_attention_layernorm(x))
    return core.norm(x[live])


def train_pair(t,packed,clock):
    tr = Trajectory.unpack(packed)
    data=compact(tr)
    clock.mark("trajectory")
    with torch.no_grad():
        xt=packed_hidden(t.teacher,data,False)
    clock.mark("teacher")
    if t.packing == "packed":
        xs=packed_hidden(t.student,data,True)
    elif t.packing == "teacher":
        xs=hidden(t.student,tr.inputs())
    else:
        raise ValueError(t.packing)
    clock.mark("student")
    return tr,xs,xt
