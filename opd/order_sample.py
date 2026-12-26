"""Decode-only indexing and two-level full-vocabulary sampled argmax.

The log exponential variates are produced by the unchanged PyTorch generator.
Every row consumes the same number of variates regardless of EOS. An argmax
over ordered disjoint intervals followed by a leftmost argmax over their maxima
retains PyTorch's first-index tie rule on all finite inputs.
"""
import triton
import triton.language as tl
import torch


@triton.jit
def _gather(ID, W, OUT, TILE:tl.constexpr):
    r=tl.program_id(0)
    i=tl.program_id(1)*TILE+tl.arange(0,TILE)
    t=tl.load(ID+r)
    tl.store(OUT+r*1024+i,tl.load(W+t*1024+i))


@triton.jit
def _stage(X, Y, PEAK, INDEX, V:tl.constexpr, BLOCK:tl.constexpr, COUNT:tl.constexpr):
    r=tl.program_id(0)
    tile=tl.program_id(1)
    j=tile*BLOCK+tl.arange(0,BLOCK)
    a=tl.load(X+r*V+j,j<V,other=-float("inf")).to(tl.float32)
    y=tl.load(Y+r*V+j,j<V,other=0.)
    value,idx=tl.max(a-y,0,return_indices=True,return_indices_tie_break_left=True)
    tl.store(PEAK+r*COUNT+tile,value)
    tl.store(INDEX+r*COUNT+tile,tile*BLOCK+idx)


@triton.jit
def _pick(X,I,OUT,COUNT:tl.constexpr,SIZE:tl.constexpr):
    r=tl.program_id(0)
    j=tl.arange(0,SIZE)
    x=tl.load(X+r*COUNT+j,j<COUNT,other=-float("inf"))
    t=tl.argmax(x,0,tie_break_left=True)
    tl.store(OUT+r,tl.load(I+r*COUNT+t))


def lookup(ids,w,tile):
    assert ids.is_contiguous() and w.shape[1]==1024 and w.is_contiguous()
    assert not (1024%tile)
    out=w.new_empty((ids.numel(),1024))
    _gather[(len(out),1024//tile)](ids,w,out,tile,num_warps=2)
    return out


def sample(x,y,block,warps):
    assert x.device==y.device and x.ndim==2 and x.shape==y.shape
    assert x.is_contiguous() and y.is_contiguous() and y.dtype==torch.float32
    b,v=x.shape
    n=triton.cdiv(v,block)
    peak=y.new_empty((b,n))
    index=y.new_empty((b,n),dtype=torch.int32)
    result=y.new_empty((b,),dtype=torch.int64)
    _stage[(b,n)](x,y,peak,index,v,block,n,num_warps=warps)
    _pick[(b,)](peak,index,result,n,triton.next_power_of_2(n),num_warps=2)
    return result
