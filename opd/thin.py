"""Small low-rank projections. Compare reduction orders against the actual BF16 GEMM."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(X,A,Z,P:tl.constexpr,S:tl.constexpr):
    b=tl.program_id(0)
    part=tl.program_id(1)
    rows=tl.arange(0,16)
    cols=tl.arange(0,S)
    acc=tl.zeros((16,16),tl.float32)
    for i in range(0,1024,P*S):
        off=(b*16+rows[:,None])*1024+i+part*S+cols[None,:]
        x=tl.load(X+off)
        a=tl.load(A+off)
        acc=tl.dot(x,tl.trans(a),acc)
    tl.store(Z+((b*P+part)*16+rows[:,None])*16+rows[None,:],acc)


def partial(x,a,p,s):
    z=torch.empty((len(x),p,16,16),dtype=torch.float32,device=x.device)
    _partial[(len(x),p)](x,a,z,p,s,num_warps=1,num_stages=2)
    return z


@triton.jit
def _mini(X,A,Z,P:tl.constexpr,S:tl.constexpr,ORDER:tl.constexpr):
    r=tl.arange(0,16)
    c=tl.arange(0,S)
    idx=tl.arange(0,P)
    acc=tl.zeros((P,16,16),tl.float32)
    for i in range(0,1024,P*S):
        off=r[None,:,None]*1024+i+idx[:,None,None]*S+c[None,None,:]
        x=tl.load(X+off)
        a=tl.load(A+off)
        acc=tl.dot(x,tl.permute(a,0,2,1),acc)
    if ORDER==0:
        value=tl.sum(acc,0)
    else:
        value=tl.zeros((16,16),tl.float32)
        for j in tl.static_range(P):
            part=tl.sum(tl.where(idx[:,None,None]==j,acc,0.),0)
            value=value+part
    tl.store(Z+r[:,None]*16+r[None,:],value)


def mini(x,a,mode):
    p,s,order=mode
    assert x.shape==a.shape==(16,1024)
    y=x.new_empty((16,16))
    _mini[(1,)](x,a,y,p,s,order,num_warps=p,num_stages=2)
    return y


@triton.jit
def _ordered(X,A,Z,S:tl.constexpr):
    r=tl.arange(0,16)
    c=tl.arange(0,S)
    acc=tl.zeros((16,16),tl.float32)
    for i in range(0,1024,S):
        off=r[:,None]*1024+i+c[None,:]
        x=tl.load(X+off)
        a=tl.load(A+off)
        acc=tl.dot(x,tl.trans(a),acc)
    tl.store(Z+r[:,None]*16+r[None,:],acc)


def ordered(x,a,mode):
    s,warps,stages=mode
    assert x.shape==a.shape==(16,1024)
    y=x.new_empty((16,16))
    _ordered[(1,)](x,a,y,s,num_warps=warps,num_stages=stages)
    return y
