"""Two optional single-token GQA paths. Read only live keys in each prompt."""
import torch
import triton
import triton.language as tl


@triton.jit
def _two_queries(Q,K,V,Y,POS,COL,T:tl.constexpr, BLOCK:tl.constexpr):
    bh=tl.program_id(0)
    d=tl.arange(0,128)
    q0=tl.load(Q+bh*256+d).to(tl.float32)
    q1=tl.load(Q+bh*256+128+d).to(tl.float32)
    last=tl.load(COL).to(tl.int32)
    first=last-tl.load(POS+bh//8).to(tl.int32)
    a0=tl.zeros([128],tl.float32)
    a1=tl.zeros([128],tl.float32)
    z0=0.
    z1=0.
    m0=-float("inf")
    m1=-float("inf")
    for lo in range(first,last+1,BLOCK):
        n=lo+tl.arange(0,BLOCK)
        off=(bh*T+n[:,None])*128+d[None,:]
        keys=tl.load(K+off,n[:,None]<=last,other=0.).to(tl.float32)
        vals=tl.load(V+off,n[:,None]<=last,other=0.).to(tl.float32)
        # Base-2 exponential, score divided by sqrt(128).
        u0=tl.where(n<=last,tl.sum(q0[None,:]*keys,1)*0.1275174308246,-float("inf"))
        u1=tl.where(n<=last,tl.sum(q1[None,:]*keys,1)*0.1275174308246,-float("inf"))
        b0=tl.maximum(m0,tl.max(u0,0))
        b1=tl.maximum(m1,tl.max(u1,0))
        r0=tl.exp2(m0-b0)
        r1=tl.exp2(m1-b1)
        p0=tl.exp2(u0-b0)
        p1=tl.exp2(u1-b1)
        a0=r0*a0+tl.sum(p0[:,None]*vals,0)
        a1=r1*a1+tl.sum(p1[:,None]*vals,0)
        z0=r0*z0+tl.sum(p0,0)
        z1=r1*z1+tl.sum(p1,0)
        m0=b0
        m1=b1
    tl.store(Y+bh*256+d,a0/z0)
    tl.store(Y+bh*256+128+d,a1/z1)


def offsets(batch,length,positions,col):
    # Treat each (row,kv head) as a separate sequence with two queries.
    cuq=torch.arange(batch*8+1,device=col.device,dtype=torch.int32)*2
    starts=torch.arange(batch*8+1,device=col.device,dtype=torch.int32)*length
    idx=positions.reshape(-1).repeat_interleave(8).int()
    starts[:-1].add_(col.int()-idx)
    return cuq,starts,idx+1


@triton.jit
def _live_heads(POS,COLUMN,ALIVE,STARTS,LENS,QUERY,T:tl.constexpr,N:tl.constexpr,
                GROUP:tl.constexpr):
    h=tl.arange(0,N)
    p=tl.load(POS+h//8).to(tl.int32)
    last=tl.load(COLUMN).to(tl.int32)
    live=tl.load(ALIVE+h//8)
    # A stopped row can never be reactivated within this rollout. Read just
    # its most recent KV pair, leaving every active row's range unchanged.
    observed=tl.where(live,p,0)
    tl.store(STARTS+h,h*T+last-observed)
    tl.store(LENS+h,1+observed)
    if GROUP:
        # The dead row's sixteen dummy queries can all use one of its
        # heads. The other seven CTAs see empty ranges. Never move an
        # active Q or KV, including rows after the inactive one.
        tl.store(QUERY+h,tl.where(live,h*2,(h//8)*16))


class ActiveOffsets:
    """Allocate once, outside graph capture. All Q lengths are exactly two."""
    def __init__(self,batch,length,device,group=False):
        self.n=batch*8
        if self.n&(self.n-1):
            raise ValueError("ActiveOffsets needs a power-of-two batch")
        self.length=length
        self.group=group
        self.queries=torch.arange(self.n+1,device=device,dtype=torch.int32)*2
        self.starts=torch.arange(self.n+1,device=device,dtype=torch.int32)*length
        self.used=torch.empty(self.n,device=device,dtype=torch.int32)

    def __call__(self,positions,col,alive):
        _live_heads[(1,)](positions,col,alive,self.starts,self.used,self.queries,self.length,
                          self.n,self.group,num_warps=2)
        return self.queries,self.starts,self.used,16 if self.group else 2


def attention(engine,q,k,v,pos,col,offset=None):
    b=len(q)
    cap=k.shape[2]
    if engine=="flash":
        cuq,cuk,used=offset[:3]
        largest=offset[3] if len(offset)>3 else 2
        return torch.ops.aten._flash_attention_forward(
            q.view(-1,1,128),k.view(-1,1,128),v.view(-1,1,128),
            cuq,cuk,largest,cap,0.,False,False,seqused_k=used)[0].reshape_as(q)
    if engine.startswith("window"):
        n=int(engine[6:])
        y=torch.empty_like(q)
        _two_queries[(b*8,)](q,k,v,y,pos,col,cap,n,num_warps=4 if n<64 else 8)
        return y
    raise ValueError(engine)
