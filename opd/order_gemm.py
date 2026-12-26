"""Fixed-16 BF16 decoder GEMMs with explicit reduction orders and layout options.

Inputs are read-only model weights. A tile permutation copies the BF16 bits
once before capture. There is no adapter merge or numeric cast in packing.
Two- and four-way sums use FP32 partial results. A private CUDA Graph owns
each scratch tensor. We never dispatch a configuration on a different shape.
"""
from statistics import median
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# (number of output features, number of input features) for each frozen linear.
SHAPES = {"qkv": (4096, 1024), "out": (1024, 2048), "gate": (6144, 1024),
          "down": (1024, 3072), "head": (151936, 1024)}


@triton.jit
def _stage(X, W, Y, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
           S: tl.constexpr, SPLITS: tl.constexpr, PACKED: tl.constexpr):
    pid=tl.program_id(0)
    p=pid%SPLITS
    tile=pid//SPLITS
    rows=tl.arange(0,16)
    cols=tl.arange(0,BN)
    n=tile*BN+cols
    k=tl.arange(0,S)
    a=tl.zeros((16,BN),tl.float32)
    for i in range(0,K,S*SPLITS):
        start=i+p*S
        x=tl.load(X+rows[:,None]*K+start+k[None,:])
        if PACKED:
            off=(tile*K+start)*BN+cols[:,None]*S+k[None,:]
        else:
            off=n[:,None]*K+start+k[None,:]
        w=tl.load(W+off)
        a=tl.dot(x,tl.trans(w),a)
    tl.store(Y+(p*16+rows[:,None])*N+n[None,:],a)


@triton.jit
def _merge(A, Y, STRIDE: tl.constexpr, PARTS: tl.constexpr, ORDER: tl.constexpr):
    i=tl.program_id(0)*256+tl.arange(0,256)
    x=tl.load(A+i)
    y=tl.load(A+STRIDE+i)
    if PARTS==2:
        z=x+y
    else:
        u=tl.load(A+2*STRIDE+i)
        v=tl.load(A+3*STRIDE+i)
        if ORDER==0:
            z=((x+y)+u)+v
        elif ORDER==1:
            z=(x+y)+(u+v)
        elif ORDER==2:
            z=(x+u)+(y+v)
        else:
            z=(x+v)+(y+u)
    tl.store(Y+i,z)


@triton.jit
def _single(X,W,Y,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,
            S:tl.constexpr,PARTS:tl.constexpr,PACKED:tl.constexpr):
    # Batched dot keeps a separate FP32 fragment for each subsequence.
    # Only two partials are used here to make the final addition unique.
    tile=tl.program_id(0)
    p=tl.arange(0,PARTS)
    rows=tl.arange(0,16)
    cols=tl.arange(0,BN)
    n=tile*BN+cols
    k=tl.arange(0,S)
    a=tl.zeros((PARTS,16,BN),tl.float32)
    for i in range(0,K,S*PARTS):
        start=i+p*S
        f=start[:,None,None]+k[None,None,:]
        x=tl.load(X+rows[None,:,None]*K+f)
        if PACKED:
            off=(tile*K+start[:,None,None])*BN+cols[None,:,None]*S+k[None,None,:]
        else:
            off=n[None,:,None]*K+f
        w=tl.load(W+off)
        a=tl.dot(x,tl.permute(w,0,2,1),a)
    tl.store(Y+rows[:,None]*N+n[None,:],tl.sum(a,0))


def transform(w, cfg):
    if not cfg or not cfg["pack"]:
        return w
    n,k=w.shape
    bn,s=cfg["bn"],cfg["stripe"]
    return w.view(n//bn,bn,k//s,s).transpose(1,2).contiguous().view(n,k)


def apply(x, w, cfg):
    if not cfg:
        return F.linear(x,w)
    n,k=w.shape
    assert x.shape==(16,k) and x.is_contiguous() and w.is_contiguous()
    assert w.dtype==x.dtype==torch.bfloat16
    assert x.device==w.device and x.is_cuda
    bn,s,p=cfg["bn"],cfg["stripe"],cfg["parts"]
    assert n%bn==k%(p*s)==0 and p in (1,2,4)
    y=x.new_empty((16,n))
    args=(n,k,bn,s,p,cfg["pack"])
    launch=dict(num_warps=cfg["warps"],num_stages=cfg["stages"])
    if cfg.get("single"):
        assert p==2
        _single[(n//bn,)](x,w,y,*args,**launch)
    else:
        z=y if p==1 else torch.empty((p,16,n),device=x.device,dtype=torch.float32)
        _stage[(p*n//bn,)](x,w,z,*args,**launch)
        if p>1:
            _merge[(16*n//256,)](z,y,16*n,p,cfg["order"],num_warps=2)
    return y


def graph_times(fn, copies=1, samples=22):
    """Cycle through different real-sized weights with a working set larger than L2."""
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for _ in range(copies):
            fn()
    events=[torch.cuda.Event(enable_timing=True) for _ in range(samples+4)]
    for e in events:
        e.record()
        graph.replay()
    torch.cuda.synchronize()
    vals=[a.elapsed_time(b)*1000./copies for a,b in zip(events[3:],events[4:])]
    return dict(us=median(vals),spread=[min(vals),max(vals)])


def configs(parts, stripe, order):
    """Vary only dimensions that leave the candidate arithmetic intact."""
    if parts==1:
        sizes=((16,32,1,3),(16,64,1,3),(16,64,2,4),(16,128,2,3),
               (16,128,4,4),(16,256,4,4),(32,64,2,3),(32,128,2,4),
               (32,128,4,3),(32,256,4,3),(64,32,2,4),(64,64,2,3),
               (64,64,4,4),(64,128,4,3),(128,64,4,3),(128,128,4,3))
    else:
        sizes=[(bn,stripe,nw,st) for bn,nw,st in
               ((16,1,3),(16,2,4),(32,2,3),(32,4,4),(64,2,4),(64,4,3),(128,4,3))
               if stripe*bn<=16384 and stripe<=256]
    for bn,s,nw,st in sizes:
        for packed in (False,True):
            for single in ((False,True) if parts==2 and nw>=2 and bn*stripe<=4096 else (False,)):
                yield dict(bn=bn,stripe=s,parts=parts,order=order,warps=nw,
                           stages=st,pack=packed,single=single)


def calibration_trials(k):
    yield dict(bn=32,stripe=64,parts=1,order=0,warps=2,stages=3,pack=False)
    for p in (2,4):
        for s in (16,32,64,128,256):
            if k%(p*s):
                continue
            for j in range(1 if p==2 else 4):
                yield dict(bn=32,stripe=s,parts=p,order=j,warps=2,stages=3,pack=False)


def check_data(key, repetitions):
    n,k=SHAPES[key]
    # The head already exceeds L2. Smaller linears are measured in layer order.
    def normal(*shape):
        return torch.randn(shape,device="cuda",dtype=torch.bfloat16)
    w=[normal(n,k) for _ in range(repetitions)]
    x=[(normal(16,k).float()*torch.empty((1,k),device="cuda").uniform_(-6.,6.).exp2()).bfloat16()
       for _ in w]
    gold=[F.linear(a,b) for a,b in zip(x,w)]
    return x,w,gold


@torch.no_grad()
def calibrate(key):
    n,k=SHAPES[key]
    times=3 if key=="head" else 28
    x,w,ref=check_data(key,times)
    def screen(cfg,repeat):
        weights=[transform(t,cfg) for t in w]
        def op():
            return [apply(a,b,cfg) for a,b in zip(x,weights)]
        # Count BF16 word differences including signed zero.
        bad=int(torch.stack([(v.view(torch.int16)!=u.view(torch.int16)).sum()
                             for v,u in zip(op(),ref)]).sum())
        row=dict(options=cfg,mismatch=bad)
        if repeat and bad==0:
            r=graph_times(op)
            row.update(us=r["us"]/times,range_us=[q/times for q in r["spread"]])
        return row
    start=screen(None,True)
    # Use a fixed diagnostic block width when identifying the accumulation order.
    # A fresh comparison is still required for every layout and launch shape.
    search=[]
    candidates=[]
    for cfg in calibration_trials(k):
        if cfg["parts"]>1 and candidates and candidates[0]["parts"]==1:
            break
        row=screen(cfg,False)
        search.append(row)
        if not row["mismatch"]:
            candidates.append(cfg)
    timings=[]
    for c in candidates:
        for cfg in configs(c["parts"],c["stripe"],c["order"]):
            try:
                timings.append(screen(cfg,True))
            except triton.runtime.errors.OutOfResources:
                timings.append(dict(options=cfg,error="resource limit",mismatch=None))
    end=screen(None,True)
    ref_us=median((start["us"],end["us"]))
    matched=[r for r in timings if r.get("us") and r["mismatch"]==0]
    fastest=min(matched,key=lambda r:r["us"],default=None)
    choice=fastest if fastest and fastest["us"]<.97*ref_us else None
    return dict(shape=[n,k],elements=times*16*n,weights_bytes=times*n*k*2,
                original=[start,end],baseline_us=ref_us,arithmetic=search,timings=timings,
                best=fastest,choice=choice["options"] if choice else None)
