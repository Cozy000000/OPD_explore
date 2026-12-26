"""Frozen public heads on four width combinations with a common OPD schedule."""
import time
import torch

from . import runtime, stream_teacher, width_plan as p
from .analysis import read
from .distributed import load_head, barrier, gather_records
from .head_probe import transfer
from .kernels import _tile
from .models import Questions, GraphSampler, load_model, lora_parameters
from .online import prompt_hash
from .stream_model import Engine, state_digest


class Frozen(Engine):
    """Reuse prompt delivery, streaming prefill and checkpoint restoration from Engine."""
    def __init__(self, rank, task):
        self.rank,self.task = rank,task
        self.data = Questions()
        self.width = self.data.max_prompt
        a,b,d,t = p.MODELS[task]
        self.parameters = []
        self.opts = []
        if rank:
            self.net = load_model(p.model(a),True,7)
            self.parameters = lora_parameters(self.net)
            self.sampler = GraphSampler(self.net,p.s.BATCH,self.width,p.s.LIMIT)
            self.sampler.capture()
            self.w = self.net.lm_head.weight
            self.t = load_head(p.model(b),"lm_head.weight")
        else:
            self.net = load_model(p.model(b))
            self.tape = stream_teacher.Tape(self.net,p.s.BATCH,self.width)
            self.w = load_head(p.model(a),"model.embed_tokens.weight")
            self.t = self.net.lm_head.weight
        assert self.w.shape==(p.s.V,d) and self.t.shape==(p.s.V,t)
        assert not self.w.requires_grad and not self.t.requires_grad
        self.cuts = p.protocol()["cuts"]
        barrier()

    @torch.no_grad()
    def reset(self, seed):
        if self.rank:
            torch.cuda.manual_seed(seed)
            for param in self.parameters:
                if param.shape[0]==8:
                    torch.nn.init.kaiming_uniform_(param,a=5**.5)
                else:
                    param.zero_()
            self.body_opt = torch.optim.AdamW(self.parameters,lr=1.e-5,fused=True)
            self.opts = [(self.parameters,self.body_opt)]
            self.body_opt.zero_grad(set_to_none=True)


def project(hs,ht,w,t,n,block):
    assert len(hs)==len(ht) and len(hs)>0
    loss = hs.new_empty(len(hs),dtype=torch.float32)
    gh = torch.empty_like(hs)
    for lo in range(0,len(hs),block):
        ix = slice(lo,lo+block)
        r,z = _tile(hs[ix],ht[ix],w,t,1.,0,False)
        loss[ix] = r[0]
        gh[ix] = z/n
    return loss,gh


def send(buf,src,key,count):
    assert buf.is_contiguous() and buf.numel()>0
    count[key] += buf.nbytes
    transfer(buf,src)


def answer(buf,src,n,d,m,count):
    k = 1 if m==n else m
    assert buf.numel()==2*m*d+4*k
    gh = buf[:2*m*d].view(torch.bfloat16).reshape(m,d)
    loss = buf[2*m*d:].view(torch.float32)
    if src is not None:
        scalar,g = src
        gh.copy_(g)
        loss.copy_(scalar.sum()/n if n==m else scalar)
    send(buf,0,"gradient",count)
    count["gradient"] -= loss.nbytes
    count["loss"] += loss.nbytes
    return loss,gh


@torch.no_grad()
def exchange(rank,local,w,t,mode):
    n,d,u = len(local),w.shape[1],t.shape[1]
    m = p.prefix(n,mode)
    size = p.tile(mode)
    assert local.is_contiguous() and local.dtype==torch.bfloat16
    count = dict(student=0, teacher=0, gradient=0, loss=0)
    hs = local if rank else local.new_empty((m,d))
    ht = local.new_empty((n-m,u)) if rank else local[m:]
    if m:
        send(hs[:m],1,"student",count)
    if m<n:
        send(ht,0,"teacher",count)
    if m:
        k = 1 if n==m else m
        buf = local.new_empty(2*m*d+4*k,dtype=torch.uint8)
    if not rank:
        if m:
            out = project(hs,local[:m],w,t,n,size)
            answer(buf,out,n,d,m,count)
        return None,None,count
    if m and (mode=="serial" or m==n):
        first,g0 = answer(buf,None,n,d,m,count)
    if m==n:
        return first[0],g0,count
    tail,g1 = project(hs[m:],ht,w,t,n,size)
    if not m:
        return tail.sum()/n,g1,count
    if mode=="dual":
        first,g0 = answer(buf,None,n,d,m,count)
    return torch.cat((first,tail)).sum()/n,torch.cat((g0,g1)),count


def timed(fn):
    barrier()
    start = time.perf_counter_ns()
    out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns()-start)*1.e-6,out


@torch.no_grad()
def link(t,idx):
    """P2P-only, same message counts and dtypes as exchange, no KL or model calls."""
    rows = []
    d,u = t.w.shape[1],t.t.shape[1]
    for n in p.SIZES:
        ops = {}
        for mode in p.LINK:
            count = p.fields(n,mode,d,u)
            m = p.prefix(n,mode)
            packets = []
            if m:
                packets.append((t.w.new_zeros((m,d)),1))
            if m<n:
                packets.append((t.t.new_zeros((n-m,u)),0))
            if m:
                packets.append((t.w.new_zeros(count["gradient"]+count["loss"],dtype=torch.uint8),0))
            assert sum(buf.nbytes for buf,_ in packets)==sum(count.values())
            ops[mode] = packets
        times = []
        for j in range(-3,p.LINK_REP):
            for mode in p.link_order(idx,j):
                ms,_ = timed(lambda:[transfer(buf,src) for buf,src in ops[mode]])
                if j>=0:
                    times.append(ms)
        a,b = gather_records(times)
        at = 0
        for j in range(p.LINK_REP):
            for mode in p.link_order(idx,j):
                rows.append(dict(n=n,mode=mode,index=j,ms=max(a[at],b[at]),ranks=[a[at],b[at]],
                                 total=sum(buf.nbytes for buf,_ in ops[mode])))
                at += 1
    return rows


def update(t,mode,inputs,seed):
    barrier()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    if t.rank:
        t.body_opt.zero_grad(set_to_none=True)
        tr,wire,local = t.learner(inputs,seed,t.cuts,False)
    else:
        local,wire = t.teacher(t.cuts)
    n = len(local)
    assert 1<=n<=p.s.BATCH*p.s.LIMIT
    hs = local.detach().contiguous()
    loss,gh,count = exchange(t.rank,hs,t.w,t.t,mode)
    if t.rank:
        local.backward(gh)
        t.body_opt.step()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns()-start)*1.e-9
    peak = torch.cuda.max_memory_allocated()/2**20
    data = dict(tokens=n,token_bytes=wire,seconds=elapsed,peak_mib=peak,count=count,hidden=prompt_hash(hs))
    if t.rank:
        data.update(packet=prompt_hash(tr.pack()),kl=float(loss),gradient=prompt_hash(gh),
                    body=state_digest(t.parameters,t.body_opt),responses=tr.response.tolist())
    a,b = gather_records(data)
    assert a["tokens"]==b["tokens"] and a["token_bytes"]==b["token_bytes"]
    assert a["count"]==b["count"]==p.fields(n,mode,t.w.shape[1],t.t.shape[1])
    out = dict(mode=mode,tokens=n,token_bytes=wire,seconds=max(a["seconds"],b["seconds"]),
               wall=[a["seconds"],b["seconds"]],peak_mib=[a["peak_mib"],b["peak_mib"]],
               count=count,head_bytes=sum(count.values()),prefix=p.prefix(n,mode),
               teacher=a["hidden"],student=b["hidden"],
               **{k:b[k] for k in ("packet","kl","gradient","body","responses")})
    return out,hs


@torch.no_grad()
def probe(t,hs,idx):
    rows = []
    for j in range(p.REPEAT):
        for mode in p.order(idx,j):
            ms,(loss,gh,count) = timed(lambda:exchange(t.rank,hs,t.w,t.t,mode))
            rec = dict(ms=ms,count=count)
            if t.rank:
                rec.update(gradient=prompt_hash(gh),kl=float(loss))
            a,b = gather_records(rec)
            assert a["count"]==b["count"]
            rows.append(dict(mode=mode,index=j,ms=max(a["ms"],b["ms"]),ranks=[a["ms"],b["ms"]],
                             head_bytes=sum(count.values()),gradient=b["gradient"],kl=b["kl"]))
    return rows


def train(t,idx,pair):
    seed = p.SEEDS[t.task][idx]
    name = p.path(t.task,idx)
    digest = runtime.digest(runtime.ROOT/p.PROTO)
    if (runtime.ROOT/name).is_file():
        old = read(name)
        assert old["spec"]==digest and old["complete"]
        return
    t.reset(seed)
    links = link(t,idx)
    batch = p.s.BATCH
    ids = t.data.order(seed,p.STEPS*batch)
    observations = []
    for j in range(p.STEPS):
        inputs = t.data.batch(ids[j*batch:(j+1)*batch]) if t.rank else None
        origin = t.copy()
        draw = seed*10000+j
        rows = []
        for mode in p.order(idx,j):
            t.restore(origin)
            result,hs = update(t,mode,inputs,draw)
            rows.append(result)
            if mode=="local":
                after = t.copy()
        t.restore(after)
        assert len({x["packet"] for x in rows})==len({x["student"] for x in rows})==1
        probes = probe(t,hs,idx+j//6) if j in p.PROBES else []
        observations.append(dict(index=j,seed=draw,rows=rows,probe=probes))
        if t.rank and (j+1)%6==0:
            print("width",t.task,seed,j+1,[(x["mode"],round(x["seconds"],4)) for x in rows],flush=True)
    if t.rank:
        runtime.save(name,dict(spec=digest,pair=pair,seed=seed,idx=idx,task=t.task,complete=True,
                                metadata=runtime.manifest(),links=links,observations=observations))
    barrier()


def execute(rank,k,task,gate):
    torch.use_deterministic_algorithms(True)
    t = Frozen(rank,task)
    gate.wait()
    for j,mode in enumerate(p.ARMS):
        t.reset(9580+j)
        ids = t.data.order(3251+j,p.s.BATCH)
        update(t,mode,t.data.batch(ids) if rank else None,6324100+j)
    gate.wait()
    for idx in range(k,len(p.SEEDS[task]),3):
        train(t,idx,p.s.PAIRS[k])
        gate.wait()
