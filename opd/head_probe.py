"""Measure trainable-head reverse KL on real, fixed Qwen3 activations.

Every group has one student on local rank 1, one teacher on local rank 0.
Use validation rollouts before measurement. No adapter is modified on disk.
"""
from datetime import timedelta
import os
import time
import uuid

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from . import runtime,head_codec as c,head_theory as h,gpu_pairs
from .analysis import read
from .distributed import barrier,gather_records,load_head
from .fast_decode import FastSampler
from .gemm import product
from .kernels import _row_stats
from .measure import deviation
from .models import Questions,Trajectory,load_model
from .online import prompt_hash
from .packed import compact,packed_hidden
from .six_worker import start


PAIRS=("01","23","45")
SEEDS=(6803,6823,6833)
RANKS=(8,64,128)
SIZES=(128,512,592,640,1024,4096,4746,8192)
ARMS=("teacher_hidden","plain32","coded32","plain16","coded16")
PROTO="next/headprobe_protocol.json"
ROOT=runtime.ROOT/"next"
D,T,V=1024,4096,151936
BLOCK=1024
WARM=2
FULL_REPEATS=10
LINK_REPEATS=30


def order(j):
    row=[ARMS[(j+i)%5] for i in (0,1,-1,2,-2)]
    return row if j%10<5 else row[::-1]


def protocol():
    return dict(sizes=list(SIZES),ranks=list(RANKS),seeds=list(SEEDS),physical=gpu_pairs.mapping(),
        arms=list(ARMS),schedules=[order(j) for j in range(10)],warmup=WARM,transfer=LINK_REPEATS,
        head=FULL_REPEATS,block=BLOCK,d=D,teacher=T,vocab=V,
        question="How much traffic and time does the rank-dependent coordinate protocol save?",
        sample="Three independent rollout seeds, one per GPU pair. Rotate ranks 8/64/128. All arms share tensors within a condition.",
        model="Qwen3 0.6B student with the base embedding frozen plus an independent additive output LoRA. Q,V residuals start at zero. Qwen3 8B teacher.",
        factors="A and B sampled once per condition from normals of standard deviations 1/sqrt(d) and .005/sqrt(r). Both nonzero. No optimizer steps.",
        positions="GSM8K validation in groups of 16 until 8192 live tokens. Uniform permutation of the collected positions followed by nested prefixes.",
        arithmetic="BF16 hidden and frozen matrices. FP32 logits, LoRA factors, KL and gradient contractions with TF32 off. BF16 return optionally casts all gradient fields, always FP32 KL.",
        reference="Separate FP32 full-vocabulary log_softmax + autograd on identical inputs at every token count.",
        routes="Send teacher activations and compute on student, or send student activations and return one packet with G, both factor gradients and one KL scalar.",
        pack="Public orthogonal frame for [1,W0] cached. Refresh small factor corrections outside step, measure refresh separately. Coded uses at most the two-way bound, even where one-way wins.",
        clock="Alternating within condition, max of two synchronized host times per exchange. Transfer alone has preallocated buffers. Head includes projections, reverse KL, packing, communication and recovery.",
        concurrency="Three independent two-rank NCCL groups. Each phase has a six-rank CPU start gate. No cross-group reduction. Report descriptive ranges, no inference on hardware.",
        scope="No generation or backbone timing, weight refresh traffic, activation exchange overlap, clipping or model training in this diagnostic. Per-case latencies, not convergence.",
        tolerance="Compare to independent FP32 via max relative norm over G, dA and dB, and absolute loss differences. Record errors without selecting cases by tolerance.",
        source={f:runtime.digest(runtime.PROJECT/f) for f in ("opd/head_codec.py","opd/head_theory.py","opd/head_probe.py",
            "opd/kernels.py","opd/gemm.py","opd/packed.py")})


def sizes(n,r,arm):
    if arm=="teacher_hidden":
        return n*T,0,2*n*T
    if arm not in ARMS:
        raise ValueError(arm)
    narrow=arm.endswith("16")
    extra=r*(V-1-D)+r*(min(n,D)-r) if arm.startswith("coded") else r*(V+D)
    words=n*D+extra
    return n*D,words+1,2*n*D+words*(2 if narrow else 4)+4


def rounds(phase):
    return [RANKS[(phase+j)%3] for j in range(3)]


class AdapterHead(torch.nn.Module):
    def __init__(self,w,a,b):
        super().__init__()
        self.weight=w
        self.a=a
        self.b=b

    def forward(self,x):
        y=x.reshape(-1,x.shape[-1])
        z=product(y,self.weight,transpose=True)
        z.addmm_(y.float()@self.a.T,self.b.T)
        return z.view(*x.shape[:-1],len(self.weight))


@torch.no_grad()
def activations(model,rank,questions,seed,n):
    ids=[]
    hidden=[]
    for j in range(8):
        if rank==1:
            inp=questions.batch(questions.heldout[16*j:16*(j+1)])
            data=model.generate(*inp,seed*100+2*j).pack()
            code=torch.tensor(list(data.shape),device="cuda")
        else:
            code=torch.empty(2,dtype=torch.long,device="cuda")
        dist.broadcast(code,1)
        if rank==0:
            data=torch.empty(code.tolist(),device="cuda",dtype=torch.long)
        dist.broadcast(data,1)
        traj=Trajectory.unpack(data)
        net=model.model if rank==1 else model
        z=packed_hidden(net,compact(traj),rank==1)
        assert z.dtype==torch.bfloat16 and len(z)==int(traj.response.sum())
        ids.append(dict(packet=prompt_hash(data),tokens=len(z),group=j,first_question=16*j))
        hidden.append(z)
        if sum(len(x) for x in hidden)>=n:
            break
    total=sum(map(len,hidden))
    if total<n:
        raise ValueError("Not enough live words in held-out trajectories")
    rand=torch.Generator().manual_seed(seed*97+2)
    idx=torch.randperm(total,generator=rand)[:n].cuda()
    return torch.cat(hidden)[idx].contiguous(),ids


def transfer(buf,source):
    if source==dist.get_rank():
        dist.isend(buf,1-source).wait()
    else:
        dist.irecv(buf,source).wait()


@torch.no_grad()
def compute(hs,ht,w,wfloat,t,a,b):
    n=len(hs)
    x=hs.float()
    ha=x@a.T
    vb=torch.empty_like(ha)
    gh=torch.empty_like(x)
    gb=torch.zeros_like(b)
    losses=x.new_empty((n,))
    for start_at in range(0,n,BLOCK):
        q=slice(start_at,start_at+BLOCK)
        z=product(hs[q],w,transpose=True)
        z.addmm_(ha[q],b.T)
        zt=product(ht[q],t,transpose=True)
        grad=torch.empty_like(z)
        _row_stats[(len(z),)](z,zt,losses[q],grad,len(z),len(w),1.,0,4096,num_warps=8)
        vb[q]=grad@b
        gh[q]=grad@wfloat
        gb.addmm_(grad.T,ha[q])
        del grad,z,zt
    gh.addmm_(vb,a)
    return c.Grad(losses.sum()/n,gh/n,(vb.T@x)/n,gb/n,vb/n)


def reference(hs,ht,wfloat,t,a,b):
    n=len(hs)
    h=hs.float().requires_grad_()
    a=a.detach().requires_grad_()
    b=b.detach().requires_grad_()
    tf=t.float()
    value=0.
    for j in range(0,n,512):
        q=slice(j,j+512)
        z=h[q]@wfloat.T+(h[q]@a.T)@b.T
        lp=z.log_softmax(1)
        lq=(ht[q].float()@tf.T).log_softmax(1)
        objective=(lp.exp()*(lp-lq)).sum()/n
        objective.backward()
        value+=float(objective)
        del z,lp,lq,objective
    return c.Grad(h.new_tensor(value),h.grad,a.grad,b.grad)


def error(z,ref):
    return dict(kl=float(z.loss),loss=abs(float(z.loss)-float(ref.loss)),
           **{k:deviation(getattr(z,k),getattr(ref,k)) for k in ("h","a","b")})


class Exchange:
    def __init__(self,rank,local,w,wf,t,a,b,codec):
        self.rank=rank
        self.local=local
        n=len(local)
        self.args=w,wf,t,a,b
        self.codec=codec
        self.bfr=local.new_empty((n,T if rank==1 else D))
        self.out={}
        for k in ARMS[1:]:
            coded=k.startswith("coded")
            wire=torch.float32 if k.endswith("32") else torch.bfloat16
            self.out[k]=torch.zeros(codec.words(n,coded,wire),dtype=wire,device="cuda")
            assert sizes(n,len(a),k)[2]==n*D*2+self.out[k].nbytes

    def run(self,arm,link):
        rank=self.rank
        direct=arm=="teacher_hidden"
        sender=0 if direct else 1
        transfer(self.local if rank==sender else self.bfr,sender)
        if direct:
            if not link and rank==1:
                return compute(self.local,self.bfr,*self.args)
            return
        pkt=self.out[arm]
        coded=arm.startswith("coded")
        if rank==0 and not link:
            z=compute(self.bfr,self.local,*self.args)
            pkt=self.codec.pack(z,coded,pkt.dtype)
        transfer(pkt,0)
        if rank==1 and not link:
            return self.codec.unpack(self.local,pkt,coded)


def sample_calls(ex,ref,link,offset):
    repeats=LINK_REPEATS if link else FULL_REPEATS
    timings=[]
    output={}
    raw={}
    for j in range(-WARM,repeats):
        for label in order((j+offset)%10):
            barrier()
            start_time=time.perf_counter_ns()
            z=ex.run(label,link)
            torch.cuda.synchronize()
            elapsed=(time.perf_counter_ns()-start_time)/1.e6
            if j>=0:
                timings.append((j,label,elapsed))
            if j==0 and not link and ex.rank==1:
                output[label]=error(z,ref)
                raw[label]=z
    logs=gather_records(timings)
    rows=[]
    for x,y in zip(*logs,strict=True):
        assert x[:2]==y[:2] and min(x[2],y[2])>0.
        rows.append(dict(repeat=x[0],arm=x[1],ms=[x[2],y[2]]))
    if not link and ex.rank==1:
        for k,z in raw.items():
            output[k]["vs_direct"]=error(z,raw["teacher_hidden"])
    return rows,output


def timed(fn):
    barrier()
    t0=time.perf_counter_ns()
    x=fn()
    torch.cuda.synchronize()
    return x,gather_records((time.perf_counter_ns()-t0)/1.e6)


def study(rank,group,gate):
    pair=PAIRS[group]
    seed=SEEDS[group]
    path=f"next/headprobe_{pair}"
    if rank==1:
        data=Questions()
        net=load_model(runtime.STUDENT,True,seed)
        w=net.lm_head.weight
        t=load_head(runtime.TEACHER,"lm_head.weight")
    else:
        data=None
        net=load_model(runtime.TEACHER)
        w=load_head(runtime.STUDENT,"model.embed_tokens.weight")
        t=net.lm_head.weight
    assert w.shape==(V,D) and t.shape==(V,T)
    wf=w.float()
    base,init=timed(lambda:c.base_frame(wf))
    book=dict(pair=pair,seed=seed,setup_ms=init,
            frame_bytes=sum(z.nbytes for z in (base.d,base.proj,base.core)),trials=[],complete=False)
    sampler=None
    for phase in range(3):
        r=rounds(phase)[group]
        gen=torch.Generator().manual_seed(seed*41+r)
        a=(torch.randn((r,D),generator=gen)/D**.5).cuda()
        b=(torch.randn((V,r),generator=gen)*(.005/r**.5)).cuda()
        if rank==1:
            if sampler is None:
                net.lm_head=AdapterHead(w,a,b)
                sampler=FastSampler(net,16,data.max_prompt,engine="flash")
                sampler.capture()
            else:
                # A fresh graph is required when the adapter shapes change.
                del sampler
                net.lm_head=AdapterHead(w,a,b)
                sampler=FastSampler(net,16,data.max_prompt,engine="flash")
                sampler.capture()
        local,batches=activations(sampler if rank==1 else net,rank,data,seed,max(SIZES))
        packets=gather_records(batches)
        assert packets[0]==packets[1]
        hashes=gather_records([prompt_hash(a),prompt_hash(b)])
        assert hashes[0]==hashes[1]
        # A separate reference copy is used only by the student for the numerical check.
        teacher=local if rank==0 else local.new_empty((max(SIZES),T))
        transfer(teacher,0)
        cond=dict(phase=phase,adapter_rank=r,adapter=hashes[0],inputs=gather_records(prompt_hash(local)),
                  rollouts=batches,refresh={},cases=[])
        frames={}
        for short in (True,False):
            times=[]
            for k in range(6):
                obj,ms=timed(lambda:c.Codec(base,a,b,short))
                if k>0:
                    times.append(ms)
            frames[short]=obj
            cond["refresh"]["short" if short else "long"]=times
        for j,n in enumerate(SIZES):
            ex=Exchange(rank,local[:n],w,wf,t,a,b,frames[n<D])
            oracle=reference(local[:n],teacher[:n],wf,t,a,b) if rank else None
            gate.wait()
            link,_=sample_calls(ex,oracle,True,j+phase)
            gate.wait()
            head,errors=sample_calls(ex,oracle,False,j+phase)
            gate.wait()
            if rank==1:
                record=dict(n=n,bytes={m:sizes(n,r,m)[2] for m in ARMS},
                    theory=h.cost(n,D,T,V,r,kl=True),oracle=float(oracle.loss),
                    link=link,head=head,errors=errors)
                cond["cases"].append(record)
                print("head",pair,r,n,round(float(oracle.loss),6),
                      [round(max(z[k]["rel_l2"] for k in ("h","a","b")),8) for z in errors.values()],flush=True)
            del ex,oracle
        if rank==1:
            book["trials"].append(cond)
            runtime.save(path+".json",book)
    gate.wait()
    if rank==1:
        book["complete"]=True
        runtime.save(path+".json",book)
        runtime.save(path+"_environment.json",dict(**runtime.manifest(),spec=runtime.digest(runtime.ROOT/PROTO)))
    barrier()


def worker(idx,urls,which,gate,devices):
    group,rank=divmod(idx,2)
    pair=PAIRS[group]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==",".join(pair) and which=="outputs"
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.device_count()==2 and str(torch.cuda.get_device_properties(rank).uuid)==devices[pair][rank]
    if torch.cuda.mem_get_info()[0]<70*2**30:
        raise RuntimeError(f"GPU {pair[rank]} occupied")
    dist.init_process_group("nccl",init_method=urls[group],rank=rank,world_size=2,
              timeout=timedelta(minutes=10),device_id=torch.device("cuda",rank))
    try:
        study(rank,group,gate)
    finally:
        dist.destroy_process_group()


def launch():
    runtime.check_space()
    assert read(PROTO)==protocol()
    assert (ROOT/"host_load_summary.json").is_file()
    refs=[runtime.ROOT/f"head-probe-{uuid.uuid4().hex}" for _ in PAIRS]
    gate=mp.get_context("spawn").Barrier(6,timeout=600.)
    try:
        mp.spawn(start,args=("head",[p.as_uri() for p in refs],gate,gpu_pairs.mapping(),"outputs"),
                 nprocs=6,join=True)
    finally:
        for p in refs:
            p.unlink(missing_ok=True)
