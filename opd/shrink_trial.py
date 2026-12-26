"""A paired intervention on LoRA reduction order within the installed inference engine."""
from datetime import timedelta
import hashlib
import os
import uuid

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from . import runtime,service,gpu_pairs
from .analysis import read
from .distributed import barrier,gather_records
from .long_run import load_lora,checksum_state
from .service_trial import compare_prefix,control
from .online import Online
from .math_run import IntegerQuestions
from .repeat_trial import SEEDS,PREFIX
from .measure import deviation
from .models import Trajectory
from .fast_decode import FastSampler
from .six_worker import start

ROOT=runtime.ROOT/"next"
MODES=("standard","shrink","invariant")
PAIRS=("01","23","45")
TASKS=("gsm","math")
ARMS=("full_a","cut132","cut192","full_b")
COINS=dict(full_a=.90,full_b=.90,cut132=.10,cut192=.625)
LENGTHS=dict(full_a=256,full_b=256,cut132=132,cut192=192)
CONFIG="next/lora_config/NVIDIA_A800_SXM4_80GB_SHRINK.json"
SPEC="next/shrink_protocol.json"


def config():
    # v0.23 selects the nearest M entry. Adjacent keys make the threshold exact.
    def tile(size):
        return dict(block_m=32,block_n=16,block_k=size,split_k=1,
                    num_warps=4,num_ctas=1,group_size_m=8,num_stages=2,max_nreg=None)
    return {"2":{str(k):{str(m):{"1024":{"8":tile(256 if m==127 else 32)}}
                  for m in (127,128)} for k in (1,2,3)}}


def order(j):
    return [ARMS[(i+j)%4] for i in (0,1,-1,2)]


def selected(mode,pair):
    return (MODES.index(mode)-PAIRS.index(pair))%3


def inputs():
    return {k:{str(s):read(f"next/train/{PREFIX[k]}full-{s}.json")["adapter"] for s in SEEDS[k]} for k in TASKS}


def spec():
    return dict(profiles=list(MODES),tasks=list(TASKS),students=inputs(),mapping=gpu_pairs.mapping(),
        phases=[[MODES[(pair+phase)%3] for pair in range(3)] for phase in range(3)],
        batches=4,orders=[order(i) for i in range(4)],uniforms=COINS,limits=LENGTHS,
        config=config(),options=service.OPTIONS,engine=service.packages(),reference="vLLM 0.23.0 on A800",
        reason="Exploratory follow-up to the prefix failure. Avoid using that selected state to assess the intervention.",
        treatment="Alter only shrink split_k via VLLM_TUNED_CONFIG_FOLDER. Benchmark VLLM_BATCH_INVARIANT=1 separately.",
        sample="All 24 full students after 100 steps in the fixed-update repeat. Same 128 held-out validation questions within task. No selection by scores.",
        exercise="At each fixed checkpoint and batch, run two full and two capped calls from identical states and random seeds. Fresh AdamW for each update. Do not retain changes.",
        pairing="Assign student j to pair j modulo 3. Rotate engine profile across pairs over three phases. Each configuration sees each assigned case on its own pair.",
        check="Full_a against full_b and each short call against full_a up to the cap including EOS. Report all violations, no filtering.",
        speed="Within task, pool tokens and seconds for both full calls. Bootstrap matched checkpoints within pair 20000 times; descriptive, shared items and only one host.",
        caution="Different profiles can change arithmetic and hence trajectories. Repeated-call stability is not equality with default, a guarantee across batch sizes, or proof of unbiasedness.",
        files="Archive configuration and hashes only. Installed library and checkpoints are unchanged.")


def check_probe(info,mode):
    assert info["profile"]==mode
    probe=info["probe"]
    assert probe["invariant"]==(mode=="invariant")
    for m,g in probe["measurements"].items():
        assert int(m) in (16,512)
        cfg=g["config"]
        assert cfg["split_k"]==((64 if int(m)<128 else 8) if mode=="standard" else 1)
        assert cfg["block_k"]==(256 if int(m)<128 else 32)
        assert g["positions"]==63*3*int(m)*8 and g["max_error"]<.005


def signature(packet,limit):
    """Hash prompt + visible response, its boundary, and EOS without retaining text."""
    tr=Trajectory.unpack(packet)
    stamps=[]
    for ids,n,m,ended in zip(tr.ids,tr.prompt.tolist(),tr.response.tolist(),tr.ended.tolist()):
        value=hashlib.sha256(f"{n}/{min(m,limit)}/{int(ended and m<=limit)}/".encode())
        value.update(ids[:n+min(m,limit)].numpy().tobytes())
        stamps.append(value.hexdigest())
    return stamps


def case(t,v,task,seed,j,profile,gate):
    q=t.data.heldout[j*32:(j+1)*32]
    initial=t.snapshot()
    idx=SEEDS[task].index(seed)
    noise=905000000+seed*100+2*j
    arms=order(idx+j)
    captures={}
    gradients={}
    data={}
    for label in arms:
        t.restore(initial)
        barrier()
        gate.wait()
        x,pack=t.update("full" if label.startswith("full") else "l2",q,noise,
                        u=COINS[label],graph=v)
        captures[label]=pack.cpu()
        gradients[label]=torch.cat([q.grad.flatten() for q in t.params])
        tags={str(h):signature(captures[label],h) for h in sorted(set(LENGTHS.values()))
              if label=="full_a" or LENGTHS[label]==h}
        info=gather_records(dict(**v.last,sha=runtime.digest(v.file),state=checksum_state(t),tags=tags))
        assert info[0]["state"]==info[1]["state"] and info[0]["sha"]==info[1]["sha"]
        assert (x["scheduled_cut"] or 256)==LENGTHS[label]
        data[label]=dict(seconds=x["seconds"],tokens=x["tokens"],kl=x["kl"],
                  wall=[g["wall"] for g in x["gpus"]],per_rank=[g["tokens"] for g in x["gpus"]],
                  ids=[g["ids_sha256"] for g in x["gpus"]],state=info[0]["state"],
                  digest={h:info[0]["tags"][h]+info[1]["tags"][h] for h in tags},
                  file=info[0]["sha"],limit=LENGTHS[label],load=max(a["load_s"] for a in info),
                  call=max(a["engine_s"] for a in info),adapter_id=info[0]["adapter"])
    assert len({x["file"] for x in data.values()})==1
    comps={}
    for label in ARMS[1:]:
        vlist=gather_records(compare_prefix(captures[label],captures["full_a"],LENGTHS[label]))
        comps[label]=dict(rows=vlist,grad=deviation(gradients[label],gradients["full_a"]))
        h=str(LENGTHS[label])
        mismatch={i for i,(a,b) in enumerate(zip(data[label]["digest"][h],data["full_a"]["digest"][h]))
                  if a!=b}
        assert mismatch=={16*r+f["index"] for r,row in enumerate(vlist) for f in row}
    t.restore(initial)
    return dict(task=task,profile=profile,seed=seed,group=j,noise=noise,order=arms,
                steps=data,comparisons=comps)


def measure(pair,phase,rank,gate):
    mode=MODES[(PAIRS.index(pair)+phase)%3]
    file=f"next/shrink_{pair}_{mode}"
    torch.use_deterministic_algorithms(True)
    t=Online(rank,"original","packed")
    questions=dict(gsm=t.data,math=IntegerQuestions(t.data.tokenizer))
    width=max(q.max_prompt for q in questions.values())
    t.sampler=FastSampler(t.student,16,width,engine="flash")
    t.max_len=t.sampler.max_len
    t.engine="flash"
    v=service.Service(t,profile=mode)
    rows=[]
    try:
        check_probe(v.info,mode)
        controls=gather_records(control(t,v))
        for j,k in enumerate(("full_a","cut132","cut192","full_b")):
            t.update("full" if k.startswith("full") else "l2",t.data.heldout[32*j:32*(j+1)],
                     36514+2*j,u=COINS[k],graph=v)
        gate.wait()
        adapters=inputs()
        for task in TASKS:
            t.data=questions[task]
            for seed in SEEDS[task][PAIRS.index(pair)::3]:
                t.reset(seed)
                load_lora(t.student,adapters[task][str(seed)])
                for j in range(4):
                    rows.append(case(t,v,task,seed,j,mode,gate))
                if rank==1:
                    print(phase,pair,mode,task,seed,len(rows),flush=True)
        gate.wait()
    except BaseException:
        import traceback
        print(pair,mode,traceback.format_exc(),flush=True)
        v.close(False)
        raise
    v.close()
    assert len(rows)==32
    if rank==1:
        runtime.save(file+".json",rows)
        runtime.save(file+"_environment.json",dict(**runtime.manifest(),control=controls,
                   phase=phase,pair=pair,mode=mode,spec=runtime.digest(runtime.ROOT/SPEC)))
    barrier()


def worker(idx,urls,phase,gate,devices):
    group,rank=divmod(idx,2)
    pair=PAIRS[group]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==",".join(pair)
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    assert torch.cuda.device_count()==2 and str(torch.cuda.get_device_properties(rank).uuid)==devices[pair][rank]
    if torch.cuda.mem_get_info()[0]<70*2**30:
        raise RuntimeError(f"GPU {pair[rank]} is occupied")
    dist.init_process_group("nccl",init_method=urls[group],rank=rank,world_size=2,
                            timeout=timedelta(minutes=10),device_id=torch.device("cuda",rank))
    try:
        measure(pair,phase,rank,gate)
    finally:
        dist.destroy_process_group()


def launch(phase):
    assert 0<=phase<3 and spec()==read(SPEC)
    if runtime.bytes_used()>6_500_000_000:
        raise RuntimeError("Check remaining on-disk allowance before new engine startup")
    assert (ROOT/"host_load_summary.json").is_file()
    refs=[runtime.ROOT/f"stable-{uuid.uuid4().hex}" for _ in PAIRS]
    gate=mp.get_context("spawn").Barrier(6,timeout=600.)
    try:
        mp.spawn(start,args=("shrink",[p.as_uri() for p in refs],gate,gpu_pairs.mapping(),phase),
                 nprocs=6,join=True)
    finally:
        for p in refs:
            p.unlink(missing_ok=True)
