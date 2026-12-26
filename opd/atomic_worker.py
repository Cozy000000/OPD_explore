"""Separate processes for synthetic calibration and four prospective OPD modes."""
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch
import uuid

from . import runtime


def space():
    runtime.check_space()
    if runtime.bytes_used()>7_100_000_000:
        raise RuntimeError("Allow space for the six existing compiler caches to grow")


def calibrate(i):
    runtime.select_pair(runtime.PAIRS[i//2])
    from . import service,atomic_plan as p
    from .analysis import read
    env=service.environment(i%2,"shrink")
    assert env["CUDA_VISIBLE_DEVICES"]==str(i)
    env.pop("VLLM_TUNED_CONFIG_FOLDER")
    script=Path(__file__).with_name("atomic_micro.py")
    proc=subprocess.run([str(service.PY),"-B",str(script),str(runtime.ROOT/p.PLAN)],
        env=env,cwd=env["HOME"],stdin=subprocess.DEVNULL,text=True,stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,timeout=1200)
    raw=proc.stdout
    if proc.returncode or "OPD_RESULT=" not in raw:
        raise RuntimeError(f"GPU {i} failed with code {proc.returncode}\n{raw[-3000:]}")
    data=json.loads(raw.split("OPD_RESULT=")[-1].splitlines()[0])
    assert data["device"]==i and data["files"]==read("next/shrink_summary.json")["files"]
    runtime.save(f"{p.DIR}/gpu-{i}.json",data)


def tune():
    from torch import multiprocessing as mp
    from . import atomic_plan as p
    from .analysis import read
    assert p.protocol()==read(p.PLAN)
    space()
    mp.spawn(calibrate,nprocs=6,join=True)
    choice=p.choose([read(f"{p.DIR}/gpu-{i}.json") for i in range(6)])
    for name in p.MODES[1:]:
        runtime.save(p.path(name),p.config(name,choice))
    runtime.save(p.PICK,choice)
    p.locked()


def worker(idx,phase,urls,devices,gate):
    g,rank=divmod(idx,2)
    runtime.select_pair(runtime.PAIRS[g])
    import torch
    import torch.distributed as dist
    from . import atomic_plan as p,shrink_trial as s
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    pair=p.PAIRS[g]
    assert torch.cuda.device_count()==2 and str(torch.cuda.get_device_properties(rank).uuid)==devices[pair][rank]
    if torch.cuda.mem_get_info()[0]<70*2**30:
        raise RuntimeError(f"GPU {pair[rank]} occupied")
    dist.init_process_group("nccl",init_method=urls[g],rank=rank,world_size=2,
                            timeout=timedelta(minutes=15),device_id=torch.device("cuda",rank))
    try:
        measure(s,p,pair,phase,rank,gate)
    finally:
        dist.destroy_process_group()


def bridge(s,p,trainer,mode):
    # Keep the parent service code and previous experiment unchanged.
    env=s.service.environment(trainer.rank,"standard" if mode=="standard" else "shrink")
    folder=Path(env["HOME"])
    last=folder/"last.log"
    if last.is_file():
        old=folder/"before-atomic.log"
        if not old.is_file():
            last.rename(old)
    env["OPD_SHRINK_PROFILE"]=mode
    if mode!="standard":
        env["VLLM_TUNED_CONFIG_FOLDER"]=str((runtime.ROOT/p.path(mode)).parent)
    with patch.object(s.service,"environment",lambda rank,profile:env):
        return s.service.Service(trainer,profile=mode)


def measure(s,p,pair,phase,rank,gate):
    from .analysis import read
    index=p.PAIRS.index(pair)
    mode=p.phase_order(phase)[index]
    plan=read(p.PLAN)
    chosen=read(p.PICK)
    t=s.Online(rank,"original","packed")
    tasks=dict(gsm=t.data,math=s.IntegerQuestions(t.data.tokenizer))
    original={k:list(data.heldout[:128]) for k,data in tasks.items()}
    assert all(len(set(items))==128 for items in original.values())
    t.sampler=s.FastSampler(t.student,16,max(q.max_prompt for q in tasks.values()),engine="flash")
    t.max_len=t.sampler.max_len
    t.engine="flash"
    v=bridge(s,p,t,mode)
    rows=[]
    try:
        assert v.info["profile"]==mode and not v.info["probe"]["invariant"]
        for m,probe in v.info["probe"]["measurements"].items():
            wanted=chosen[p.group(m)]["config"] if mode=="selected" else p.default(m,mode)
            assert probe["config"]==wanted and probe["max_error"]<.005
        controls=s.gather_records(s.control(t,v))
        for j,label in enumerate(s.ARMS):
            t.update("full" if label.startswith("full") else "l2",t.data.heldout[j*32:(j+1)*32],
                      36514+2*j,u=s.COINS[label],graph=v)
        gate.wait()
        for task in s.TASKS:
            t.data=tasks[task]
            for seed in s.SEEDS[task][index::3]:
                t.reset(seed)
                s.load_lora(t.student,plan["students"][task][str(seed)])
                perm=plan["assignments"][task][str(seed)]
                t.data.heldout=[original[task][q] for q in perm]
                for j in range(4):
                    out=s.case(t,v,task,seed,j,mode,gate)
                    out["subset"]=perm[j*32:(j+1)*32]
                    rows.append(out)
                if rank==1:
                    print(phase,pair,mode,task,seed,len(rows),flush=True)
        gate.wait()
    except BaseException:
        v.close(False)
        raise
    v.close()
    if rank==1:
        assert len(rows)==32
        meta=dict(**runtime.manifest(),control=controls,phase=phase,pair=pair,mode=mode,
                  spec=runtime.digest(runtime.ROOT/p.PLAN),choice=runtime.digest(runtime.ROOT/p.PICK))
        runtime.save(f"{p.DIR}/{pair}-{mode}.json",dict(meta=meta,rows=rows))
    s.barrier()


def launch(j):
    from torch import multiprocessing as mp
    from . import atomic_plan as p
    from .analysis import read
    assert 0<=j<4
    p.locked()
    space()
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    refs=[runtime.ROOT/f"atomic-{uuid.uuid4().hex}" for _ in p.PAIRS]
    gate=mp.get_context("spawn").Barrier(6,timeout=900.)
    try:
        mp.spawn(worker,args=(j,[x.as_uri() for x in refs],read(p.PLAN)["mapping"],gate),nprocs=6,join=True)
    finally:
        for f in refs:
            f.unlink(missing_ok=True)
