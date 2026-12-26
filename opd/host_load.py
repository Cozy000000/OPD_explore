"""Cross the physical GPU pair with whether the other two pairs are active.

A six-party CPU barrier outside the timed work orders phases. Each NCCL
communicator still contains exactly two ranks, with its own rendezvous.
"""
from datetime import timedelta
import os
from statistics import mean
import time
import uuid

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from . import runtime,gpu_pairs
from .analysis import read,effect,interval
from .distributed import barrier,gather_records
from .direct_trial import TASKS,digest,filename
from .online import Online
from .online_run import draw_id
from .math_run import trainer
from .ordered_decode import a800_decoder
from .online_stats import exact_draws,serialize_records
import numpy as np

ROOT=runtime.ROOT/"next"
PROTO="next/host_load_protocol.json"
PAIRS=("01","23","45")
ARMS=("flash","ordered")
STEPS=6
MODES=("single","joint")


def protocol():
    return dict(mapping=gpu_pairs.mapping(),steps=STEPS,seeds={k:list(v) for k,v in TASKS.items()},
        selected="Added after user authorized six GPUs. Designed before direct confirmation. Same first six states in each of the direct seeds.",
        group="One two-rank process group per physical pair. One resident teacher-student training replica and two sampler graphs on each GPU.",
        single="The three pairs take turns, other processes wait. Loaded weights stay resident. Pair order rotates across states.",
        joint="All three two-GPU training jobs execute the same arm and batch after a six-party barrier outside timing.",
        balance="Order of phases, within-phase arm order, and first isolated pair counterbalanced over step and seed ordinal",
        scope="Timing diagnostic only. Repeated inputs and seeds are not new independent trials or an estimate of six-way training speed.",
        metric="Each phase: observed tokens per wall second; descriptive paired whole-seed interval for joint minus single gain.",
        checks="Exact full rollout and optimizer agreement across load modes required per pair. Compare each recorded trajectory against direct study.",
        overlap="Conservative intersection lower bound from monotonic per-call external brackets spanning the slower timed rank.",
        primary=runtime.digest(ROOT/"direct_protocol.json"))


def schedule(j,i):
    offset=(i+2*j)%3
    ids=list(range(3))
    single=ids[offset:]+ids[:offset]
    if j%2:
        single=single[::-1]
    phases=[[h] for h in single]
    if (j+i)%2==0:
        phases.append(ids)
    else:
        phases.insert(0,ids)
    flip=int(i in (2,3))+int(j in (2,3))
    # Each seed has three starts per arm, and each step is balanced over the six seeds.
    arms=ARMS if (i+j+flip)%2==0 else ARMS[::-1]
    return [(phase,list(arms if len(phase)==1 else arms[::-1])) for phase in phases]


def identity(x):
    return tuple(x[k] for k in ("tokens","ids","state","kl","positions","ending"))


def perform(rank,pair_index,task,gate):
    pair=PAIRS[pair_index]
    torch.use_deterministic_algorithms(True)
    t=trainer(rank) if task=="math" else Online(rank,"flash","packed")
    new=a800_decoder(t)
    def update(k,ids,rng):
        return t.update("full",ids,rng,graph=t.sampler if k=="flash" else new)
    for i,k in enumerate(ARMS):
        update(k,t.data.heldout[32*i:32*(i+1)],49500+2*i)
    barrier()
    gate.wait()
    records=[]
    for j,s in enumerate(TASKS[task]):
        t.reset(s)
        prompts=t.data.order(s,32*STEPS)
        for i in range(STEPS):
            ids=prompts[i*32:(i+1)*32]
            draw=draw_id(s,i)
            before=t.snapshot()
            rec=dict(seed=s,step=i,draw=draw)
            for active,arms in schedule(j,i):
                mode="joint" if len(active)>1 else "single"
                for k in arms:
                    if pair_index in active:
                        t.restore(before)
                        barrier()
                    gate.wait()
                    if pair_index in active:
                        start=time.monotonic_ns()
                        row,packet=update(k,ids,draw)
                        end=time.monotonic_ns()
                        z=digest(t,row)
                        ranges=gather_records([start,end])
                        z["bracket_ns"]=[min(r[0] for r in ranges),max(r[1] for r in ranges)]
                        assert (z["bracket_ns"][1]-z["bracket_ns"][0])*1.e-9>=z["seconds"]-1.e-5
                        rec.setdefault(mode,{})[k]=z
                        if mode=="single" and k=="flash":
                            after=t.snapshot()
                    gate.wait()
            t.restore(after)
            t.verify_update(before)
            records.append(rec)
            rec["equal"]=all(identity(rec[a][b])==identity(rec["single"]["flash"]) for a in MODES for b in ARMS)
            if not rec["equal"]:
                if rank==1:
                    runtime.save(f"next/host_{task}_{pair}_failure.json",records)
                raise ValueError(f"Exact update mismatch on pair {pair} at {task} {s}/{i}")
        if rank==1:
            print("host",task,pair,s,len(records),flush=True)
    gate.wait()
    if rank==1:
        runtime.save(f"next/host_{task}_{pair}.json",records)
        runtime.save(f"next/host_{task}_{pair}_environment.json",dict(**runtime.manifest(),spec=protocol()))
    barrier()


def worker(idx,urls,task,gate,devices):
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
                            timeout=timedelta(minutes=5),device_id=torch.device("cuda",rank))
    try:
        perform(rank,group,task,gate)
    finally:
        dist.destroy_process_group()


def launch(task):
    runtime.check_space()
    assert task in TASKS and read(PROTO)==protocol()
    assert (ROOT/"direct_summary.json").is_file()
    assert (ROOT/"deployment_summary.json").is_file() and (ROOT/"longmath_summary.json").is_file()
    refs=[runtime.ROOT/f"host-store-{uuid.uuid4().hex}" for _ in PAIRS]
    gate=mp.get_context("spawn").Barrier(6,timeout=240.)
    try:
        from .six_worker import start
        mp.spawn(start,args=("host",[p.as_uri() for p in refs],gate,gpu_pairs.mapping(),task),nprocs=6,join=True)
    finally:
        for p in refs:
            p.unlink(missing_ok=True)


def overlap(items):
    # If the timed rank ran for d inside [s,e], it necessarily covers [e-d,s+d].
    left=max(x["bracket_ns"][1]-x["seconds"]*1.e9 for x in items)
    right=min(x["bracket_ns"][0]+x["seconds"]*1.e9 for x in items)
    return max(0.,right-left)/(min(x["seconds"] for x in items)*1.e9)


def group(task):
    raw={p:read(f"next/host_{task}_{p}.json") for p in PAIRS}
    draws=exact_draws(6)
    states=[(s,j) for s in TASKS[task] for j in range(STEPS)]
    refs=[row for s in TASKS[task] for row in read(filename(task,s))["rows"][:STEPS]]
    results={}
    for pair,rows in raw.items():
        assert read(f"next/host_{task}_{pair}_environment.json")["spec"]==protocol()
        assert [(r["seed"],r["step"]) for r in rows]==states
        assert all(r["equal"] and all(identity(r[a][b])==identity(r["single"]["flash"])
                                       for a in MODES for b in ARMS) for r in rows)
        n=sum(identity(x["flash"])==identity(y["single"]["flash"]) for x,y in zip(refs,rows))
        def totals(mode,k):
            return np.array([[r[mode][k]["tokens"],r[mode][k]["seconds"]] for r in rows]).reshape(6,STEPS,2).sum(1)
        def gain(mode):
            (n,t),(m,u)=[totals(mode,k)[draws].sum(1).T for k in ARMS]
            return 100.*(m*t/(u*n)-1)
        rates={m:effect(totals(m,"flash"),totals(m,"ordered"),draws) for m in MODES}
        rates["difference"]=rates["joint"]["gain_pct"]-rates["single"]["gain_pct"]
        rates["ci95"]=interval(gain("joint")-gain("single"))
        rates["same_as_direct"]=n
        rates["baseline_change"]=100.*(rates["joint"]["base_tps"]/rates["single"]["base_tps"]-1.)
        results[pair]=rates
    frac=[]
    for j in range(len(states)):
        for k in ARMS:
            frac.append(overlap([raw[p][j]["joint"][k] for p in PAIRS]))
        records=[raw[p][j]["single"][k]["bracket_ns"] for p in PAIRS for k in ARMS]
        windows=sorted(records)
        assert all(a[1]<=b[0] for a,b in zip(windows,windows[1:]))
    assert 0.<min(frac)<=max(frac)<1.0001
    return serialize_records(dict(pairs=results,overlap_min=min(frac),overlap_mean=mean(frac),
                  states=len(states),joint_groups=len(frac),updates=len(states)*12))


def summary():
    return {k:group(k) for k in TASKS}


def snapshot():
    if not (ROOT/"host_load_summary.json").is_file():
        return {}
    x=read("next/host_load_summary.json")
    assert summary()==x
    return x


def section(x,table,ci):
    if not x:
        return []
    data=[]
    for k,v in x.items():
        for p,g in v["pairs"].items():
            data.append(["GSM8K" if k=="gsm" else "MATH 整数",p[0]+"、"+p[1],
                f"{g['single']['gain_pct']:+.2f}",f"{g['joint']['gain_pct']:+.2f}",
                f"{g['difference']:+.2f}",ci(g["ci95"]),f"{g['baseline_change']:+.2f}",
                f"{g['same_as_direct']}/36"])
    desc="、".join(f"{100*v['overlap_min']:.1f}%" for v in x.values())
    return ["## 三组双卡同时工作对测量的影响",
        "在所有训练和主测速完成后，复用完整解码器直接复验中每条轨迹前六个起点。各物理设备组分别在其他两组等待或三组同时更新时，运行原版和最终版。每种模式下两种方法轮换次序。三个双卡通信组互不重叠，未工作时仍保留模型和图。同步屏障位于计时之外。",
        table(["任务","卡号","单组增幅 %","并发增幅 %","差额 pp","95% pp","原版吞吐变化 %","复现主轨迹"],data),
        f"在每个起点检查四次完整更新的 token、KL、梯度、参数和 AdamW 状态。并发减单组增幅以百分点计，区间按六个配对种子枚举重采样。原版吞吐变化衡量同一原版受并发影响的幅度。各任务的并发三组公共计时重叠占最短一组用时的保守下界最小值依表序为 {desc}。单组计时区间两两不交叠。",
        "该实验刻意让并行组使用相同输入，应视为主机负载敏感性检查。864 次更新复用了主试验的输入，不能视为新的独立训练。见[设计](host_load_protocol.json)和[汇总](host_load_summary.json)。"]
