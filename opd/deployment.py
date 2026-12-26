"""Equal-time, unshortened training. Each independent arm gets fresh worker processes."""
import gc
from pathlib import Path
import random
import time

import torch
from . import runtime
from .analysis import read
from .distributed import barrier, gather_records
from .fast_decode import FastSampler
from .long_run import save_lora, checksum_state
from .math_run import IntegerQuestions
from .online import Online, prompt_hash
from .online_run import draw_id
from .ordered_decode import a800_recipe, a800_decoder
from .quality import validation

ROOT=runtime.ROOT/"next"
PREFIX=dict(gsm="deploygsm-",math="math-deploy-")
BUDGET=300.
ARMS=("flash","ordered")
SEEDS=dict(gsm=(5701,5711,5723,5741,5749,5779,5783,5791,5801,5807,5813,5821),
           math=(5903,5923,5927,5939,5953,5981,5987,6007,6011,6029,6037,6043))
PROTO="next/deployment_protocol.json"


def tag(task,arm,seed):
    return f"{PREFIX[task]}{arm}-{seed}"


def schedule(task):
    # Random order of the seeds, exactly six AB and six BA. Each pair is contiguous.
    rng=random.Random(f"A800-solo-v1-{task}")
    seeds=list(SEEDS[task])
    rng.shuffle(seeds)
    return [(s,k) for j,s in enumerate(seeds) for k in (ARMS if j%2==0 else ARMS[::-1])]


def protocol():
    base,options=a800_recipe()
    return dict(seeds={k:list(v) for k,v in SEEDS.items()},methods=list(ARMS),
        order={k:[list(x) for x in schedule(k)] for k in SEEDS},seconds=BUDGET,
        timing="Last complete update at or before 300 seconds, discard and record first overrun",
        history="After 48-state and compact-pair screening. New seeds on previously studied tasks.",
        unit="12 paired independent restarts per task. Full generation until EOS or step 256. Batch 16 x 2.",
        isolated="One pair of fresh worker processes per arm per seed. One active FlashAttention decoder.",
        exclude="Model setup, graph capture, three warmups, validation, telemetry, hashes, checkpoints and lookahead",
        clock="Sum of max rank update wall times, covering rollout through AdamW. Report total loop including checks too.",
        equality="All common step packet, KL, LoRA gradient, LoRA weight, AdamW counter and moment digests must match.",
        speed="Observed tokens per training second. Report differences in full steps and tokens, peak allocated PyTorch MiB and common-prefix timing",
        threshold="Separate 5% gate on point and lower 95% limit. 20000 paired seed resamples.",
        primary="Fixed validation reverse KL at the last completed update. Two-sided paired sign tests, excluding ties, Holm across tasks and a 20-test sensitivity.",
        secondary="Fresh reverse KL, tail KL, gold NLL, GSM8K accuracy at 256 and 512, MATH integer accuracy at 512. Descriptive 10000 paired seed and item resamples.",
        reuse="Same validation and evaluation items as previous trials. No claim of independent problems or generalization.",
        limits="One machine. No adaptive stopping on quality. Keep all seed pairs and record equality failures.",
        config=base,kernels=options,
        parents={k:runtime.digest(ROOT/(k+".json")) for k in
                     ("direct_protocol","order_selected","order_timing","math_protocol")})


def file(task,arm,seed):
    return f"next/train/{tag(task,arm,seed)}.json"


def done(task,arm,seed):
    p=file(task,arm,seed)
    if not (runtime.ROOT/p).exists():
        return False
    r=read(p)
    if not r.get("complete"):
        return False
    validate(r,task,arm,seed)
    return True


def validate(r,task,arm,seed):
    assert r["complete"] and r["method"]==arm and r["seed"]==seed and r["task"]==task
    assert r["spec"]==protocol() and r["budget"]==BUDGET
    assert r["index"]==schedule(task).index((seed,arm))
    assert r["deterministic"] and r["packing"]=="packed" and r["engine"]=="flash"
    assert r["steps"]==len(r["updates"])>0
    for i,x in enumerate([*r["updates"],r["lookahead"]]):
        assert x["seed"]==draw_id(seed,i) and x["variant"]=="full" and x["limit"]==256
        assert not x["fixed"] and not x["oracle"] and x["scheduled_cut"] is None
        assert len(x["state_sha256"])==64 and len(x["gpus"])==2
        assert x["seconds"]==max(y["wall"] for y in x["gpus"])/1000.>0.
        assert x["tokens"]==sum(sum(y["sequence_lengths"]) for y in x["gpus"])
        assert all(y["peak_mib"]>0. and len(y["ids_sha256"])==64 for y in x["gpus"])
    dt=sum(x["seconds"] for x in r["updates"])
    assert dt<=BUDGET<dt+r["lookahead"]["seconds"]
    final=r["evals"][-1]
    assert final["step"]==r["steps"] and final["train_seconds"]==dt
    assert final["prompts"]==128 and final["fixed_tokens"]==r["initial"]["fixed_tokens"]
    assert final["tail_tokens"]==r["initial"]["tail_tokens"]
    path=runtime.ROOT/r["adapter"]["path"]
    assert runtime.digest(path)==r["adapter"]["sha256"] and path.stat().st_size==r["adapter"]["bytes"]
    return r


def compare(left,right):
    assert left["initial"]==right["initial"] and left["bank"]==right["bank"]
    assert left["seed"]==right["seed"] and left["task"]==right["task"]
    def key(x):
        return (x["seed"],x["tokens"],x["kl"],x["state_sha256"],[g["ids_sha256"] for g in x["gpus"]])
    checks=[key(a)==key(b) for a,b in zip(left["updates"],right["updates"])]
    if not all(checks):
        raise ValueError(f"Mismatch at {left['task']} {left['seed']} update {checks.index(False)+1}")
    return len(checks)


def prepare(rank,task,arm):
    torch.use_deterministic_algorithms(True)
    t=Online(rank,"original","packed")
    if task=="math":
        t.data=IntegerQuestions(t.data.tokenizer)
    del t.sampler
    gc.collect()
    torch.cuda.empty_cache()
    t.engine="flash"
    barrier()
    base=torch.cuda.memory_allocated()
    start=time.perf_counter()
    if arm=="flash":
        t.sampler=FastSampler(t.student,t.local_batch,t.data.max_prompt,engine="flash")
        t.sampler.capture()
    else:
        assert arm=="ordered"
        t.sampler=a800_decoder(t)
    t.max_len=t.sampler.max_len
    torch.cuda.synchronize()
    capture=gather_records(dict(seconds=time.perf_counter()-start,
                      added_mib=(torch.cuda.memory_allocated()-base)/2**20))
    for j in range(3):
        t.update("full",t.data.heldout[j*32:(j+1)*32],49010+2*j)
    return t,capture


def run(rank,task,arm,seed):
    assert read(PROTO)==protocol()
    name=tag(task,arm,seed)
    t,capture=prepare(rank,task,arm)
    t.reset(seed)
    bank=[]
    initial=validation(t,seed,bank,make_bank=True)
    bank_id=gather_records([prompt_hash(x) for x,_ in bank])
    # Keep teacher validation activations on the host outside of timed training.
    bank=[(x.cpu(),y.cpu()) for x,y in bank]
    gc.collect()
    torch.cuda.empty_cache()
    history=dict(seed=seed,task=task,method=arm,engine=t.engine,packing=t.packing,
                 index=schedule(task).index((seed,arm)),spec=protocol(),capture=capture,
                 deterministic=torch.are_deterministic_algorithms_enabled(),budget=BUDGET,
                 initial=initial,bank=bank_id,evals=[],updates=[],complete=False)
    prompts=t.data.order(seed,32*1024)
    elapsed=0.
    barrier()
    start=time.perf_counter()
    for i in range(len(prompts)//32):
        backup=[p.detach().clone() for p in t.params] if BUDGET-elapsed<12 else None
        x,_=t.update("full",prompts[32*i:32*(i+1)],draw_id(seed,i))
        states=gather_records(checksum_state(t))
        assert states[0]==states[1]
        x["state_sha256"]=states[0]
        if elapsed+x["seconds"]>BUDGET:
            assert backup is not None
            with torch.no_grad():
                for p,q in zip(t.params,backup):
                    p.copy_(q)
            history["lookahead"]=x
            break
        elapsed+=x["seconds"]
        history["updates"].append(x)
        history["steps"]=i+1
        if (i+1)%50==0 and rank==1:
            print(name,i+1,round(elapsed,3),"seconds",flush=True)
    else:
        raise RuntimeError("Insufficient prompt stream")
    barrier()
    history["loop_seconds"]=max(gather_records(time.perf_counter()-start))
    t.check_replica()
    bank=[(x.cuda(),y.cuda()) for x,y in bank]
    final=validation(t,seed,bank)
    final.update(step=history["steps"],train_seconds=elapsed)
    history["evals"].append(final)
    if rank==1:
        history["adapter"]=save_lora(t,name)
        history["complete"]=True
        validate(history,task,arm,seed)
        runtime.save("next/"+name+"-environment.json",dict(**runtime.manifest(),case=name))
        runtime.save(file(task,arm,seed),history)
        print(name,history["steps"],round(elapsed,3),final["fixed_kl"],flush=True)
    barrier()
