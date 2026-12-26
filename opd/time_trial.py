"""Independent equal-time runs, deliberately separate from the 100-update panel."""
import random

import torch

from . import runtime
from .analysis import read
from .distributed import barrier
from .long_run import save_lora,checksum_state
from .online import Online
from .online_run import draw_id
from .quality import validation

SEEDS=(401,433,463,503,523)
METHODS=("full","exact_160","fixed_160","selfnorm_160","iid_128","power",
         "transport","matched","adaptive")
SUPPLEMENT=("adam_160","cone_160")
SECONDS=150.
WARMUP=10


def tag_for(method,seed):
    return f"budget-{method}-{seed}"


def protocol():
    return dict(seeds=SEEDS,methods=METHODS,seconds=SECONDS,warmup=WARMUP,
                engine="fast",packing="packed",batch=32,limit=256,
                stop="last_completed_update_within_target",
                metrics=["fresh KL","fixed KL","tail KL","gold answer NLL","test accuracy"],
                timing="sum of max two-rank step wall times, including the first ten full updates",
                note="A discarded lookahead step establishes that the next update exceeds the budget.")


def _arm(t,seed,arm,bank,order,prefix="budget-",seconds=SECONDS):
    tag=f"{prefix}{arm}-{seed}"
    file=f"next/train/{tag}.json"
    if (runtime.ROOT/file).exists():
        r=read(file)
        if r["complete"]:
            assert r["seed"]==seed and r["method"]==arm and r["budget"]==seconds
            assert r["engine"]==t.engine and r["packing"]==t.packing
            assert runtime.digest(runtime.ROOT/r["adapter"]["path"])==r["adapter"]["sha256"]
            return
    t.reset(seed)
    history=dict(seed=seed,method=arm,engine=t.engine,packing=t.packing,steps=0,
                 deterministic=torch.are_deterministic_algorithms_enabled(),
                 budget=seconds,warmup=WARMUP,evals=[],updates=[],complete=False)
    lag=None
    elapsed=0.
    for j in range(len(order)//32):
        name="full" if j<WARMUP else arm
        # Save only the small LoRA parameters near the final boundary. All
        # optimizer state is discarded after this model's evaluation.
        cached=([p.detach().clone() for p in t.params] if seconds-elapsed<10. else None)
        rec,_=t.update(name,order[32*j:32*j+32],draw_id(seed,j),lag)
        if j<WARMUP:
            rec["state_sha256"]=checksum_state(t)
        if elapsed+rec["seconds"]>seconds:
            if cached is None:
                raise RuntimeError("Atypical step took more than ten seconds, please inspect")
            with torch.no_grad():
                for p,x in zip(t.params,cached):
                    p.copy_(x)
            history["lookahead"]=rec
            break
        elapsed+=rec["seconds"]
        history["updates"].append(rec)
        history["steps"]=j+1
        lag=rec["estimate"]
        if t.rank==1 and (j+1)%25==0:
            print(tag,j+1,round(elapsed,2),"s",flush=True)
            runtime.save(file,history)
    else:
        raise RuntimeError("Ran out of prompts before the budget")
    t.check_replica()
    data=validation(t,seed,bank)
    data.update(step=history["steps"],train_seconds=elapsed)
    history["evals"].append(data)
    if t.rank==1:
        history["adapter"]=save_lora(t,tag)
        history["complete"]=True
        runtime.save(file,history)
        print(tag,history["steps"],round(elapsed,2),round(data["kl"],5),
              round(data["fixed_kl"],5),round(data["tail_kl"],5),flush=True)
    barrier()


def run(rank,seeds):
    torch.use_deterministic_algorithms(True)
    t=Online(rank,"fast","packed")
    for j,name in enumerate(("full","exact_160","iid_128","transport","adaptive")):
        start=(j%4)*32
        t.update(name,t.data.heldout[start:start+32],13522+2*j,4400)
    for seed in seeds:
        t.reset(seed)
        bank=[]
        initial=validation(t,seed,bank,make_bank=True)
        if rank==1:
            runtime.save(f"next/budget-initial-{seed}.json",initial)
        order=t.data.order(seed,32*320)
        arms=list(METHODS)
        random.Random(20261224+seed).shuffle(arms)
        # Preserve the original nine-arm order exactly. The two extra arms
        # address the separate one-step AdamW controls.
        arms.extend(SUPPLEMENT[::(1 if seeds.index(seed)%2==0 else -1)])
        for arm in arms:
            _arm(t,seed,arm,bank,order)
    if rank==1:
        runtime.save("next/budget_environment.json",runtime.manifest())
