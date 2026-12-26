"""Predeclared independent equal-time study for the constrained-risk frontier."""
import torch

from . import runtime
from .online import Online
from .quality import validation
from .time_trial import SECONDS,WARMUP,_arm

SEEDS=(1103,1123,1151,1171,1193,1213)
METHODS=("full","robust","power","spectral","transport","minimax")
PREFIX="guard-"


def order(s):
    # A balanced Latin square. Each ordered pair of distinct arms occurs once.
    n=len(METHODS)
    return [METHODS[(s+i)%n] for i in (0,1,-1,2,-2,3)]


def protocol():
    return dict(seeds=SEEDS,methods=METHODS,seconds=SECONDS,warmup=WARMUP,
         orders=[order(i) for i in range(len(SEEDS))],engine="flash",packing="packed",
         batch=32,limit=256,eval_engine="fast",eval_limits=[256,512],
         secondary=True,stage="Independent training controls, same task and test items",
         comparisons=["robust vs spectral","robust vs transport","robust vs minimax",
                      "robust vs power","robust vs full"],
         criterion="fixed-prefix KL, held-out numeric accuracy at 256; 512 is a sensitivity check",
         gate="paired supervised tokens per second gain and lower 95 percent bound >= 5 percent",
         timing="sum of max two-rank wall clock through last fitting complete update",
         policies={key:runtime.digest(runtime.ROOT/("next/"+key+".json"))
                   for key in ("minimax","spectral","transport")})


def run(rank):
    torch.use_deterministic_algorithms(True)
    t=Online(rank,"flash","packed")
    for j,arm in enumerate(METHODS):
        i=(j%4)*32
        t.update(arm,t.data.heldout[i:i+32],69700+2*j)
    for i,seed in enumerate(SEEDS):
        t.reset(seed)
        bank=[]
        initial=validation(t,seed,bank,make_bank=True)
        if rank==1:
            runtime.save(f"next/{PREFIX}initial-{seed}.json",initial)
        inputs=t.data.order(seed,32*320)
        for m in order(i):
            _arm(t,seed,m,bank,inputs,PREFIX)
    if rank==1:
        runtime.save("next/guard_environment.json",runtime.manifest())
