"""Matched depth study, independent of prior training runs.

The horizon policy itself needs only the chosen reference budget and W=4.
All post-selection arms, including the full control, share the selected decoder.
"""
import torch

from . import runtime
from .analysis import read
from .engine_study import Joined
from .math_run import trainer as math_trainer
from .quality import validation
from .time_trial import _arm
from .online import COVER

SEEDS=(1993,2011,2029,2053,2081,2099)
MATH_SEEDS=(2129,2141,2161,2179,2203,2221)
BRANCH=(1801,1811,1823,1831,1847,1861)
SPEED=(1873,1879,1889,1901,1913,1933,1949,1973)
METHODS=("full","unit","unitmean","adjacent","power","robust")
ARMS=METHODS+("cover32","transport")
PREFIX="unit-"
MATH_PREFIX="unitmath-"
BUDGET=300.
MATH_BUDGET=150.
PAIRS=[("unit",b) for b in METHODS if b!="unit"]


def order(i):
    return [METHODS[(j+i)%6] for j in (0,1,-1,2,-2,3)]


def protocol():
    return dict(methods=METHODS,seeds=SEEDS,math_seeds=MATH_SEEDS,
        orders=[order(i) for i in range(6)],warmup=10,seconds=BUDGET,math_seconds=MATH_BUDGET,
        branch=dict(seeds=BRANCH,steps=[0,1,4],tasks=["gsm","math"],arms=ARMS[1:]),
        speed=dict(seeds=SPEED,steps=8,methods=ARMS,baseline="full",
          rule="paired speed gain and lower 95 percent endpoint both at least 5 percent"),
        engine="flash with same held-out selection rule as challenge_protocol.json",packing="packed",
        batch=32,limit=256,comparisons=PAIRS,thresholds=dict(kl_abs=1.e-4,lora_and_hidden_rel=.01,
          lora_and_hidden_cosine=.9999,weight_cap=4.),scheduling="individual fresh students, balanced order",
        coverage="expected observed token count on every vector of potential lengths at the specified mean",
        quality="fixed-prefix KL and greedy accuracy; intervals do not prove equivalence",
        tasks=dict(gsm="same local GSM8K, primary 256, sensitivity 512",
                   math="same local integer subset as math_protocol.json, primary boxed 512"),
        policies={k:runtime.digest(runtime.ROOT/f"next/{k}.json") for k in
                   ("minimax","token_plans","transport","math_protocol","challenge_protocol")})


def dataset(rank,math):
    cfg=read("next/challenge_selection.json")["options"]
    return math_trainer(rank,cfg) if math else Joined(rank,"flash","packed",4096,cfg)


def run(rank,math):
    torch.use_deterministic_algorithms(True)
    t=dataset(rank,math)
    seeds=MATH_SEEDS if math else SEEDS
    prefix=MATH_PREFIX if math else PREFIX
    seconds=MATH_BUDGET if math else BUDGET
    for j,arm in enumerate(METHODS):
        i=(j%4)*32
        t.update(arm,t.data.heldout[i:i+32],83710+2*j)
    for i,seed in enumerate(seeds):
        t.reset(seed)
        bank=[]
        init=validation(t,seed,bank,make_bank=True)
        if rank==1:
            runtime.save(f"next/{prefix}initial-{seed}.json",init)
        inputs=t.data.order(seed,32*512)
        for name in order(i):
            _arm(t,seed,name,bank,inputs,prefix,seconds)
    if rank==1:
        manifest=runtime.manifest()
        manifest.update(protocol=protocol(),task="math" if math else "gsm",
                        decoder=read("next/challenge_selection.json"))
        runtime.save(f"next/{prefix}environment.json",manifest)
