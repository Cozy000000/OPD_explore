"""Fresh matched seeds with fixed update counts and a specified family of four sign tests."""
import torch

from . import runtime
from .analysis import read
from .models import Trajectory
from .quality import validation
from .long_run import _run_arm,verify_warmup
from .unit_trial import dataset
from .distributed import gather_records
from .coverage_reference import LAW

METHODS=("full","unitmean","unit","l2")
SCHEDULED=METHODS[1:]
SEEDS=dict(gsm=(3001,3011,3023,3037,3041,3061,3079,3089,3109,3119,3137,3163),
           math=(3203,3217,3229,3251,3271,3299,3307,3323,3347,3361,3389,3407))
PREFIX=dict(gsm="confirmgsm-",math="confirmmath-")
STEPS=100
WARMUP=10
PRIMARY=("unit","l2")


def order(i):
    return [METHODS[(i+j)%4] for j in (0,1,-1,2)]


def tags(task):
    return [f"{PREFIX[task]}{k}-{s}" for s in SEEDS[task] for k in METHODS]


def protocol():
    return dict(methods=list(METHODS),seeds={k:list(v) for k,v in SEEDS.items()},
        orders=[order(i) for i in range(12)],steps=STEPS,warmup=WARMUP,interval=25,batch=32,limit=256,
        task="GSM8K and the existing MATH integer split, reused questions with independent new training seeds",
        when="after original GSM8K 300s and before the repeat, previous comparisons are exploratory",
        arms="full or three distinct weighting rules with identical scheduled cuts and common student draws",
        primary=dict(candidates=list(PRIMARY),control="unitmean",
           target="fixed validation token mean reverse KL at positions 161 through 256 at update 100",
           unit="paired training seeds, no repeated token observations as independent replicates",
           family="2 candidates x 2 tasks, two-sided exact sign test dropping ties, Holm across four p-values",
           alpha=.05,hypothesis="correction may lower the tail KL at the expense of early KL"),
        secondary=["fixed positions 1..160","fixed full KL","fresh reverse KL","raw reference NLL",
          "l2 vs unit","all comparisons against full","time and actual throughput",
          "greedy accuracy at 256 and 512 on GSM8K and boxed integer accuracy at 512 on MATH"],
        uncertainty="descriptive paired 20000 seed draws, 10000 paired seed and problem draws for accuracy",
        no_selection="All seeds, all methods and the final checkpoint. Reuse only completed arms.",
        budget="fixed updates, not equal duration; elapsed times exclude evaluations and persistence",
        engine=read("next/challenge_selection.json"),law=[list(x) for x in LAW],
        settings={k:runtime.digest(runtime.ROOT/f"next/{k}.json") for k in
                   ("balance_protocol","unit_protocol","math_protocol","tail_protocol")})


def exposure(bank):
    """Record lengths of the same initial prefixes used for validation.

    A shared random endpoint applies to a global batch of 32 responses.
    The change in the expected mass assigned to late positions is measured
    before training and independent of teacher/student gradient values.
    """
    local=[Trajectory.unpack(buf).response.tolist() for buf,_ in bank]
    a,b=gather_records(local)
    assert len(a)==len(b)==4
    return [x+y for x,y in zip(a,b)]


def run(rank,task):
    torch.use_deterministic_algorithms(True)
    t=dataset(rank,task=="math")
    prefix=PREFIX[task]
    for j,k in enumerate(METHODS):
        t.update(k,t.data.heldout[32*j:32*(j+1)],919710+2*j)
    for i,seed in enumerate(SEEDS[task]):
        t.reset(seed)
        bank=[]
        initial=validation(t,seed,bank,make_bank=True)
        lengths=exposure(bank)
        initial["lengths"]=lengths
        assert sum(map(sum,lengths))==initial["fixed_tokens"]
        assert sum(max(0,u-160) for v in lengths for u in v)==initial["tail_tokens"]
        name=f"next/{prefix}initial-{seed}.json"
        if (runtime.ROOT/name).exists():
            old=read(name)
            assert old["lengths"]==lengths
        if rank==1:
            runtime.save(name,initial)
        ids=t.data.order(seed,STEPS*32)
        for arm in order(i):
            _run_arm(t,seed,arm,bank,ids,STEPS,WARMUP,f"{prefix}{arm}-{seed}")
    if rank==1:
        runtime.save(f"next/{prefix}environment.json",dict(**runtime.manifest(),task=task,spec=protocol()))


def verify(task,seed):
    prefix=PREFIX[task]
    verify_warmup(METHODS,seed,prefix)
    runs=[read(f"next/train/{prefix}{k}-{seed}.json") for k in METHODS]
    for k,r in zip(METHODS,runs):
        assert r["engine"]=="flash" and r["packing"]=="packed"
        assert r["complete"] and r["steps"]==len(r["updates"])==STEPS
        assert r["warmup"]==WARMUP and r["seed"]==seed and r["method"]==k
        assert [x["step"] for x in r["evals"]]==[25,50,75,100]
        assert sum(q["seconds"] for q in r["updates"])==r["evals"][-1]["train_seconds"]
        assert runtime.digest(runtime.ROOT/r["adapter"]["path"])==r["adapter"]["sha256"]
        for j,x in enumerate(r["updates"]):
            assert x["seed"]==seed*100000+2*j
            assert x["variant"]==("full" if j<WARMUP else k)
            assert not x["fixed"] and not x["oracle"]
            assert abs(x["mass"]-1.)<=1.e-5
    for updates in zip(*(r["updates"][WARMUP:] for r in runs[1:])):
        assert len({(x["scheduled_cut"],x["u"]) for x in updates})==1
    assert len({tuple(g["ids_sha256"] for g in r["updates"][WARMUP]["gpus"]) for r in runs[1:]})==1
    return runs
