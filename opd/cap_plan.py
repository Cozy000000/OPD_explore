"""Paired optimizer clocks from identical states under three four-draw laws."""
from functools import lru_cache
from itertools import permutations
import random
from . import runtime,accum_plan as a,moment_coupling as laws

PROTO="next/caps/protocol.json"
MATH="next/caps/certificates.json"
ROOT=runtime.ROOT/"next/caps"
SEEDS={task:[8501+40*k+2*i for i in range(12)] for k,task in enumerate(a.TASKS)}
STEPS=60
PAIRS=a.PAIRS
ARMS=("iid","cap836","cap900")
CUT={"iid":0,"cap836":836,"cap900":900}


def path(task,idx):
    return f"next/caps/run-{task}-{SEEDS[task][idx]}.json"


def routes(seed):
    rng=random.Random(f"caps-cross-{seed}")
    out=[]
    for j in range(STEPS//6):
        batch=list(permutations(ARMS))
        rng.shuffle(batch)
        out.extend(batch)
    return out


@lru_cache(None)
def protocol():
    sources=("moment_coupling","moment_design","cap_worker","cap_plan","cap_trial")
    return dict(seeds=SEEDS,steps=STEPS,arms=CUT,physical=a.protocol()["physical"],pairs=[PAIRS[i%3] for i in range(12)],
        archive=runtime.digest(runtime.ROOT/MATH),parent=runtime.digest(runtime.ROOT/a.PROTO),
        design="Additional exploratory timing experiment planned after conditional variance integrations and schedule design. No training-clock outcomes used in the finite law search.",
        aim="Test two pairwise-independent horizon laws against fully independent draws. Each has the same marginal and all the same two-dimensional distributions. This preserves the first two moments of a sum conditional on fixed individual branch functions, with no claim for nonlinear optimizer trajectories.",
        models="Inherit accumulation training setup, four 32-answer DP microbatches, each normalized separately. Current-student sampling to EOS or a shared stop. Frozen heads and trainable Q,V LoRA. FP32 gradient accumulation and one AdamW update.",
        order="For each six consecutive states shuffle all six permutations of iid, cap836 and cap900. Restore identical LoRA and optimizer states before each timed call. Only iid advances. Use the same prompt indices and rollout RNG per microbatch across arms. New seeds and the same two datasets.",
        clocks="Preselect all horizons before timing. Measure from four online rollouts through the single fused optimizer step, including teacher, loss, gradients and DP. Take the maximum synchronized two-rank wall time. Exclude copies of the starting state, draws of four cutoffs, logging, data preparation, zero_grad and verification. Use all 60 updates following warmup. Three concurrent pairs on one node.",
        checks="Audit exact starting states and identical results on recurring microbatch/stop combinations. Check branch-gradient accumulation against four independent DP reference steps before each run. Save all observed clocks on each rank and cut choices. Natural EOS can reduce observed lengths.",
        primary="Eight paired contrasts: the two finite designs minus iid, on each of the two tasks, maximum and nearest-rank 95th percentile (57th order statistic) of the 60 elapsed times in each seed. Exact two-sided paired sign tests with ties omitted, Holm within this family. The maximum is a finite sample statistic, not a hardware upper bound.",
        secondary="Descriptive means of times, planned rounds, no 256 assigned, effective lengths and token rates. Intervals use 20,000 paired resamples of the twelve seeds. No prediction of convergence, answers or performance on other hardware.",
        code=dict(a.protocol()["code"],**{k:runtime.digest(runtime.PROJECT/f"opd/{k}.py") for k in sources}))
