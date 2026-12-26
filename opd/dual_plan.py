"""Paired test of a distributed, position-partitioned full-output projection."""
from functools import lru_cache
from . import stream_plan as s,runtime
from .analysis import read


ROOT=runtime.ROOT/"next/dual"
PROTO="next/dual/protocol.json"
SUMMARY="next/dual/summary.json"
ARMS=("post_local","post_dual","stream_local","stream_remote","serial","dual")
DUAL=("post_dual","serial","dual")
CONTRASTS=(("stream_local","dual"),("serial","dual"),("post_local","post_dual"),
           ("post_local","dual"),("stream_remote","dual"))
TASKS=("gsm","math")
SEEDS={k:[8701+40*j+2*i for i in range(12)] for j,k in enumerate(TASKS)}
STEPS=24
BLOCK=1024


def split(n):
    """Nearest half rounded to whole prefix tiles, leaving at least one position."""
    if n<=0:
        raise ValueError(n)
    return BLOCK*min((n+BLOCK)//(2*BLOCK),(n-1)//BLOCK)


def fields(n,mode):
    if mode in DUAL:
        m=split(n)
        forward=2*m*s.D+4*m*s.R
        reply=2*(n-m)*s.T+4*(m*(s.D+s.R+1)+s.V*s.R*int(m>0))
        refresh=4*s.R*(s.V+s.D)
    elif mode=="stream_remote":
        forward=2*n*s.D
        reply=s.bytes_head(n,True)-forward
        refresh=0
    else:
        assert mode in ("post_local","stream_local")
        forward,reply,refresh=0,s.bytes_head(n,False),0
    return dict(forward=forward,reply=reply,refresh=refresh)


def order(k,j):
    return [ARMS[(j+k+v)%6] for v in (0,1,-1,2,-2,3)]


def path(task,i):
    return f"next/dual/{task}-{SEEDS[task][i]}.json"


def cuts(mode,plan):
    return [s.LIMIT] if mode.startswith("post_") else list(plan)


@lru_cache(None)
def protocol():
    old=read(s.PROTO)
    design=read(s.DESIGN)
    files=("dual_plan","dual_worker","dual_engine","head_probe","stream_trial","stream_teacher",
           "stream_model","stream_plan","gemm","kernels")
    source=dict(old["code"],**{"opd/"+k+".py":runtime.digest(runtime.PROJECT/f"opd/{k}.py") for k in files})
    return dict(physical=old["physical"],seeds=SEEDS,steps=STEPS,modes=list(ARMS),block=BLOCK,
        design=runtime.digest(runtime.ROOT/s.DESIGN),previous=runtime.digest(runtime.ROOT/s.PROTO),
        cuts={k:design["tasks"][k]["cuts"] for k in TASKS},orders=[order(i,0) for i in range(6)],
        comparisons=[list(z) for z in CONTRASTS],sources=source,
        question="With public output weights, can we use both GPUs at the LM head while preserving a fixed numerical contraction order? Follow-up after the link probe and stream schedule were observed.",
        setup="Qwen3 8B teacher and 0.6B student. Same live rank-8 A and B output LoRA plus Q,V LoRA, 16 responses capped at 256. Use the existing frozen stream cuts. Three isolated pairs, one host. Completely new seeds.",
        design_note="Each of 24 consecutive states restored for each of 6 calls. Balanced order within each seed. Only dual advances, both parties keep independent synchronized optimizer states. This compares methods at common visited states.",
        controls="post_local is a single teacher call and one student-side projection. post_dual distributes that projection. stream_local and stream_remote run the published in-directory pilot schedule. serial uses exactly the dual communication, prefix and deferred updates, but the student waits for teacher results before starting its share.",
        computation="Send a prefix of round(n/2048) whole 1024-position tiles (half up, leave at least one position). Both sides evaluate the original slices. Student computes HA^T once, defers its dB contractions until the teacher partial arrives, then executes them in the original order and completes full-length FP32 matrix products. If no whole tile fits, run on student. Return FP32 partials. Send the aggregated A,B gradients to the teacher for AdamW.",
        timing="Synchronized maximum host wall over both ranks, from clearing gradients to completion of both optimizers. All generation, model passes, packet and gradient transfers and updates included. Excludes prompt preparation, warmup, state restoration, comparison and logging. Primary metric total supervised tokens divided by total seconds, using every call.",
        matching="Compare packet, student and teacher hidden hashes, BF16 backprop input, scalar KL, gradients, trainable weights, optimizer state within each schedule. Record differences across schedules and any mismatch within schedules. No filtering.",
        statistics="First four contrasts per task are primary. Holm over 8 two-sided exact signs of per-seed rate differences. Last contrast descriptive. Paired 20000 bootstrap draws of 4 seeds within each of 3 pairs. Intervals conditional on shared host and questions.",
        limits="No new answer scores. Wire count includes feature and partial-gradient traffic and mirror refresh but reports rollout messages separately. These fixed-width packets preserve a contraction order, they do not implement the minimum real-coordinate codec.")
