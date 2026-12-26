"""Prespecified paired experiment. A-only is separated from training both factors."""
from functools import lru_cache

from . import runtime,stream_plan as s
from .analysis import read


ROOT="next/targets"
PROTO=ROOT+"/protocol.json"
SUMMARY=ROOT+"/summary.json"
TASKS=("gsm","math")
BOTH=("A","both")
STEPS,BLOCK=24,1024
SEEDS={task:[11113+k*100+2*i for i in range(12)] for k,task in enumerate(TASKS)}
BASE=("student","teacher","late32","early32","early16")
TESTS=(("student","early32"),("late32","early32"))


def modes(head):
    if head not in BOTH:
        raise ValueError(head)
    return BASE+(("refresh32",) if head=="both" else ("late16",))


def comparisons(head):
    return TESTS+(("teacher","early32"),("early32","early16"),("early32",modes(head)[-1]))


def order(head,i,j):
    return [modes(head)[(i+j+offset)%6] for offset in (0,1,-1,2,-2,3)]


def path(task,i,head):
    return f"{ROOT}/{task}-{SEEDS[task][i]}-{head}.json"


def payload(n,head,arm):
    if arm not in modes(head) or n<=0:
        raise ValueError((n,head,arm))
    v,r,d,t=s.V,s.R,s.D,s.T
    y=int(head=="both")
    if arm=="student":
        return dict(forward=0,reply=2*n*t,refresh=0)
    if arm=="teacher":
        return dict(forward=2*n*d,reply=2*n*d+4*(r*d+y*v*r+1),refresh=0)
    z=2 if arm.endswith("16") else 4
    return dict(forward=4*y*n*r,reply=z*n*d+4*(n*r+y*v*r+1),refresh=4*y*v*r)


@lru_cache(None)
def protocol():
    old=read(s.PROTO)
    cuts=read(s.DESIGN)
    names=("target_plan","target_engine","target_trial","target_worker","direction_kernel","gemm","kernels")
    files={f"opd/{k}.py":runtime.digest(runtime.PROJECT/f"opd/{k}.py") for k in names}
    return dict(physical=old["physical"],seeds=SEEDS,steps=STEPS,block=BLOCK,
        modes={key:list(modes(key)) for key in BOTH},primary=[list(x) for x in TESTS],
        previous=runtime.digest(runtime.ROOT/s.PROTO),schedule=runtime.digest(runtime.ROOT/s.DESIGN),
        cuts={k:cuts["tasks"][k]["cuts"] for k in TASKS},sources=dict(old["code"],**files),
        origin="Follow-up after the reverse stream data, frozen forward link probe and first three direction seeds. Uses the same tasks with new seeds. Changing to forward KL is a deliberate change of objective.",
        question="Can teacher-side sufficient statistics move vocabulary projection earlier? How do the wire, peak memory and time change when B also trains?",
        models="Fixed-weight Qwen3 8B teacher and Qwen3 0.6B with rank-eight Q,V and additive head LoRA. Batch 16. Same 256 cap. Seed paired across the two head choices, separate optimizer paths. No truncation beyond the cap.",
        arms="Student receives teacher hidden states. Teacher receives student states and mirrors all trainable head AdamW steps. Late and early compute p and q separately, either after both model passes or processing teacher windows before decoding ends. FP32 packets except suffix 16 casts the qW0 field only. Refresh32 reprojects the earlier teacher hidden rows to avoid storing full probabilities.",
        arithmetic="BF16 states and frozen heads, FP32 scores, LoRA and gradients. Direct routes use only forward KL in the fused kernel. Two-term BF16 residual contractions for the frozen weights on every path. BF16 dH at the consumer. One FP32 mean loss. Live steps include both optimizers, packing, communication and B refresh wherever needed.",
        wire="For separate computations the teacher only needs B. When B trains, student sends FP32 H A^T, receives FP32 q^T (H A^T) plus the other moments, then sends updated B to teacher. For A only the last three fields are unnecessary. A is never read by the separate teacher. No subspace basis compression.",
        reference="FP32 normalized softmax autograd on the full common states after each matched group. Record relative L2 of consumer dH, dA and optional dB, and absolute mean KL difference. Compare hashes within each equal-arithmetic group. All mismatches retained.",
        design="For 24 consecutive states restore each before 6 updates in balanced order. Only the full teacher-computed gradient advances. Do not pool A with both factors. 3 independent device pairs, one host. Exclude restoration, initial warmup, prompt retrieval, hashes and extra reference work. No new answer evaluation.",
        estimate="Total response tokens over maximum synchronized two-rank wall per step. Per task and head choice early32 vs student and vs late32. Eight exact two-sided paired sign tests adjusted together with Holm. Percentile ranges over 20000 paired resamples of 4 seeds within each hardware pair. Other contrasts descriptive.")
