"""Stronger contraction baselines for the distributed trainable-head measurements."""
from functools import lru_cache
from itertools import permutations
from . import runtime, dual_plan as dual, stream_plan as s
from .analysis import read

ROOT=runtime.ROOT/"next/contraction"
PROTO="next/contraction/protocol.json"
SUMMARY="next/contraction/summary.json"
TASKS=("gsm","math")
SEEDS={k:[10301+50*j+2*i for i in range(12)] for j,k in enumerate(TASKS)}
PAIRED={k:[10501+50*j+2*i for i in range(12)] for j,k in enumerate(TASKS)}
TRIALS=24
STEPS=100
MODES=("full_local","two_local","one_local","full_dual","two_dual","one_dual")
FITS=("full_local","two_dual","one_dual")
CONTRASTS=(("full_local","full_dual"),("full_local","two_local"),("two_local","two_dual"),
         ("full_local","two_dual"),("one_local","one_dual"),("two_local","one_local"),
         ("two_dual","one_dual"),("full_local","one_dual"))
PRIMARY=6
PRECISIONS=("full","two","one")


def order(i,j):
    return [MODES[(i+j+k)%6] for k in (0,1,-1,2,-2,3)]


def route(i):
    return list(permutations(FITS))[i%6]


def tag(task,i,name):
    return f"contract-{task}-{SEEDS[task][i]}-{name}"


def path(task,i,name,kind="train"):
    if kind=="paired":
        return f"next/contraction/paired/{task}-{PAIRED[task][i]}.json"
    return f"next/contraction/{kind}/{tag(task,i,name)}.json"


@lru_cache(None)
def protocol():
    old=read(dual.PROTO)
    keys=("contract_engine","contract_plan","contract_worker","models","distributed","ordered_decode","long_run",
          "math_run","math_tasks","quality","packed","head_probe","runtime","dual_engine","dual_plan",
          "fast_decode","stream_teacher","stream_model","stream_plan","gemm","kernels")
    sources={**old["sources"],**{f"opd/{k}.py":runtime.digest(runtime.PROJECT/f"opd/{k}.py") for k in keys}}
    return dict(sources=sources,physical=old["physical"],parent=runtime.digest(runtime.ROOT/dual.PROTO),
        seeds=SEEDS,paired=PAIRED,tasks=list(TASKS),fits=list(FITS),modes=list(MODES),
        cuts=old["cuts"],trials=TRIALS,steps=STEPS,orders=[order(0,j) for j in range(6)],
        route=[list(route(i)) for i in range(12)],comparisons=[list(z) for z in CONTRASTS],primary=PRIMARY,
        question="Does position splitting beat a stronger single-GPU contraction? Does quantizing only the incoming adjoint have visible effects in closed-loop OPD? Exploratory numerical sensitivity, no claim of a new low precision GEMM.",
        setup="Qwen3-8B to 0.6B. The trainable rank-8 output A,B and backbone Q,V, 16 sampled responses, live full reverse KL, EOS or 256, streaming cuts, 1024-row tiles and deterministic settings of the dual study. No head changes to the sampler. One student and one teacher per device pair.",
        arithmetic="Only the term dZ times the frozen base student head is modified. full uses FP32 operands and no TF32. one rounds dZ once to BF16. two adds a BF16 residual product. Both use BF16 base and FP32 product outputs. Do not replace logits, derivatives for A,B, KL, or final BF16 cast. Keep full base copy resident across arms.",
        paired_design="12 fresh seeds per task, independent of fits. 24 matched starting states, each re-sampled under each of 6 arms. Balanced order. Only full_dual advances. local sends teacher states and has no student-head mirror to refresh. dual partitions positions and synchronizes both heads. Use all measured calls, record exact hashes and errors against full_local on each input.",
        estimator="Useful tokens over sum of synchronized maximum rank host durations, clearing gradients through optimizer, including fresh generation. Exclude data prep, warm-up, state restore, subsequent error metrics, validation, checkpointing. 20000 paired seed bootstraps within each physical pair. Two-sided exact seed signs, first six contrasts x two tasks Holm.",
        training="Separately, 12 new seeds per task. 100 complete online updates each for full_local, two_dual and one_dual. Same initial model, prompts and seed stream per trio. Full validation KL on 128 fixed initial-student trajectories and teacher-forced NLL on the held-out references. No updates use reference answers.",
        endpoints="All fits on the same GSM8K 1319 or integer MATH 1024 test questions, greedy up to 512. GSM8K primary numeric match at 256, MATH primary boxed at 512. Compare both approximations to full_local on accuracy, held-out NLL and fixed KL. Separate family of twelve two-sided exact seed signs, Holm within that family. For accuracy also resample questions and seeds across models. No equivalence margin or quality claim based on a nonsignificant difference.")
