"""Prospective seed replication of a secondary finding, using a full-response control."""
from functools import lru_cache

from . import runtime,accum_plan as initial,cap_plan as cap,moment_coupling as law
from .analysis import read

ROOT=runtime.ROOT/"next/replication"
PROTO="next/replication/protocol.json"
SUMMARY="next/replication/summary.json"
TASKS=initial.TASKS
SEEDS={k:[11003+50*j+2*i for i in range(12)] for j,k in enumerate(TASKS)}
PAIRS=initial.PAIRS
COUNT=initial.COUNT
STEPS=initial.STEPS
ARMS=("independent","stratified","cap836","full")
QUALITY=(("independent","stratified","accuracy"),("full","stratified","accuracy"))
PERF=(("independent","stratified","p95"),("full","stratified","tps"),
      ("independent","cap836","maximum"),("independent","cap836","p95"))
CONTRASTS=(("independent","stratified"),("independent","cap836"),("full","stratified"),
           ("full","independent"),("full","cap836"))
signature=initial.signature
prompts=initial.prompts


def order(i):
    phase,pair=divmod(i,3)
    return [ARMS[(phase+pair+j)%4] for j in (0,1,-1,2)]


def tag(task,i,arm):
    return f"replicate-{task}-{SEEDS[task][i]}-{arm}"


def path(task,i,arm,kind="train"):
    return "next/replication/"+kind+"/"+tag(task,i,arm)+".json"


def choices(seed,j,arm):
    if arm in initial.ARMS:
        return initial.choices(seed,j,arm)
    if arm=="cap836":
        return law.draw(seed,j,836)
    assert arm=="full"
    return [1.-2.**-24]*4


def cuts(values):
    # 'full' always uses ordinary token weights, even though its cut is 256.
    return initial.cuts(values)


@lru_cache(None)
def protocol():
    before=read(initial.PROTO)
    source=("retake_plan","retake_trial","retake_worker","accum_trial","accum_plan","online","runtime",
            "ordered_decode","math_run","long_run","quality","deployment","cap_plan","moment_coupling","strata")
    code={**before["code"],**{k:runtime.digest(runtime.PROJECT/f"opd/{k}.py") for k in source}}
    return dict(seeds=SEEDS,steps=STEPS,micro=COUNT,arms=list(ARMS),order=[order(i) for i in range(12)],
        physical=before["physical"],code=code,original=runtime.digest(runtime.ROOT/initial.PROTO),
        discovery=runtime.digest(runtime.ROOT/"next/accum_train/summary.json"),caps=runtime.digest(runtime.ROOT/cap.PROTO),
        primary=[list(z) for z in QUALITY],performance=[list(z) for z in PERF],comparisons=[list(z) for z in CONTRASTS],
        rationale="GSM8K accuracy improved by 0.71 pp as a secondary measurement in the 48-fit stratification experiment. This is a new-seed replication, with the same test items, frozen before these new runs. Include both tasks, the same full-response control and the smallest certified cap on the planned sum. Do not pool discovery and replication in the primary result.",
        setup="12 new seeds per task, four independent 100-step training paths each. Frozen heads, rank-8 student Q,V LoRA, 32 current-student responses per microbatch, four independently normalized microbatches averaged before one AdamW step. Fixed update budget, not fixed wall time or token budget. Same initialization, data schedule and sampling seeds within a quartet. Three physical A800 pairs at once. Balanced order within every pair.",
        algorithms="independent and stratified preserve the earlier four-endpoint projection. cap836 is the pairwise-independent bounded sum law with the same marginal. full uses no early stop other than EOS, at most 256 tokens and uniform global weights within each microbatch. Ordinary full is also tested against four separate full-gradient steps before each quartet.",
        quality="Primary accuracy comparisons: stratified minus independent and stratified minus full. Both GSM8K (numeric 256) and integer MATH (boxed 512). Holm across these four two-sided paired exact seed sign tests, ignoring ties. 10000 paired crossed bootstrap replicates of questions and seeds for intervals. A positive confirmation requires a positive mean, Holm p<=0.05 and positive crossed interval lower endpoint. No equivalence claim. Same questions, fresh training seeds, no untapped task population.",
        clocks="Max synchronized wall time of both ranks, four rollouts through shared optimizer step inclusive, data prep, zero_grad and verification excluded. Per-seed TPS is total actual supervised positions over total seconds. Separate Holm family of eight specified paired sign tests on throughput, maximum and nearest-rank P95 of 100 updates. All clock samples retained. 20000 paired resamples of seeds within physical pairs. Other metrics descriptive.",
        limits="No new answer datasets. Fixed initial validation prefixes and raw reference NLL use the same 128 validation questions as the earlier experiment. The full-response control has a different horizon law. Pairwise independence preserves moments of a fixed sum of microbatch gradients, not moments after nonlinear optimizer steps.")
