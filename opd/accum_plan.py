"""New 100-step optimization check after conditional gradient integrations."""
from functools import lru_cache
import hashlib
import random
from . import runtime,gpu_pairs,strata

ROOT=runtime.ROOT/"next/accum_train"
PROTO="next/accum_train/protocol.json"
PAIRS=("01","23","45")
TASKS=("gsm","math")
SEEDS={key:[8301+40*k+2*i for i in range(12)] for k,key in enumerate(TASKS)}
STEPS=100
COUNT=4
ARMS=("independent","stratified")


def order(idx):
    return ARMS[::(-1 if idx%2 else 1)]


def path(task,idx,arm,kind="train"):
    return f"next/accum_train/{kind}/"+tag(task,idx,arm)+".json"


def tag(task,idx,arm):
    return f"accum-{task}-{SEEDS[task][idx]}-{arm}"


def choices(seed,step,arm):
    """Common independent remainders and permutation across the two schedules."""
    rng=random.Random(f"accum-cut-1-{seed}-{step}")
    if arm=="stratified":
        return strata.uniforms(COUNT,rng)
    assert arm=="independent"
    raw=[rng.random() for _ in range(COUNT)]
    rng.shuffle(raw)
    return raw


def cuts(uu):
    return [next(e for j,e in enumerate(strata.ENDS) if v<sum(strata.MASS[:j+1])) for v in uu]


def prompts(data,seed):
    return [[random.Random(f"accum-x-1-{seed}-{j}-{b}").sample(data.train,32)
            for b in range(COUNT)] for j in range(STEPS)]


def signature(ids):
    return hashlib.sha256(str(ids).encode("ascii")).hexdigest()


@lru_cache(None)
def protocol():
    sources=("accum_plan","accum_worker","accum_trial","online","ordered_decode","strata",
             "coverage_reference","training","quality","long_run","deployment","math_tasks",
             "math_run","online_run","rollout_pilot","distributed","packed")
    return dict(physical=gpu_pairs.mapping(),paired=SEEDS,pairs=[PAIRS[i%3] for i in range(12)],
        orders=[list(order(i)) for i in range(12)],steps=STEPS,count=COUNT,
        endpoints=list(strata.ENDS),mass=list(strata.MASS),
        parent=runtime.digest(runtime.ROOT/"next/accumulation_summary.json"),
        law=runtime.digest(runtime.ROOT/"next/token_plans.json"),
        status="Exploratory follow-up. Defined after inspecting conditional gradient MSE on the same tasks and before optimizer runs on these new seeds. Reused questions and models.",
        intervention="Four iid uniforms vs one independent uniform per quarter followed by one uniform permutation. Couple arms by sharing remainders and permutation. Both ranks receive the same horizon within each microbatch. The l2 token correction is fixed.",
        setup="Qwen3-8B teacher, Qwen3-0.6B student. Q,V rank-8 FP32 LoRA, frozen vocabulary heads and embeddings. AdamW lr 1e-5. Independent question sampling without replacement within each group of 32, with replacement across groups. Same initial weights, prompts and rollout random streams in a pair. Always regenerate from the current student.",
        target="Mean of four individually token-normalized microbatch gradients. FP32 accumulation with parameters fixed, divide by four, sum DP gradient once and execute one AdamW step. Not the token mean of a concatenated batch.",
        clock="At each update, synchronize both ranks. Use the larger elapsed wall time including the four rollouts, teacher, student, loss, backward, normalization, gradient summation and optimizer. Exclude zero_grad, validation, digests, logging and data setup. No trimming. Three concurrent pairs on one host. One arm at a time within each pair, start order balanced within pair and task.",
        check="Before fitting, compare one accumulated gradient to a mean of four ordinary per-batch DP gradients computed from the same initial state on held-out prompts. Require relative error below 1e-5. This also warms up kernels. Check replica hashes, scheduled horizons, effective lengths, nonnegative weights and unit mass in every training update.",
        primary="Within each fit use the sample SD of 100 step times divided by their mean, and the nearest-rank p95 (95th sorted observation in seconds). Four comparisons across two tasks, stratified minus independent. Two-sided exact sign tests over paired seeds, excluding ties, with Holm across all four.",
        secondary="Mean step duration, generation rounds, counts, TPS, full-branch omission, frozen and fresh KL on 128 validation items, gold NLL, and greedy numeric accuracy on GSM8K at 256 and local integer MATH at 512. Report both cutoffs without testing for significance or equivalence.",
        intervals="20,000 paired bootstrap resamples of seeds for means of differences. Accuracy uses 10,000 crossed seed/item bootstrap replicates. Intervals describe this node and these tasks only.",
        code={k:runtime.digest(runtime.PROJECT/("opd/"+k+".py")) for k in sources})
