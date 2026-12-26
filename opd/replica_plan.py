"""Controlled matched updates to both output-head AdamW replicas."""
from functools import lru_cache
from . import dual_plan as dual, stream_plan as s, runtime
from .analysis import read

ROOT = runtime.ROOT / "next/replica"
PROTO = "next/replica/protocol.json"
SUMMARY = "next/replica/summary.json"
SEEDS = [10103+2*i for i in range(12)]
SIZES = (128,394,395,512,591,592,796,797,1024,1195,1196,2048,2390,4096,6144,8192)
MODES = ("single","refresh","repeat","remote","serial","dual")
REPS = 6
PRIMARY = (512,1024,4096,8192)
CONTRASTS = (("refresh","remote"),("repeat","remote"),("refresh","dual"),("serial","dual"),
             ("single","refresh"),("single","remote"),("repeat","refresh"),("remote","dual"))
PAIRWISE = 4


def path(i):
    return f"next/replica/call-{SEEDS[i]}.json"


def order(i,j):
    return [MODES[(i+j+v)%6] for v in (0,1,-1,2,-2,3)]


def sizes(i):
    return [SIZES[(i+5*j)%len(SIZES)] for j in range(len(SIZES))]


def fields(n,mode,d=s.D,t=s.T,v=s.V,r=s.R):
    if mode in ("dual","serial"):
        assert (d,t,v,r)==(s.D,s.T,s.V,s.R)
        return dual.fields(n,mode)
    if mode=="remote":
        return dict(forward=2*n*d,reply=2*n*d+4*(r*(v+d)+1),refresh=0)
    assert mode in ("single","refresh","repeat")
    return dict(forward=2*n*d if mode=="repeat" else 0,
                reply=2*n*t,refresh=4*r*(v+d) if mode=="refresh" else 0)


@lru_cache(None)
def protocol():
    old = read(dual.PROTO)
    src = {f"opd/{k}.py":runtime.digest(runtime.PROJECT/f"opd/{k}.py") for k in
            ("replica_plan","replica_worker","replica_engine","mirrored","dual_engine","dual_plan",
             "head_probe","stream_model","stream_plan","stream_teacher","models","online","distributed",
             "kernels","gemm","runtime")}
    sources = {**old["sources"],**src}
    return dict(sources=sources,physical=old["physical"],pilot=runtime.digest(runtime.ROOT/dual.PROTO),
        paper=runtime.digest(runtime.PROJECT/"docs/mirrored.md"),cuts=old["cuts"]["gsm"],
        seeds=SEEDS,sizes=list(SIZES),repeats=REPS,modes=list(MODES),primary=list(PRIMARY),
        tests=PAIRWISE,contrasts=[list(x) for x in CONTRASTS],orders=[order(0,j) for j in range(REPS)],
        question="What is the cost of requiring both devices to hold updated optimizer replicas? Exploratory follow-up to the single-call communication study. The teacher only needs the copy for subsequent teacher-side work.",
        data="Twelve new seeds balanced over pairs 01,23,45. Qwen3-8B teacher, Qwen3-0.6B student. One actual streamed reverse-KL update on fresh training prompts creates nonzero head AdamW moments. Sample real GSM8K validation trajectories with this student. Select 8192 live states in a random permutation and use nested subsets. Rank 8, nonzero A and B on output. Every trial restores the same head parameters and moments.",
        modes_note="single computes on student and does not maintain a teacher replica. refresh additionally transmits FP32 factor gradients to teacher. repeat transmits both sets of hidden states, both GPUs independently recompute all head gradients. remote sends H, returns BF16 dH, FP32 loss and both factor gradients. dual uses the same ordered split as the dual study with final gradient refresh. serial waits for prefix before computing student suffix.",
        precision="BF16 hidden states and delivered dH, FP32 A, B, their gradients, reduction and AdamW. No basis compression. Exact-real lower bounds and fixed-width byte counts have different break-even points.",
        outcomes="Max synchronized host time of both ranks from clearing head gradients through P2P, both projections on scheduled devices, reverse KL, h and factor gradients, mirror update and both head optimizers. Excludes initial update, sampling, training backbone, data gathering, logging and restore. Warm all six modes once per shape. Measure six balanced orders. Check trajectory provenance, KL, delivered dH and both head gradient, weight and optimizer hashes. No timing exclusions.",
        inference="Total measured time per seed, candidate throughput relative to reference. First four contrasts at 512,1024,4096,8192, Holm family of 16 paired exact sign tests. 20000 paired bootstraps within the three device pairs. Remaining sizes and comparisons descriptive. Shared host, questions and activations. No end-to-end throughput or answer claim.")
