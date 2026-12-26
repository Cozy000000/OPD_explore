"""A 2 x 2 width control for frozen heads on actual Qwen3 checkpoints."""
from functools import lru_cache
import json
from . import stream_plan as s, runtime
from .analysis import read

ROOT = runtime.ROOT / "next/widths"
PROTO = "next/widths/protocol.json"
SUMMARY = "next/widths/summary.json"
# Student and teacher, respectively. Keys are written as teacher to student.
MODELS = {
    "8-06": ("0.6B", "8B", 1024, 4096),
    "14-06": ("0.6B", "14B", 1024, 5120),
    "8-4": ("4B-Instruct-2507", "8B", 2560, 4096),
    "14-4": ("4B-Instruct-2507", "14B", 2560, 5120),
}
SEEDS = {task: [9803 + 60*j + 2*i for i in range(12)] for j,task in enumerate(MODELS)}
STEPS = 24
BLOCK = 1024
WIDE = 2048
ARMS = ("local", "remote", "serial", "dual", "wide", "wide_remote")
LINK = ("local", "remote", "dual")
SIZES = (128, 512, 2048, 4096, 8192)
PROBES = (0, 6, 12, 18)
REPEAT = 3
LINK_REP = 24
CONTRASTS = (("local","remote"), ("local","dual"), ("serial","dual"),
             ("wide","dual"), ("wide","wide_remote"), ("remote","dual"), ("wide","local"))
PRIMARY = 4
HASHES = ("packet", "teacher", "student", "gradient", "body")
CHECKS = (*HASHES, "kl", "tokens", "token_bytes")


def model(name):
    return runtime.STUDENT.parent / ("Qwen3-" + name)


def path(task, i):
    return f"next/widths/{task}-{SEEDS[task][i]}.json"


def tile(mode):
    return WIDE if mode.startswith("wide") else BLOCK


def prefix(n, mode):
    if n < 1 or mode not in ARMS:
        raise ValueError((n, mode))
    if mode in ("local", "wide"):
        return 0
    if mode in ("remote", "wide_remote"):
        return n
    return BLOCK * min((n+BLOCK)//(2*BLOCK), (n-1)//BLOCK)


def fields(n, mode, d, t):
    m = prefix(n, mode)
    return dict(student=2*m*d, teacher=2*(n-m)*t, gradient=2*m*d, loss=4*(1 if m==n else m))


def order(k, j):
    return [ARMS[(k+j+v)%6] for v in (0,1,-1,2,-2,3)]


def link_order(k, j):
    return [LINK[(k+j+v)%3] for v in range(3)]


@lru_cache(None)
def protocol():
    source = ("width_plan","width_worker","width_engine","runtime","head_probe","stream_model",
              "stream_teacher","stream_plan","models","packed","ordered_decode","online",
              "distributed","gemm","loss","kernels")
    files = {"opd/"+k+".py":runtime.digest(runtime.PROJECT/f"opd/{k}.py") for k in source}
    physical = read(s.PROTO)["physical"]
    design = read(s.DESIGN)
    models = {}
    for a,b,d,t in MODELS.values():
        for name,size,student in ((a,d,True),(b,t,False)):
            root = model(name)
            cfg = json.loads((root/"config.json").read_text())
            assert (cfg["hidden_size"], cfg["vocab_size"], cfg["tie_word_embeddings"])==(size,s.V,student)
            models[name] = {f:runtime.digest(root/f) for f in ("config.json","tokenizer.json","generation_config.json")}
    assert len({x["tokenizer.json"] for x in models.values()})==1
    return dict(physical=physical, seeds=SEEDS, steps=STEPS, modes=list(ARMS), block=BLOCK, wide=WIDE,
        shapes={k:list(x) for k,x in MODELS.items()}, source=files, inputs=models,
        dataset=runtime.digest(runtime.DATASET), cuts=design["tasks"]["gsm"]["cuts"],
        design=runtime.digest(runtime.ROOT/s.DESIGN), orders=[order(i,0) for i in range(6)],
        contrasts=[list(z) for z in CONTRASTS], primary=PRIMARY,
        link=dict(modes=list(LINK), sizes=list(SIZES), repetitions=LINK_REP),
        probe=dict(steps=list(PROBES), repetitions=REPEAT),
        question="Do the positive, break-even and negative vector-byte predictions transfer to measured OPD steps? Post hoc follow-up to the stream study. No tuning on these measurements.",
        setup="Single host, three pairs of A800s, each split teacher and student. Full GSM8K response up to 256 tokens for 16 prompts. Public frozen BF16 heads and tied student embeddings. Student Q,V LoRA rank 8 and fused AdamW at 1e-5. Shared 0.6B prompt template and original graph decoder. Fixed GSM release points across checkpoints.",
        order="Restore the same student, moments and replay seed for each of six updates per state. Rotate call positions. Only local advances. Each new seed runs on one pair. Compare raw outputs, hidden states, loss, gradient, weights and optimizer at every state. Keep all timing samples, including any mismatches.",
        work="BF16 operands and pullback coefficients, FP32 GEMM outputs. Compute whole 1024-row slices on the teacher up to the nearest half rounded to full tiles, leave at least one row on the student. Dual evaluates both parts concurrently. Serial sends the same packets and delays the student contraction. Local and remote use 1024 rows, wide and wide_remote are student and teacher 2048-row baselines.",
        traffic="Uncompressed tensors measured by nbytes at P2P calls. Teacher-local KL returns a scalar FP32 plus BF16 hidden derivative. A strict prefix returns one FP32 loss per row to preserve reduction order. Teacher input messages are separate. Link probes use synthetic preallocated payloads, 3 warmups per arm, paired all-rank maximum synchronised host duration.",
        primary_estimand="Total sampled live tokens divided by total wall time from clearing gradients through on-policy sampling, all model calls and transfers, backward and AdamW. Max over the two synchronized ranks per call. Prompt preparation, warmup, validation, save/restore and probes excluded. Three independent repetitions of the head stage on cached activations on four fixed steps, reported separately.",
        inference="First four contrasts times four model pairs. Holm family of 16 two-sided exact sign tests on per-seed throughput. Paired 20000 bootstrap samples within physical pairs for pointwise intervals. Other contrasts, host link timings, head probes and traffic totals descriptive only. No separate quality or convergence test. Reused questions and one host, different seeds for each model pair.")
