"""Out-of-sample test of changing the KL objective after an observed NLL increase."""
from functools import lru_cache
from itertools import permutations
from . import runtime,gpu_pairs


PROTO="next/directions/protocol.json"
ROOT=runtime.ROOT/"next/directions"
PAIRS=("01","23","45")
SEEDS=dict(gsm=(8009,8011,8017,8039,8053,8059,8069,8081,8087,8089,8093,8101),
           math=(8111,8117,8123,8147,8161,8167,8171,8179,8191,8209,8219,8221))
ALPHA=dict(reverse=1.,mixed=.5,forward=0.)
ARMS=tuple(ALPHA)
STEPS=200
CHECKS=(0,100,200)
LIMIT=256
LINK_ARMS=("hidden","roundtrip","moment32","moment16")
SIZES=(128,512,2048,8192)
REPEATS=12
PILOT_SEED=8291
D,T,V=1024,4096,151936


def route(index):
    return list(permutations(ARMS))[index%6]


def launch_index(k,part):
    return 3*part+k


def order(j):
    return tuple(LINK_ARMS[(j+i)%4] for i in (0,1,-1,2))


def tag(task,i,method):
    return f"direction-{task}-{SEEDS[task][i]}-{method}"


def path(task,i,method,kind="train"):
    return "next/directions/"+kind+"/"+tag(task,i,method)+".json"


def payload(n,name):
    if name=="hidden":
        return 2*n*T
    if name in ("roundtrip","moment32"):
        return 4*n*D+4
    if name=="moment16":
        return 2*n*D+4
    raise ValueError(name)


@lru_cache(None)
def protocol():
    files=("direction_plan","direction_kernel","direction_trial","direction_link","direction_worker",
       "ordered_decode","online","training","quality","long_run","deployment","math_tasks","math_run")
    return dict(physical=gpu_pairs.mapping(),seeds={k:list(v) for k,v in SEEDS.items()},
        orders=[list(route(i)) for i in range(12)],pairs=[PAIRS[i%3] for i in range(12)],
        alpha=ALPHA,steps=STEPS,cap=LIMIT,checks=list(CHECKS),
        aim="Diagnose the disagreement between lower reverse KL on fixed student histories and higher reference NLL after extra updates. Change the objective explicitly.",
        disclosure="Exploratory follow-up planned after GSM8K deployment endpoints. Earlier fixed-horizon, time and output-head work uses reverse KL. Data partitions are reused. No new test population.",
        models="Frozen Qwen3-8B teacher and Qwen3-0.6B base with rank-8 Q,V LoRA, scale two, AdamW lr 1e-5. All heads and embeddings frozen. No reference tokens or correctness labels used in any update.",
        trial="Three fresh fits per seed. DP on two A800s, 16 responses per GPU, current student full categorical sampling at temperature 1 to EOS or 256. Same initialization, question order and random seeds per triplet. No reuse of later actions across policies.",
        rule="Alpha multiplies KL(p||q), one minus alpha multiplies KL(q||p), p student. One fused kernel computes both losses and their weighted pullback, using global token count. BF16 head and logits gradient contraction, FP32 logits and reductions.",
        primary="At 200 steps compare the two alternatives against reverse on reference answer NLL (128 validation questions) and greedy numeric accuracy (1319 local GSM8K test items at 256, 1024 held-out MATH integer problems at 512). Paired two-sided exact sign tests over seeds excluding ties. Holm jointly over eight tests. Differences use alternative minus reverse.",
        precision="NLL and KL intervals use 20,000 paired seed resamples. Accuracy intervals resample both seed and item 10,000 times. Describe given tasks, no equivalence claims. Report 512 and 256 readouts of the same greedy run.",
        diagnostic="Initial student histories fixed within each seed. On those histories, fresh histories and raw validation labels, evaluate both KL directions at checkpoints 0,100,200. Gold NLL decomposes into teacher entropy, forward KL, and a reference-vs-teacher cross-entropy residual.",
        split="The head-only comparison uses a single frozen student per pair and per task. These messages are not used in DP training. Compare four exact-arithmetic forward-KL routes on matched activations from initial held-out rollouts. BF16 and FP32 are distinct finite precision conditions.",
        link=dict(arms=list(LINK_ARMS),sizes=list(SIZES),paired_order=[list(order(j)) for j in range(REPEATS)],
              warmup=2,repeats=REPEATS,pilot_seed=PILOT_SEED,
              hidden="Send BF16 teacher states. Student evaluates both projections and the fused forward gradient.",
              roundtrip="Send BF16 student states. Teacher evaluates both projections. Return BF16 dH with FP32 KL.",
              moment32="In parallel each side computes its own probability moment against the student weight. Teacher sends FP32 E_q[W_s] and summed FP32 entropy.",
              moment16="Same moment method but with BF16 vector transmission, entropy FP32. Each moment contraction splits FP32 probabilities into two BF16 matrices.",
              clock="Max synchronized two-rank wall time. Includes head computation, packing and exchange. Excludes backbone, rollout and optimizer.",
              audit="Before training compare fused objectives with FP32 autograd. Require per-token KL absolute error under 1e-3 and gradient relative L2 under .02. Report all communication errors separately regardless of magnitude.",
              error="Absolute mean KL error and relative L2 of consumer BF16 dH vs independent FP32 autograd. Also validate per-token bidirectional objectives on the same data.",
              controls="Fixed heads, single host with three independent pairs. No claim of benefit across production topologies or reproduction of a reverse KL by a forward KL."),
        code={k:runtime.digest(runtime.PROJECT/("opd/"+k+".py")) for k in files})
