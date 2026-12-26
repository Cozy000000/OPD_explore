"""Choose when to deliver teacher inputs without shortening any response.

This module is CPU-only. Position j supervises sampled word j. The last
prompt state already predicts word 1. At a nonterminal frontier u the
first min(u, response_length-1) generated words can enter the teacher.
"""
from functools import lru_cache
from itertools import combinations
from statistics import median

from . import runtime,gpu_pairs
from .analysis import read


ROOT=runtime.ROOT/"next"/"stream"
PROTO="next/stream/protocol.json"
DESIGN="next/stream/design.json"
PAIRS=("01","23","45")
BATCH,LIMIT,D,T,V,R=16,256,1024,4096,151936,8
NODES=tuple(range(0,LIMIT,32))+(240,248,LIMIT)
REGULAR=(0,64,128,192,LIMIT)
PARTS=5
HOLD=24
STEPS=100
CHECKS=(0,HOLD,STEPS)
FIXED=128
PILOTS=dict(gsm=(6907,6911,6917,6947,6949,6959),math=(6961,6967,6971,6977,6983,6991))
SEEDS=dict(gsm=(7013,7019,7027,7039,7043,7057),math=(7069,7079,7103,7109,7121,7127))
ARMS=("post_local","post_remote","replay_remote","stream_local","stream_remote","regular_remote")
FOLLOW=("stream_remote","stream_local","post_local")


def bytes_head(n,remote):
    # Exact storage types at the consumer. G enters the backbone as BF16 on both paths.
    return 4*n*D+4*(R*(V+D)+1) if remote else 2*n*T


def arms(j,seed_position):
    # Williams design, each method has every possible within-step slot once per cycle.
    offsets=(0,1,-1,2,-2,3)
    return [ARMS[(j+seed_position+v)%len(ARMS)] for v in offsets]


def run_order(index):
    from itertools import permutations
    return list(list(permutations(FOLLOW))[index])


def path(kind,plan):
    if kind.startswith("post_"):
        return (LIMIT,)
    if kind.startswith("regular"):
        return REGULAR
    if kind not in ARMS:
        raise ValueError(kind)
    return tuple(plan)


def observed(u,count,alive,*,final=False):
    return count-1+(int(alive) if not final else 0)


def cost(ends,ready,service,student):
    last=-1
    finish=0.
    for end in ends:
        finish=max(finish,ready[end])+service[last,end]
        last=end
    assert last==max(ready)
    return max(finish,ready[last]+student),len(ends),finish


def optimal(ready,service,student,parts):
    """Earliest finish at a fixed endpoint and number of blocks dominates later ones."""
    nodes=sorted(ready)
    assert min(ready)>=0 and min(ready.values())>=0 and min(service.values())>0
    assert min(student,parts)>=0 and all(ready[u]<=ready[v] for u,v in zip(nodes,nodes[1:]))
    layer={-1:(0.,())}
    choices=[]
    for step in range(1,parts+1):
        following={}
        for v in nodes:
            options=[(max(f,ready[v])+service[u,v],route+(v,))
                     for u,(f,route) in layer.items() if u<v]
            if options:
                following[v]=min(options)
        if nodes[-1] in following:
            finish,route=following[nodes[-1]]
            choices.append((max(finish,ready[nodes[-1]]+student),step,finish,route))
        layer=following
    value,count,finish,plan=min(choices)
    assert (value,count,finish)==cost(plan,ready,service,student)
    return dict(cuts=list(plan),finish_ms=finish,critical_ms=value,parts=count)


def all_paths(nodes,parts):
    for i in range(min(len(nodes),parts)):
        for x in combinations(nodes[:-1],i):
            yield (*x,nodes[-1])


def fit(records):
    ready={v:median(x["ready_ms"][str(v)] for x in records) for v in NODES}
    service={(u,v):median(x["service_ms"][f"{u}/{v}"] for x in records)
            for u,v in combinations((-1,*NODES),2)}
    student=median(x["student_ms"] for x in records)
    best=optimal(ready,service,student,PARTS)
    base=cost([LIMIT],ready,service,student)
    fixed=cost(REGULAR,ready,service,student)
    exact=min(cost(p,ready,service,student) for p in all_paths(NODES,PARTS))
    assert exact==(best["critical_ms"],best["parts"],best["finish_ms"]) and exact<=base and exact<=fixed
    return dict(**best,post_ms=base[0],regular_ms=fixed[0],enumerated=sum(1 for _ in all_paths(NODES,PARTS)),
                ready_ms={str(k):v for k,v in ready.items()},
                service_ms={f"{u}/{v}":z for (u,v),z in service.items()},student_ms=student)


def select():
    tasks={}
    for task,group in PILOTS.items():
        cases=[]
        for k,pair in enumerate(PAIRS):
            pilot=read(ROOT/f"pilot_{pair}_{task}.json")
            assert pilot["spec"]==runtime.digest(runtime.ROOT/PROTO)
            assert [x["seed"] for x in pilot["records"]]==list(group[2*k:2*k+2])
            cases.extend(pilot["records"])
        tasks[task]=fit(cases)
    return dict(tasks=tasks,spec=runtime.digest(runtime.ROOT/PROTO))


@lru_cache(None)
def protocol():
    files=("opd/stream_plan.py","opd/stream_model.py","opd/stream_teacher.py","opd/stream_trial.py",
       "opd/stream_worker.py","opd/ordered_decode.py","opd/head_probe.py","opd/models.py","opd/packed.py")
    return dict(physical=gpu_pairs.mapping(),pilot={k:list(v) for k,v in PILOTS.items()},
        seeds={k:list(v) for k,v in SEEDS.items()},batch=BATCH,limit=LIMIT,d=D,t=T,v=V,r=R,
        max_parts=PARTS,grid=list(NODES),uniform=list(REGULAR),arms=list(ARMS),follow=list(FOLLOW),
        paired_steps=HOLD,steps=STEPS,checkpoints=list(CHECKS),fixed_prefixes=FIXED,
        aim="Overlap teacher prefix evaluation with the current student rollout. Preserve every target and apply one update after response completion.",
        novelty="Prior streaming OPD exists. Study a same-version final update with one teacher visit per causal input and replicated output-head optimizer.",
        model="Qwen3-0.6B and Qwen3-8B on separate A800s. Rank-8 query and value LoRA with alpha 16. Untied additive rank-8 output LoRA on frozen shared base. AdamW lr 1e-5, no global clipping.",
        pilot_policy="Six independent pilot trajectories per task. Median release and service times, two timed calls per edge after warmup. Minimize the predicted join time before the head under at most five chunks, then chunk count, then teacher finish. Confirm by enumeration. Freeze cuts before trial seeds.",
        ready="Endpoint u<256 is reached after u draws, including 0 at prompt release. Send at most u generated inputs, omitting EOS and the last target at the cap. Never ask for an unobserved token.",
        messages="Prompt IDs and responses in fixed-size padded int32 payloads with one count per row. Local uses BF16 teacher states. Remote sends BF16 student activations and returns BF16 backbone derivative, FP32 factor gradients and loss. Head and AdamW state updated on both sides using those factor gradients. No weight resynchronization payload.",
        paired_order=[arms(0,k) for k in range(6)],training_order=[run_order(k) for k in range(6)],
        experiment="Each task has six matched seeds. First 24 steps of stream_remote replay every route in cyclic balanced order starting from the same state. Advance stream_remote. Continue to step 100. Independently run stream_local and post_local for 100 steps each. The run order uses every permutation. Post arms use one full teacher pass. Replay runs the selected segmentation only after generation. Regular streams at 0/64/128/192/256.",
        metric="Use sum of supervised tokens over sum of slower-rank synchronized wall seconds. Includes prompt packet assembly, generation, training forward, teacher, both projections, link, backward and optimizer. Exclude prompt lookup, validation, restored-state setup, barriers, hashing. Record losses and hashes after timing.",
        checks="Require same rollout in all six paired variants, identical hidden derivative, head and backbone updates for same teacher segmentation within each matched step, identical head optimizer on both devices when remote, exact independently followed local/remote state sequences at fixed cuts. Measure whole-vs-segmented teacher errors separately. Track full-prefill validation KL on frozen initial prefixes at 0,24,100.",
        comparisons=[["stream_remote","post_local"],["stream_remote","replay_remote"],
            ["stream_local","post_local"],["post_remote","post_local"],["stream_remote","stream_local"],
            ["stream_remote","regular_remote"],["replay_remote","post_remote"]],
        primary="Per-task synchronized 24-step paired throughput, stream_remote vs post_local. Report paired seed bootstrap CI and whether its lower end exceeds 5%. Attribution contrasts and 100-step trajectories are secondary. Use all seeds irrespective of sign. No claims against replicated training or improved answer quality.",
        controls="Timing repeats on one host with simultaneous work on three pairs. No statistical independence claimed across devices.",
        code={k:runtime.digest(runtime.PROJECT/k) for k in files})
