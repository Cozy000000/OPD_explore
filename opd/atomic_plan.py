"""Second independent permutation of OPD prompt assignments, after the split=1 result."""
from math import exp,log,fsum
import random
from statistics import median
from . import runtime
from .analysis import read


MODES=("standard","shrink","atomic2","selected")
PAIRS=("01","23","45")
SHAPES=(8,16,512,2048)
DIR="next/atomic"
PLAN=DIR+"/protocol.json"
PICK=DIR+"/choice.json"
FILENAME="NVIDIA_A800_SXM4_80GB_SHRINK.json"
TUNE=("small","large")
N,ROUNDS,REPS,GROUP=17,9,16,8


def phase_order(j):
    return [MODES[(j+i)%4] for i in (0,1,3)]


def permutation(task,seed):
    ids=list(range(128))
    random.Random(f"new-atomic-check-2/{task}/{seed}").shuffle(ids)
    return ids


def tile(m,k,warps,split):
    return dict(block_m=m,block_n=16,block_k=k,split_k=split,num_warps=warps,
                num_ctas=1,group_size_m=8,num_stages=2,max_nreg=None)


def default(m,mode):
    m=int(m)
    split=dict(standard=64 if m<128 else 8,shrink=1,atomic2=2)[mode]
    return tile(32,256 if m<128 else 32,4,split)


def variants():
    return [tile(m,k,w,s) for s in (1,2) for m in (16,32) for k in (32,64,128,256) for w in (2,4,8)]


def group(m):
    return TUNE[int(int(m)>=128)]


def config(mode,choice=None):
    def pick(m):
        return choice[group(m)]["config"] if mode=="selected" else default(m,mode)
    return {"2":{str(j):{str(m):{"1024":{"8":pick(m)}} for m in (127,128)} for j in (1,2,3)}}


def path(mode):
    return f"{DIR}/{mode}/{FILENAME}"


def candidate_data(i,m):
    order=list(range(-1,len(variants())))
    random.Random(f"atomic-calibration-{i}-{m}").shuffle(order)
    return dict(m=m,order=order,seed=8804400+10*m+i,default=default(m,"standard"))


def calibration(i):
    return dict(cases=[candidate_data(i,m) for m in SHAPES],grid=variants(),n=N,
                repeats=REPS,rounds=ROUNDS,group=GROUP,device=i)


def protocol():
    base=read("next/shrink_protocol.json")
    files=["atomic_plan","atomic_micro","atomic_worker","shrink_trial","shrink_probe","service",
           "vllm_worker","service_trial","online","long_run","fast_decode","runtime"]
    return dict(mapping=base["mapping"],students=base["students"],profiles=list(MODES),
        phases=[phase_order(p) for p in range(4)],orders=base["orders"],limits=base["limits"],
        engine=base["engine"],options=base["options"],original=runtime.digest(runtime.ROOT/"next/shrink_protocol.json"),
        sources={f:runtime.digest(runtime.PROJECT/f"opd/{f}.py") for f in files},
        assignments={t:{s:permutation(t,int(s)) for s in seeds} for t,seeds in base["students"].items()},
        calibration=[calibration(i) for i in range(6)],
        scope="Second experiment after the unsplit result. Same 24 adapters and 128 validation questions per task. Reassign questions to random streams by checkpoint. No test scores.",
        intervention="Four modes on each physical pair. Default, unsplit, two atomic partitions, separately calibrated. Only the shrink launch settings change within vLLM.",
        calibration_rule="On independent synthetic BF16 matrices, choose one of 48 configurations per size bucket. All 6 GPUs and both shapes must have finite results, zero replay differences and FP64 discrepancy <0.005. Minimize geometric mean of paired event median ratios against default. Ties by index. No fitting to answer tokens.",
        measure="For each input, 17 separate calls plus 9 timed rounds replaying a graph containing 8 complete zero-plus-shrink calls 16 times. Report device event times per call. The standalone input resolver is process-local. The integrated test uses files only.",
        comparisons="At each restored checkpoint compare two full responses and two short responses to the corresponding full prefix. Count token, length or EOS differences, AdamW/gradient and KL equality. Check for changes relative to default separately.",
        timing="Use all 96 full calls per task and mode for token/s. Relative to default and unsplit. Resample the 4 paired checkpoint clusters within each of 3 pairs 20000 times. Report all cells regardless of mismatches.",
        limits_note="Fixed virtual batches, one worker per device, one host. Within-call stability is distinct from bitwise agreement with another reduction. Calibration is exploratory.")


def choose(data):
    assert len(data)==6 and sorted(x["device"] for x in data)==list(range(6))
    grid=variants()
    cells={k:[] for k in TUNE}
    for z in data:
        assert [x["m"] for x in z["shapes"]]==list(SHAPES)
        for x in z["shapes"]:
            cfg=candidate_data(z["device"],x["m"])
            assert x["order"]==cfg["order"] and cfg["seed"]==x["seed"]
            vals=x["results"]
            assert [v["index"] for v in vals]==cfg["order"]
            for v in vals:
                assert len(v["us"])==ROUNDS and all(0.<t<1.e5 for t in v["us"])
                assert v["config"]==(grid[v["index"]] if v["index"]>=0 else cfg["default"])
                assert 0<=v["changes"]<N and v["error"]>=0
            cells[group(x["m"])].append({v["index"]:v for v in vals})
    choice={}
    for k,samples in cells.items():
        assert len(samples)==12
        scores=[]
        for j,c in enumerate(grid):
            ok=all(g[j]["changes"]==0 and g[j]["error"]<.005 for g in samples)
            times=[median(g[j]["us"])/median(g[-1]["us"]) for g in samples]
            scores.append(dict(index=j,ok=ok,ratio=exp(fsum(map(log,times))/len(times))))
        best=min((row for row in scores if row["ok"]),key=lambda z:(z["ratio"],z["index"]))
        choice[k]=dict(config=grid[best["index"]],scores=scores,**best)
    return choice


def locked():
    assert read(PLAN)==protocol()
    data=[read(f"{DIR}/gpu-{i}.json") for i in range(6)]
    choice=choose(data)
    assert read(PICK)==choice
    for mode in MODES[1:]:
        assert read(path(mode))==config(mode,choice)
    return choice
