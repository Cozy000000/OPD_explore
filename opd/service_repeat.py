"""A controlled replay of the first vLLM prefix failure, outside all primary timings."""
from itertools import combinations,permutations
from types import SimpleNamespace

import torch
from . import runtime,service
from .analysis import read
from .distributed import gather_records
from .online import prompt_hash
from .online_run import draw_id
from .service_trial import compare_prefix,control
from .unit_trial import dataset

SEED=4337
GROUP=4
LIMITS=(256,192,204)
ORDERS=list(permutations(LIMITS))*2
FILE="next/service_repeat.json"
SPEC="next/service_repeat_protocol.json"


def protocol():
    return dict(seed=SEED,group=GROUP,orders=[list(x) for x in ORDERS],
        design="Replay a single state selected because it failed. Rebuild five full vLLM updates from seed 4337.",
        scope="Post-hoc diagnostic only. Fixed LoRA export, inputs and request seeds, new adapter ID per call. No timing.",
        comparison="Compare all pairs within and across limits, truncating at the common cap. Count divergent row pairs and first divergent position.",
        selection="The historical failure can be replicated only if the starting adapter also matches. Record that check without filtering.",
        claim="Repeated requests share histories and are not independent trials. The intervention does not identify the source of the arithmetic difference.",
        parent=runtime.digest(runtime.ROOT/"next/service_protocol.json"))


def digest(rows):
    out={}
    for i,a in enumerate(LIMITS):
        for b in LIMITS[i:]:
            pair=[r for r in rows if sorted(r["limits"])==sorted([a,b])]
            assert len(pair)==(66 if a==b else 144)
            bad=[f for r in pair for z in r["diff"] for f in z]
            out[f"{a}_{b}"]=dict(pairs=len(pair),comparisons=len(pair)*32,divergences=len(bad),
                changed_pairs=sum(any(r["diff"]) for r in pair),
                earliest=min((f["first"] for f in bad if f["first"] is not None),default=None))
    return out


def run(rank):
    torch.use_deterministic_algorithms(True)
    assert read(SPEC)==protocol()
    t=dataset(rank,False)
    bridge=service.Service(t)
    try:
        controls=gather_records(control(t,bridge))
        t.reset(SEED)
        questions=t.data.order(SEED,32*7)
        for j in range(GROUP+1):
            t.update("full",questions[32*j:32*(j+1)],draw_id(SEED,j),graph=bridge)
        ids=t.local_batch_inputs(questions[32*(GROUP+1):32*(GROUP+2)])
        seed=draw_id(SEED,GROUP+1)+rank
        caps=sum([list(y) for y in ORDERS],[])
        blocks=[]
        records=[]
        for n in caps:
            f=None if n==256 else SimpleNamespace(target=n,cuts=(n,))
            p=bridge.generate(*ids,seed,frontier=f).pack().cpu()
            blocks.append(p)
            log=gather_records(dict(adapter=bridge.index,limit=n,draw=seed,
                  file=runtime.digest(bridge.file),packet=prompt_hash(p)))
            records.append(log)
        local=[]
        for i,j in combinations(range(len(caps)),2):
            a,b=(i,j) if caps[i]<=caps[j] else (j,i)
            local.append(compare_prefix(blocks[a],blocks[b],caps[a]))
        v=gather_records(local)
        rows=[dict(i=i,j=j,limits=[caps[i],caps[j]],diff=[v[0][k],v[1][k]])
             for k,(i,j) in enumerate(combinations(range(len(caps)),2))]
        info=digest(rows)
        files={z["file"] for log in records for z in log}
        assert len(files)==1
        original="next/service_gsm_mismatch_4337_4.json"
        match=None
        if (runtime.ROOT/original).is_file():
            ref=read(original)["steps"]["vllm-full"]
            match=ref["serving"][0]["sha256"] in files
    except BaseException:
        bridge.close(False)
        raise
    bridge.close()
    if rank==1:
        runtime.save(FILE,dict(control=controls,records=records,comparisons=rows,counts=info,
                          matches_failed_adapter=match,spec=protocol()))
        runtime.save("next/service_repeat_environment.json",runtime.manifest())


def snapshot():
    if not (runtime.ROOT/FILE).is_file():
        return {}
    x=read(FILE)
    assert x["spec"]==read(SPEC)==protocol()
    assert len(x["records"])==36 and len(x["comparisons"])==630
    assert len({z["file"] for r in x["records"] for z in r})==1
    assert x["counts"]==digest(x["comparisons"])
    assert [(k["i"],k["j"]) for k in x["comparisons"]]==list(combinations(range(36),2))
    for pair in x["comparisons"]:
        a,b=pair["i"],pair["j"]
        if pair["limits"][0]==pair["limits"][1]:
            for j in (0,1):
                same=(x["records"][a][j]["packet"]==x["records"][b][j]["packet"])
                assert same==(not pair["diff"][j])
    return dict(counts=x["counts"],matches_failed_adapter=x["matches_failed_adapter"])


def section(x,table):
    if not x:
        return []
    rows=[]
    for label,v in x["counts"].items():
        rows.append([label.replace("_"," / "),v["pairs"],v["changed_pairs"],
                     v["comparisons"],v["divergences"],v["earliest"] or "—"])
    verdict={True:"与原始分叉时导出的 BF16 文件相同。",False:"与原始分叉时的文件不同，不能称为原状态复现。",
             None:"没有可比对的历史文件。"}[x["matches_failed_adapter"]]
    return ["### 对外部引擎的同上限重复检查",
       "第一次严格检查在 GSM8K 种子 4337、第 5 个计时状态遇到不一致。我们重新从该种子运行五个完整更新，在下一批固定题目、LoRA 和每请求采样种子，轮换三个上限各重复 12 次。重建的适配器"+verdict,
       table(["上限组合","调用对","出现分叉的调用对","回答对","分叉回答对","最早差异位置"],rows),
       "同上限行核验相同请求能否逐位重现。异上限行只比较共同前缀和 EOS。调用之间沿用同一个引擎进程，每次用新的适配器编号。两两比较重复使用同一批回答，不能把这些计数视为独立抽样，也不能据此归因到某个具体内核。[复核原始记录](service_repeat.json)"]
