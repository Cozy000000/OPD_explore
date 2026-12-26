"""Answer-length sensitivity after the direction experiment. No new training."""
from functools import lru_cache
from datetime import timedelta
import os
import uuid
from . import runtime,direction_plan as p
from .analysis import read


ROOT="next/answer_length"
PROTOCOL=ROOT+"/protocol.json"
SUMMARY=ROOT+"/summary.json"
COLUMNS=("id","replay","length512","end512","prefix","long","length1024","end1024",
         "first_diff","hit_short","hit_long","hit_replay")
CUTS=dict(gsm=[256,512],math=[512,1024])


def name(i,method):
    return ROOT+f"/{p.SEEDS['math'][i]}-{method}.json"


@lru_cache(None)
def protocol():
    prior=read("next/directions/summary.json")
    assert prior["fits"]==72 and prior["answers"]==84348
    data={p.path(k,i,m,"score"):runtime.digest(runtime.ROOT/p.path(k,i,m,"score"))
          for k in CUTS for i in range(12) for m in p.ARMS}
    for a in ("initial","teacher"):
        fn=f"next/math/{a}-1024.json"
        data[fn]=runtime.digest(runtime.ROOT/fn)
    libs=("answer_length","direction_plan","models","fast_decode","math_run","math_tasks",
          "quality","long_run","online_stats","tail_effect")
    return dict(physical=p.protocol()["physical"],original=runtime.digest(runtime.ROOT/"next/directions/summary.json"),
        source={f"opd/{k}.py":runtime.digest(runtime.PROJECT/f"opd/{k}.py") for k in libs},
        prior=data,seeds=p.protocol()["seeds"],pairs=p.protocol()["pairs"],cuts=CUTS,columns=list(COLUMNS),
        aim="After seeing all 12 math seeds lose accuracy at 512 with forward KL despite lower NLL, ask whether more generation changes the paired gap. The same question set is reused. No checkpoint selection.",
        data="All three arms at step 200 for 12 seeds from each task. Use saved GSM8K 256/512 pairs. Regenerate MATH integer 1024 greedily with a parsed checkpoint on that same trajectory at 512. Also separately regenerate at 512 with the original decoder buffer shape.",
        controls="Keep all outputs even on mismatches. Check archived and replayed 512 parse, length and EOS, then exact prefix tokens on 512 replay vs 1024, length and EOS. first_diff is a 1-indexed position, zero when all first 512 slots agree including padding.",
        decomposition="On one long trajectory, correct(long)-correct(short) = wrong to right minus right to wrong. Report new minus reverse for the change in accuracy. The archived score and same-trajectory short score may differ, reported separately.",
        tests="Exploratory family of six paired signs. For pure forward and half reverse vs reverse, test the accuracy interaction with length on each task and the full MATH result at 1024. Holm across six. Also give paired 10000-draw seed and question bootstrap intervals. Anchors previously measured at 1024 are descriptive, not part of the tests.",
        limits="No inference on other test sets, stochastic samples or changed training horizons. No claims of equivalence from overlapping intervals.")


def answers(rank,samplers,data):
    import torch
    from .math_tasks import boxed
    from .distributed import gather_records
    rows=[]
    short,long=samplers
    for i in range(0,1024,64):
        ids=list(range(i+32*rank,i+32*rank+32))
        inputs=data.batch(ids)
        key=581000+2*i+rank
        first=short.generate(*inputs,key)
        second=long.generate(*inputs,key)
        small,big=short.generated,long.generated
        bits=small!=big[:,:512]
        first_diff=torch.where(bits.any(1),bits.int().argmax(1)+1,0).tolist()
        txt=[data.tokenizer.batch_decode(x,skip_special_tokens=True)
             for x in (small,big[:,:512],big)]
        ll,le,sl,se=[x.tolist() for x in (second.response,second.ended,first.response,first.ended)]
        for j,index in enumerate(ids):
            a,b,c=(boxed(col[j]) for col in txt)
            gold=data.labels[index]
            row=[index,a,sl[j],int(se[j]),b,c,ll[j],int(le[j]),first_diff[j],
                 int(b==gold),int(c==gold),int(a==gold)]
            assert len(row)==len(COLUMNS)
            rows.append(row)
    out=sorted(sum(gather_records(rows),[]))
    assert [z[0] for z in out]==list(range(1024))
    return out


def evaluate(rank,k,gate):
    import torch
    from .distributed import barrier
    from .long_run import load_lora
    from .models import Questions,load_model
    from .math_run import IntegerQuestions
    from .quality import Greedy
    q=IntegerQuestions(Questions().tokenizer,test=True)
    net=load_model(runtime.STUDENT,True)
    samplers=[Greedy(net,32,q.max_prompt,w,engine="fast") for w in CUTS["math"]]
    for a in samplers:
        a.capture()
    spec=runtime.digest(runtime.ROOT/PROTOCOL)
    gate.wait()
    with torch.no_grad():
        for part in range(4):
            i=p.launch_index(k,part)
            for m in p.route(i):
                src=read(p.path("math",i,m,"score"))
                out=name(i,m)
                if (runtime.ROOT/out).exists():
                    old=read(out)
                    assert old["spec"]==spec and old["complete"] and src["adapter"]==old["adapter"]
                    continue
                load_lora(net,src["adapter"])
                values=answers(rank,samplers,q)
                if rank:
                    runtime.save(out,dict(complete=True,idx=i,pair=p.PAIRS[k],spec=spec,task="math",
                         seed=p.SEEDS["math"][i],method=m,source=src["source"],adapter=src["adapter"],
                         metadata=runtime.manifest(),rows=values))
                    print("length",i,m,"same",sum(v[8]==0 for v in values),
                          "scores",sum(v[9] for v in values),sum(v[10] for v in values),flush=True)
                barrier()
    gate.wait()


def worker(idx,urls,devices,gate):
    k,rank=divmod(idx,2)
    runtime.select_pair(runtime.PAIRS[k])
    import torch
    import torch.distributed as dist
    pair=p.PAIRS[k]
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==runtime.PAIRS[k]
    assert torch.cuda.device_count()==2 and str(torch.cuda.get_device_properties(rank).uuid)==devices[pair][rank]
    if torch.cuda.mem_get_info()[0]<70*2**30:
        raise RuntimeError(f"GPU {pair[rank]} occupied")
    dist.init_process_group("nccl",init_method=urls[k],rank=rank,world_size=2,
                         timeout=timedelta(minutes=15),device_id=torch.device("cuda",rank))
    try:
        evaluate(rank,k,gate)
    finally:
        dist.destroy_process_group()


def launch():
    import torch.multiprocessing as mp
    assert read(PROTOCOL)==protocol()
    runtime.check_space()
    refs=[runtime.ROOT/f"answer-{uuid.uuid4().hex}" for _ in p.PAIRS]
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    gate=mp.get_context("spawn").Barrier(6,timeout=3900.)
    try:
        mp.spawn(worker,args=([x.as_uri() for x in refs],protocol()["physical"],gate),nprocs=6,join=True)
    finally:
        for f in refs:
            f.unlink(missing_ok=True)
