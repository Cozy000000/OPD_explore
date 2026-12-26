"""Compare full and shortened updates within each of two online rollout engines."""
from types import SimpleNamespace
import random

import torch

from . import runtime,service
from .analysis import read
from .online import check_nested
from .online_run import draw_id
from .unit_trial import dataset
from .measure import deviation
from .distributed import barrier,gather_records
from .models import Trajectory

ROOT=runtime.ROOT/"next"
SEEDS=(4327,4337,4339,4349,4357,4363,4373,4391,4397,4409,4421,4423)
TASKS=("gsm","math")
ENGINES=("vllm","compact")
METHODS=("full","l2","positive")
LABELS=tuple(k+"-"+v for k in ENGINES for v in METHODS)
BLOCKS=6


def order(j):
    return [LABELS[(j+i)%BLOCKS] for i in (0,1,-1,2,-2,3)]


def coins(seed):
    gen=random.Random(f"service-{seed}")
    values=[(j+gen.random())/BLOCKS for j in range(BLOCKS)]
    gen.shuffle(values)
    return values


def protocol():
    return dict(tasks=list(TASKS),seeds=list(SEEDS),blocks=6,orders=[order(i) for i in range(6)],
        engines=list(ENGINES),methods=list(METHODS),config=service.OPTIONS,peft=service.PEFT,stop=service.EOS,
        vllm=service.packages(),decoder=read("next/challenge_selection.json")["options"],
        baseline="real generation, live removable LoRA with per-call PEFT serialization on the data drive",
        primary="within vLLM, projected vs full change in supervised positions per training second",
        tests="two-sided exact sign across 12 seed aggregates, Holm across the two tasks, omit ties",
        bootstrap="20000 paired whole-seed draws. Pass speed gate at >=5 percent gain and lower endpoint",
        design="six arms in balanced order at each restored start. Advance one full vLLM update only",
        controls="use same prompt IDs, starting adapter and model state across engines. Different samplers and arithmetic",
        other="six-stop within vLLM and both methods within compact are descriptive",
        restrictions="synchronous batch 16 on each GPU, no continuous admission of new requests or prefix caching",
        sampling="temperature one, full vocabulary with request-local seeds in vLLM. One shared cutoff draw per state",
        checks="change adapter, restore and rerun. Check exact nested token IDs and EOS within engines only",
        schedules="one stop variate per stratum of six, randomly permuted over states per seed",
        objective="training teacher and student Forwards and full-vocabulary KL use the same packed training stack",
        scope="exploratory engine transfer after original five speed trials, no quality claim",
        previous=runtime.digest(ROOT/"positive_protocol.json"))


@torch.no_grad()
def control(t,bridge):
    t.reset(5401)
    batch=t.local_batch_inputs(t.data.heldout[:32])
    def probe(n):
        p=SimpleNamespace(target=n,cuts=(n,))
        return bridge.generate(*batch,154101+t.rank,frontier=p).pack()
    saved=t.snapshot()
    a=probe(32)
    for layer in t.student.model.layers:
        for key in service.PEFT["target_modules"]:
            getattr(layer.self_attn,key).b.normal_(0.,.03)
    b=probe(32)
    t.restore(saved)
    c=probe(48)
    check_nested(a,c)
    assert not torch.equal(a,b)
    return dict(response_change=True,nested=True,engine=bridge.info)


def compare_prefix(left,right,limit):
    """Explain a prefix or EOS violation without publishing response text."""
    x,y=Trajectory.unpack(left),Trajectory.unpack(right)
    expected=y.response.clamp_max(limit)
    failures=[]
    for i,(m,n) in enumerate(zip(x.response.tolist(),expected.tolist())):
        active=int(x.prompt[i])+min(m,n)
        different=(x.ids[i,:active]!=y.ids[i,:active]).nonzero().flatten()
        ended=bool(y.ended[i] and y.response[i]<=limit)
        if different.numel() or m!=n or bool(x.ended[i])!=ended or x.prompt[i]!=y.prompt[i]:
            failures.append(dict(index=i,received=m,expected=n,ended=bool(x.ended[i]),expected_eos=ended,
                    first=int(different[0])-int(x.prompt[i])+1 if different.numel() else None,
                    token_mismatches=int(different.numel())))
    return failures


def followup():
    return dict(original=runtime.digest(ROOT/"service_protocol.json"),
        observed="GSM seed 4337, zero-based state 4. On rank 1, row 3 diverged at position 98 in both short calls.",
        status="Original exact-prefix requirement failed. Preserve this failure, record every mismatch and keep every assigned state.",
        reproduction="Repeat both entire tasks from the first seed using the unchanged original engine, timing, sampling, order and estimands.",
        timing="Unconditional within-engine throughput. Separate the numerical prefix criterion from speed. Never remove divergent observations.",
        comparison="Report differing response pairs by engine, method, and task. Keep the local decoder strict and track EOS differences.",
        diagnostic="Replay the first divergent case using the same active adapter, with repeated full and short requests after the timing panel.")


def run(rank,task):
    torch.use_deterministic_algorithms(True)
    spec=read("next/service_protocol.json")
    assert spec==protocol()
    path="next/service_"+task+".json"
    configs=path[:-5]+"_environment.json"
    base=read(path) if (runtime.ROOT/path).is_file() else []
    if len(base)==len(SEEDS)*BLOCKS and (runtime.ROOT/configs).is_file():
        return
    t=dataset(rank,task=="math")
    if rank==1 and base and not (ROOT/f"service_{task}_interrupted.json").is_file():
        runtime.save(f"next/service_{task}_interrupted.json",base)
    assert read("next/service_followup.json")==followup()
    if any("comparison" not in item for item in base):
        base=[]
    v=service.Service(t)
    results=[]
    context={}
    def compute(label,seed,batch,u):
        context.update(label=label,draw=seed,coin=u)
        backend,method=label.split("-")
        rec,payload=t.update(method,batch,seed,u=u,graph=v if backend=="vllm" else None)
        rec["engine"]=backend
        if backend=="vllm":
            rec["serving"]=gather_records(dict(**v.last,sha256=runtime.digest(v.file),
                                        nbytes=v.file.stat().st_size))
            assert len({q["sha256"] for q in rec["serving"]})==1
        return rec,payload
    try:
        metadata=gather_records(control(t,v))
        for j,label in enumerate(LABELS):
            ix=(j%4)*32
            compute(label,71520+2*j,t.data.heldout[ix:ix+32],.71)
        for i,s in enumerate(SEEDS):
            prior=[r for r in base if r["seed"]==s]
            if [r["group"] for r in prior]==list(range(BLOCKS)):
                results.extend(prior)
                continue
            t.reset(s)
            ids=t.data.order(s,(BLOCKS+1)*32)
            compute("vllm-full",draw_id(s,0),ids[:32],.42)
            for j,u in enumerate(coins(s)):
                before=t.snapshot()
                pairs={}
                packets={}
                grads={}
                for n,label in enumerate(order(i+j)):
                    if n:
                        t.restore(before)
                    pairs[label],packets[label]=compute(label,draw_id(s,j+1),ids[(j+1)*32:(j+2)*32],u)
                    grads[label]=torch.cat([p.grad.flatten() for p in t.params])
                    if label=="vllm-full":
                        after=t.snapshot()
                errors={}
                local={}
                for name in LABELS:
                    full=name.split("-")[0]+"-full"
                    if name!=full:
                        local[name]=compare_prefix(packets[name],packets[full],
                                                   pairs[name]["scheduled_cut"] or 256)
                        errors[name]=deviation(grads[name],grads[full])
                comparisons=gather_records(local)
                nested=not any(any(r.values()) for r in comparisons)
                if any(failures for row in comparisons for name,failures in row.items()
                       if name.startswith("compact-")):
                    raise ValueError(f"Local sampler mismatch in {task} {s}/{j}: {comparisons}")
                for name in LABELS:
                    if not local.get(name):
                        check_nested(packets[name],packets[name.split("-")[0]+"-full"])
                t.restore(after)
                t.verify_update(before)
                results.append(dict(seed=s,group=j,u=u,order=order(i+j),steps=pairs,
                                nested=nested,comparison=comparisons,grad=errors))
                if rank==1:
                    print(task,s,j,[round(pairs[l]["seconds"],3) for l in LABELS],flush=True)
                    runtime.save(path,results)
            barrier()
    except BaseException:
        import traceback
        trace=traceback.format_exc()
        print(task,rank,context,trace,flush=True)
        runtime.save(f"next/service_{task}_exception_{rank}.json",dict(context=context,trace=trace[-4000:]))
        v.close(False)
        raise
    v.close()
    if rank==1:
        runtime.save(configs,dict(**runtime.manifest(),spec=spec,task=task,control=metadata,followup=followup()))
