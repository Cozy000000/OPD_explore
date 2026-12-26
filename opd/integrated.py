"""Integrate the stopping coin at fixed model checkpoints for workload transfer.

Each branch is generated and timed in its own right. Report separately from
the realized-coin trials. Integration removes one source of sampling noise.
"""
import itertools
from statistics import mean

import torch

from . import runtime
from .analysis import read,resamples
from .online_stats import gains,serialize_records
from .online_run import draw_id
from .transfer import Transfer
from .online import check_nested
from .measure import deviation

SCENARIOS={
    "live":("flash",{}),
    "longer":("fast",dict(limit=512)),
    "code":("fast",dict(data="mbpp")),
    "large_teacher":("fast",dict(teacher="Qwen3-14B")),
    "large_student":("original",dict(student="Qwen3-4B-Instruct-2507"))
}
SEEDS=(821,823,827,829,839,853)
BLOCKS=6


def run(rank,label):
    torch.use_deterministic_algorithms(True)
    engine,config=SCENARIOS[label]
    path=f"next/integral/{label}.json"
    t=Transfer(rank,engine,"packed",config)
    rows=[]
    prior=read(path) if (runtime.ROOT/path).exists() else []
    orders=list(itertools.permutations(("full","short","long")))
    for j,name in enumerate(("full","exact_160")):
        t.update(name,t.data.heldout[j*32:j*32+32],22100+2*j)
    for sid,seed in enumerate(SEEDS):
        old=[r for r in prior if r["seed"]==seed]
        if [r["block"] for r in old]==list(range(BLOCKS)):
            rows+=old
            continue
        t.reset(seed)
        inputs=t.data.order(seed,(BLOCKS+1)*32)
        t.update("full",inputs[:32],draw_id(seed,0))
        for j in range(BLOCKS):
            draw=draw_id(seed,j+1)
            prompt=inputs[(j+1)*32:(j+2)*32]
            before=t.snapshot()
            packets,grad,rec={},{},{}
            order=orders[(j+sid)%len(orders)]
            for i,k in enumerate(order):
                if i:
                    t.restore(before)
                variant="full" if k=="full" else "exact_160"
                r,ids=t.update(variant,prompt,draw,u=0. if k=="short" else 1.-1.e-12)
                rec[k],packets[k]=r,ids
                grad[k]=torch.cat([x.grad.flatten() for x in t.params])
                if k=="full":
                    after=t.snapshot()
            f=rec["short"]["visits"][0]["cdf"]
            assert f==rec["long"]["visits"][0]["cdf"]
            check_nested(packets["short"],packets["full"])
            assert torch.equal(packets["long"],packets["full"])
            ref=grad["full"]
            cond=f*grad["short"].double()+(1-f)*grad["long"].double()
            delta=deviation(cond,ref)
            mse=float((f*(grad["short"]-ref).square().sum()+
                       (1-f)*(grad["long"]-ref).square().sum())/ref.square().sum())
            t.restore(after)
            t.verify_update(before)
            rows.append(dict(label=label,seed=seed,block=j,order=order,prob=f,records=rec,
                             integrated=delta,relative_mse=mse,prefix=True,
                             kl_error=abs(f*rec["short"]["kl"]+(1-f)*rec["long"]["kl"]-rec["full"]["kl"])))
            if rank==1:
                print(label,seed,j,round(f,4),round(delta["rel_l2"],6),flush=True)
                runtime.save(path,rows)
    if rank==1:
        runtime.save(f"next/integral/{label}_environment.json",dict(**runtime.manifest(),scenario=t.spec()))


def summary(rows):
    assert len(rows)==len(SEEDS)*BLOCKS
    ref=[]
    alt=[]
    for r in rows:
        f=r["prob"]
        x=r["records"]
        assert r["prefix"] and x["long"]["tokens"]==x["full"]["tokens"]
        assert x["short"]["tokens"]<=x["full"]["tokens"]
        assert f==x["short"]["visits"][0]["cdf"]==x["long"]["visits"][0]["cdf"]
        for k in ("short","long"):
            assert abs(x[k]["mass"]-1.)<1.e-5
            assert max(g["max_weight"] for g in x[k]["gpus"])*x["full"]["tokens"]<=4.00001
        ref.append([x["full"][k] for k in ("tokens","seconds")])
        alt.append([f*x["short"][k]+(1.-f)*x["long"][k] for k in ("tokens","seconds")])
    result=gains(ref,alt,resamples([r["seed"] for r in rows]))
    result.update(n=len(rows),seeds=len(SEEDS),mean_stop=mean(r["prob"] for r in rows),
                  expected_tokens=sum(t[0] for t in alt),
                  max_rel=max(r["integrated"]["rel_l2"] for r in rows),
                  mean_rel=mean(r["integrated"]["rel_l2"] for r in rows),
                  min_cos=min(r["integrated"]["cosine"] for r in rows),
                  mse=mean(r["relative_mse"] for r in rows),kl_error=max(r["kl_error"] for r in rows))
    result.pop("tokens")
    return serialize_records(result)
