"""Matched-prefix runs use only one advancing baseline optimizer per seed."""
from . import runtime
from .online import Online, check_nested
from .measure import deviation
from .analysis import read
import torch


def draw_id(seed,i):
    # Different streams across ranks, steps, and dataset shuffles.
    return seed*100000 + 2*i


def timed_pairs(rank,engine,packing,seeds,blocks,names,file,scenario=None,builder=None,pilot=None):
    if names[0] != "full":
        raise ValueError("First arm must be full")
    if builder is not None:
        t=builder(rank,engine,packing,scenario)
    elif scenario is None:
        t = Online(rank,engine,packing)
    elif "joined" in scenario:
        from .engine_study import Joined
        torch.use_deterministic_algorithms(True)
        t=Joined(rank,engine,packing,scenario["joined"],scenario.get("options"))
    else:
        from .transfer import Transfer
        t = Transfer(rank,engine,packing,scenario)
    for j,name in enumerate(("full","exact_160")):
        t.update(name,t.data.heldout[j*32:(j+1)*32],1200+2*j)
    if pilot is not None:
        from .route import calibrate
        calibrate(t,pilot,file)
    rows = []
    prior = read(file) if (runtime.ROOT/file).exists() else []
    for seed in seeds:
        ss = [r for r in prior if r["seed"]==seed]
        if [r["group"] for r in ss]==list(range(blocks)):
            for b in ss:
                assert {r["variant"] for r in b["steps"]}==set(names)
                assert all(s["engine"]==engine and s["packing"]==packing for s in b["steps"])
            rows.extend(ss)
            continue
        t.reset(seed)
        indices = t.data.order(seed,(blocks+1)*32)
        initial, _ = t.update("full",indices[:32],draw_id(seed,0))
        lag = {name:initial["tokens"] for name in names}
        for i in range(blocks):
            k = (i+seeds.index(seed))%len(names)
            rotated = names[k:]+names[:k]
            prompt = indices[32*(i+1):32*(i+2)]
            draw = draw_id(seed,i+1)
            state = t.snapshot()
            payloads, grads, result = {}, {}, []
            for j,name in enumerate(rotated):
                if j:
                    t.restore(state)
                rec,payloads[name] = t.update(name,prompt,draw,lag[name])
                result.append(rec)
                grads[name] = torch.cat([p.grad.flatten() for p in t.params])
                lag[name] = rec["estimate"]
                if name=="full":
                    reference=t.snapshot()
            for name in names:
                check_nested(payloads[name],payloads["full"])
            t.restore(reference)
            t.verify_update(state)
            error={n:deviation(g,grads["full"]) for n,g in grads.items()}
            rows.append(dict(seed=seed,group=i,steps=result,prefix_match=True,
                             grad_vs_full=error))
            if rank==1:
                print(seed, i, [(r["variant"],r["tokens"],round(r["seconds"],3)) for r in result],flush=True)
                runtime.save(file,rows)
    if rank==1:
        metadata=runtime.manifest()
        if builder is not None:
            metadata.update(scenario=scenario)
            if hasattr(t,"spec"):
                metadata.update(inputs_scenario=t.spec())
        elif scenario is not None:
            metadata.update(scenario=t.spec())
        runtime.save(file.replace(".json","_environment.json"),metadata)
