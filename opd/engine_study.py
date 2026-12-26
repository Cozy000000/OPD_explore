"""Hardware controls on full-length trajectories with no truncation or gradient changes."""
import statistics

import torch
from . import runtime
from .analysis import read
from .online import Online
from .online_run import draw_id
from .fast_decode import FastSampler
from .trim import TrimSampler
from .long_run import checksum_state,SEEDS
from .quality import validation
from .distributed import barrier


def best_width():
    # Validation only, independent of truncation comparisons and answer scores.
    data=runtime.ROOT/"next/join_probe.json"
    if data.is_file():
        rows=read(data)
        if (all(x["mismatch"]==0 and x["same"] for x in rows) and
            statistics.median(x["candidate_s"]/x["baseline_s"] for x in rows)<1.):
            return rows[0]["width"]
    return 4096


class Joined(Online):
    def __init__(self,rank,engine,packing,width,options=None):
        super().__init__(rank,engine,packing)
        self.joined=width
        self.options=options or {}
        if width!=4096 or self.options:
            self.sampler=FastSampler(self.student,16,self.data.max_prompt,
                                     engine=engine,join_width=width,**self.options)
            self.sampler.capture()

    def spec(self):
        return dict(engine=self.engine,packing=self.packing,join_width=self.joined,
                    options=self.options)


def run_strict(rank,mode,engine,tile,width,options=None):
    """Follow both optimizers through 100 updates. Reject the first unequal state."""
    torch.use_deterministic_algorithms(True)
    t=Online(rank,engine,"packed")
    a=t.sampler
    b=(TrimSampler(t.student,16,t.data.max_prompt,tile=tile,join_width=width)
       if tile else FastSampler(t.student,16,t.data.max_prompt,engine=engine,join_width=width,
                                **(options or {})))
    b.capture()
    for j,g in enumerate((a,b)):
        t.update("full",t.data.heldout[j*32:j*32+32],33408+2*j,graph=g)
    for seed in SEEDS:
        path=f"next/strict/{mode}-{seed}.json"
        if (runtime.ROOT/path).is_file():
            prior=read(path)
            if prior["complete"]:
                assert prior["tile"]==tile and prior["width"]==width and prior["engine"]==engine
                assert prior.get("options",{})==(options or {})
                continue
        t.reset(seed)
        prompts=t.data.order(seed,3200)
        bank=[]
        start=validation(t,seed,bank,make_bank=True)
        rec=dict(engine=engine,mode=mode,seed=seed,tile=tile,width=width,complete=False,
                 options=options or {},
                 initial=start,steps=[],evals=[])
        for j in range(100):
            pair={}
            state=t.snapshot()
            first="base" if (seed+j)%2==0 else "candidate"
            for i,k in enumerate([first,"base" if first=="candidate" else "candidate"]):
                if i:
                    t.restore(state)
                r,tr=t.update("full",prompts[32*j:32*j+32],draw_id(seed,j),graph=a if k=="base" else b)
                pair[k]=dict(seconds=r["seconds"],tokens=r["tokens"],rollout_ms=max(
                    g["ms"]["rollout"] for g in r["gpus"]),kl=r["kl"],state=checksum_state(t),
                    ids=[g["ids_sha256"] for g in r["gpus"]],peak=max(g["peak_mib"] for g in r["gpus"]))
            valid=all(pair["base"][k]==pair["candidate"][k] for k in ("tokens","kl","state","ids"))
            rec["steps"].append(dict(j=j,first=first,match=valid,**pair))
            if not valid:
                if rank==1:
                    runtime.save(path,rec)
                raise AssertionError(f"Trajectory, loss or state differs at {seed} {j}")
            if (j+1)%25==0:
                t.check_replica()
                q=validation(t,seed,bank)
                q["updates"]=j+1
                rec["evals"].append(q)
                if rank==1:
                    print(mode,seed,j+1,q["kl"],flush=True)
                    runtime.save(path,rec)
        rec["complete"]=True
        if rank==1:
            runtime.save(path,rec)
        barrier()
    if rank==1:
        runtime.save(f"next/strict/{mode}_environment.json",runtime.manifest())
