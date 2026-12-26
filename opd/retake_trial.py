"""Independent fits of four-microbatch reverse-KL OPD, global token counts per microbatch."""
import time
import torch
import torch.distributed as dist

from . import runtime,retake_plan as p
from .analysis import read
from .deployment import prepare
from .distributed import average_gradients,barrier,gather_records
from .long_run import checksum_state,save_lora,load_lora
from .models import Questions,load_model
from .math_run import IntegerQuestions,score
from .online import Frontier,prompt_hash
from .online_run import draw_id
from .quality import validation,greedy_test,Greedy,TestQuestions,TEST
from .rollout_pilot import per_token,position
from .training import Stopwatch


def update(t,ids,seed,j,arm,forced=None):
    t.optimizer.zero_grad(set_to_none=True)
    barrier()
    torch.cuda.reset_peak_memory_stats()
    raw=[]
    clock=Stopwatch()
    uu=p.choices(seed,j,arm) if forced is None else forced
    for b,u in enumerate(uu):
        draw=draw_id(seed,4*j+b)
        front=Frontier("full" if arm=="full" else "l2",draw,t.rank,u=u)
        if arm=="full":
            assert not front.cuts
            front.target=front.limit
        packet=t.sampler.generate(*t.local_batch_inputs(ids[b]),draw+t.rank,
                                  frontier=front if front.cuts else None).pack()
        clock.mark("rollout")
        tr,x,y=t.train_forward(packet,clock)
        n=torch.tensor(len(x),device=x.device,dtype=torch.long)
        dist.all_reduce(n)
        wt,_=front.weights(position(tr),n)
        loss,dx=per_token(x,y,t.ws,t.wt)
        x.backward((dx*wt[:,None]).to(x.dtype))
        raw.append((draw,front.target,n,tr,packet,wt.detach(),loss.detach()))
        del x,y,dx,wt,loss
    for par in t.params:
        par.grad.div_(p.COUNT)
    average_gradients(t.params)
    clock.mark("allreduce")
    t.optimizer.step()
    clock.mark("optimizer")
    local=clock.close()
    local["state"]=checksum_state(t)
    local["detail"]=[dict(draw=draw,cut=cut,n=int(n),tokens=int(tr.response.sum()),
                          rounds=int(tr.response.max()),truncated=int((~tr.ended).sum()),
                          hash=prompt_hash(pack),mass=float(wt.double().sum()),
                          smallest=float(wt.min()),kl=float(wt.double()@loss.double()))
                     for draw,cut,n,tr,pack,wt,loss in raw]
    sides=gather_records(local)
    assert sides[0]["state"]==sides[1]["state"]
    micro=[]
    for a,b in zip(sides[0]["detail"],sides[1]["detail"]):
        assert a["draw"]==b["draw"] and a["cut"]==b["cut"]
        assert a["n"]==b["n"]==a["tokens"]+b["tokens"]
        assert min(a["smallest"],b["smallest"])>=0
        mass=a["mass"]+b["mass"]
        kl=a["kl"]+b["kl"]
        assert abs(mass-1)<1.e-6 and 0<kl<1.e4
        micro.append(dict(draw=a["draw"],cut=a["cut"],tokens=a["n"],truncated=a["truncated"]+b["truncated"],
                        ids=[a["hash"],b["hash"]],max_length=max(a["rounds"],b["rounds"]),
                        kl=kl,mass=mass))
    assert len(micro)==p.COUNT and [m["cut"] for m in micro]==p.cuts(uu)
    seconds=[z["wall"]/1000 for z in sides]
    norm=float(torch.cat([par.grad.flatten() for par in t.params]).norm())
    assert 0<norm<1.e6
    return dict(step=j+1,state=local["state"],seconds=max(seconds),wall=seconds,norm=norm,
                peak_mib=max(z["peak_mib"] for z in sides),ids=p.signature(ids),micro=micro)


def control(t,seed,full=False):
    """Reduce four independent reference gradients separately, then take their mean."""
    from . import strata
    us=p.choices(seed,0,"full") if full else [sum(strata.MASS[:i])+.5*a for i,a in enumerate(strata.MASS)]
    ids=[t.data.heldout[b*32:(b+1)*32] for b in range(4)]
    def grad():
        return torch.cat([par.grad.flatten() for par in t.params]).double()
    refs=[]
    hashes=[]
    for b,u in enumerate(us):
        t.reset(seed)
        a,_=t.update("full" if full else "l2",ids[b],draw_id(seed,b),u=u)
        refs.append(grad())
        hashes.append([z["ids_sha256"] for z in a["gpus"]])
    t.reset(seed)
    outcome=update(t,ids,seed,0,"full" if full else "independent",us)
    assert hashes==[z["ids"] for z in outcome["micro"]]
    ref=torch.stack(refs).mean(0)
    err=float((ref-grad()).norm()/ref.norm())
    assert err<1.e-5
    return dict(seed=seed,relative=err,check=outcome)


def completed(name,spec):
    if not (runtime.ROOT/name).is_file():
        return False
    d=read(name)
    assert d["spec"]==spec and d["complete"]
    assert runtime.digest(runtime.ROOT/d["adapter"]["path"])==d["adapter"]["sha256"]
    return True


def train(rank,k,task,part,gate):
    spec=runtime.digest(runtime.ROOT/p.PROTO)
    idx=3*part+k
    seed=p.SEEDS[task][idx]
    t,_=prepare(rank,task,"ordered")
    assert all(par.dtype==torch.float32 for par in t.params)
    probe=control(t,11201+idx+12*p.TASKS.index(task))
    probe_full=control(t,11251+idx+12*p.TASKS.index(task),full=True)
    ids=p.prompts(t.data,seed)
    t.reset(seed)
    bank=[]
    initial=validation(t,seed,bank,make_bank=True)
    initial_sha=gather_records([prompt_hash(x[0]) for x in bank])
    gate.wait()
    for arm in p.order(idx):
        name=p.path(task,idx,arm)
        if completed(name,spec):
            continue
        tag=p.tag(task,idx,arm)
        t.reset(seed)
        rows=[]
        barrier()
        start=time.monotonic_ns()
        for j in range(p.STEPS):
            rows.append(update(t,ids[j],seed,j,arm))
            if rank and (j+1)%25==0:
                print(tag,j+1,round(sum(z["seconds"] for z in rows),2),flush=True)
        finish=time.monotonic_ns()
        t.check_replica()
        score=validation(t,seed,bank)
        if rank:
            out=dict(spec=spec,seed=seed,task=task,idx=idx,method=arm,pair=p.PAIRS[k],complete=True,
                     order=list(p.order(idx)),updates=rows,initial_sha=initial_sha,
                     start_ns=start,finish_ns=finish,adapter=save_lora(t,tag),
                     checks=probe,full_checks=probe_full,initial=initial,final=score,metadata=runtime.manifest())
            runtime.save(name,out)
            print(tag,score["fixed_kl"],score["answer_nll"],flush=True)
        barrier()
    gate.wait()


@torch.no_grad()
def examine(rank,k,task,gate):
    spec=runtime.digest(runtime.ROOT/p.PROTO)
    q=Questions()
    data=TestQuestions(q.tokenizer) if task=="gsm" else IntegerQuestions(q.tokenizer,test=True)
    source=runtime.digest(TEST) if task=="gsm" else read("next/math_protocol.json")["splits"]["test"]["digest"]
    model=load_model(runtime.STUDENT,True)
    sampler=Greedy(model,32,data.max_prompt,512,engine="fast")
    sampler.capture()
    gate.wait()
    for part in range(4):
        idx=3*part+k
        for arm in p.order(idx):
            path=p.path(task,idx,arm,"score")
            if completed(path,spec):
                continue
            fit=read(p.path(task,idx,arm))
            assert fit["complete"] and fit["spec"]==spec
            load_lora(model,fit["adapter"])
            out=greedy_test(rank,sampler,data) if task=="gsm" else score(rank,sampler,data)
            if rank:
                out.update(adapter=fit["adapter"],idx=idx,task=task,method=arm,seed=fit["seed"],
                           complete=True,source=source,spec=spec,pair=p.PAIRS[k],limit=512,
                           metadata=runtime.manifest())
                runtime.save(path,out)
                print(p.tag(task,idx,arm),out["correct"],flush=True)
            barrier()
    gate.wait()
