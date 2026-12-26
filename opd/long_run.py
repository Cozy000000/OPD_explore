"""Independent, continuously updated students. The estimator is never used for validation."""
import random
import hashlib
import time

import torch
from safetensors.torch import save_file,load_file
from . import runtime
from .analysis import read
from .distributed import barrier
from .online import Online
from .online_run import draw_id
from .models import load_model,Questions,lora_parameters
from .quality import validation,Greedy,TestQuestions,greedy_test,TEST


PRIMARY = ("full","exact_160","fixed_160","iid_128","selfnorm_160")
SEEDS = (7,13,37)
EXTRA = ("power","transport","matched","lowvar","exact_128","lagged_160",
         "adaptive","guarded","adam_160","cone_160")
CONTROLLED_PREFIX="controlled-"


def checksum_state(t):
    """Outside step time. Hash the complete gradient, LoRA and Adam state."""
    h=hashlib.sha256()
    for p in t.params:
        m=t.optimizer.state[p]
        for v in (p.grad,p,m["step"],m["exp_avg"],m["exp_avg_sq"]):
            h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def save_lora(t,tag):
    runtime.check_space()
    filename=runtime.ROOT/"next"/"adapters"/f"{tag}.safetensors"
    filename.parent.mkdir(exist_ok=True,parents=True)
    tmp=filename.with_suffix(".tmp")
    parameters={k:p.detach().cpu().contiguous() for k,p in t.student.named_parameters()
                if p.requires_grad}
    if sum(x.nbytes for x in parameters.values()) +runtime.bytes_used() > runtime.LIMIT-1_000_000:
        raise RuntimeError("Adapter exceeds data budget")
    save_file(parameters,str(tmp))
    tmp.replace(filename)
    return dict(path=str(filename.relative_to(runtime.ROOT)),sha256=runtime.digest(filename),
                bytes=filename.stat().st_size)


@torch.no_grad()
def load_lora(student,rec):
    path=runtime.ROOT/rec["path"]
    if runtime.digest(path)!=rec["sha256"]:
        raise RuntimeError("Adapter checksum mismatch")
    tensors=load_file(str(path),device="cpu")
    names={k:v for k,v in student.named_parameters() if v.requires_grad}
    if set(tensors)!=set(names):
        raise RuntimeError("Unexpected adapter keys")
    for k,v in names.items():
        v.copy_(tensors[k])


def _run_arm(t,seed,arm,bank,order,steps,warmup,tag):
    file=f"next/train/{tag}.json"
    if (runtime.ROOT/file).exists():
        saved=read(file)
        if saved.get("complete"):
            assert (saved["seed"],saved["method"],saved["steps"],saved["warmup"])==(
                seed,arm,steps,warmup)
            assert saved["engine"]==t.engine and saved["packing"]==t.packing
            assert runtime.digest(runtime.ROOT/saved["adapter"]["path"])==saved["adapter"]["sha256"]
            return saved
    t.reset(seed)
    history = dict(seed=seed,method=arm,engine=t.engine,packing=t.packing,steps=steps,
                   deterministic=torch.are_deterministic_algorithms_enabled(),
                   warmup=warmup,evals=[],updates=[],complete=False)
    lag=None
    seconds=0.
    check_every=max(1,steps//4)
    for j in range(steps):
        mode="full" if j<warmup else arm
        rec,_=t.update(mode,order[32*j:32*(j+1)],draw_id(seed,j),lag)
        if history["deterministic"] and j<warmup:
            rec["state_sha256"]=checksum_state(t)
        lag=rec["estimate"]
        history["updates"].append(rec)
        seconds+=rec["seconds"]
        if (j+1)%check_every==0 or j+1==steps:
            t.check_replica()
            quality=validation(t,seed,bank)
            quality.update(step=j+1,train_seconds=seconds)
            history["evals"].append(quality)
            if t.rank==1:
                print(tag,"step",j+1,"time",round(seconds,2),"KL",round(quality["kl"],5),
                      "fixed",round(quality["fixed_kl"],5),"NLL",round(quality["answer_nll"],4),flush=True)
        if (j+1)%10==0 and t.rank==1:
            print(tag,j+1,"updates",sum(r["tokens"] for r in history["updates"]),
                  "tokens",round(seconds,2),"s",flush=True)
            runtime.save(file,history)
    if t.rank==1:
        history["adapter"]=save_lora(t,tag)
        history["complete"]=True
        runtime.save(file,history)
    barrier()
    return history


def longitudinal(rank,seeds,methods,steps=100,warmup=10,engine="fast",packing="packed",prefix="",
                 deterministic=False):
    torch.use_deterministic_algorithms(deterministic)
    t=Online(rank,engine,packing)
    for j,name in enumerate(("full","exact_160","iid_128")):
        t.update(name,t.data.heldout[j*32:(j+1)*32],15382+2*j,4400)
    for seed in seeds:
        order=t.data.order(seed,steps*32)
        t.reset(seed)
        bank=[]
        initial=validation(t,seed,bank,make_bank=True)
        if rank==1:
            print("initial",seed,initial,flush=True)
            runtime.save(f"next/{prefix}initial-{seed}.json",initial)
        arms=list(methods)
        random.Random(seed+20261224).shuffle(arms)
        for arm in arms:
            tag=f"{prefix}{arm}-{seed}"
            _run_arm(t,seed,arm,bank,order,steps,warmup,tag)
    if rank==1:
        runtime.save(f"next/{prefix}train_environment_{methods[0]}.json",runtime.manifest())


def controlled(rank,seeds,methods):
    longitudinal(rank,seeds,methods,prefix=CONTROLLED_PREFIX,deterministic=True)


def verify_warmup(methods,seed,prefix):
    """Demand bitwise-identical prompts, responses and reference optimizer inputs."""
    def signature(arm):
        r=read(f"next/train/{prefix}{arm}-{seed}.json")
        assert r["complete"] and r["deterministic"]
        return [(x["state_sha256"],x["kl"],x["tokens"],tuple(g["ids_sha256"] for g in x["gpus"]))
                for x in r["updates"][:r["warmup"]]]
    ref=signature("full")
    assert len(ref)==10
    for m in methods:
        if signature(m)!=ref:
            raise AssertionError(f"Non-identical preliminary full steps for {prefix}{m}-{seed}")


def evaluate_adapters(rank,tags,engine="fast",limit=256):
    student=load_model(runtime.STUDENT,True)
    data=TestQuestions(Questions().tokenizer)
    s=Greedy(student,32,data.max_prompt,limit=limit,engine=engine)
    s.capture()
    empty=[p.detach().clone() for p in lora_parameters(student)]
    for tag in tags:
        out=f"next/test/{tag}-{limit}.json"
        rec=None if tag=="initial" else read(f"next/train/{tag}.json")["adapter"]
        if (runtime.ROOT/out).is_file():
            existing=read(out)
            if (existing["adapter"]==rec and existing["source"]==runtime.digest(TEST)
                and existing["n"]==len(data.labels) and existing["engine"]==engine):
                continue
        if rec:
            load_lora(student,rec)
        else:
            with torch.no_grad():
                for p,x in zip(lora_parameters(student),empty):
                    p.copy_(x)
        start=time.perf_counter()
        result=greedy_test(rank,s,data)
        result.update(tag=tag,adapter=rec,limit=limit,engine=engine,
                      source=runtime.digest(TEST),eval_seconds=time.perf_counter()-start)
        if rank==1:
            print(tag,result["correct"],result["accuracy"],result["strict_eos"],
                  result["truncated"],flush=True)
            runtime.save(out,result)
        barrier()
