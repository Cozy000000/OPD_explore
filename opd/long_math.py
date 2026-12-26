"""Independent training after the within-task speed reversal at a 1024-token cap."""
from itertools import permutations
import time
import torch
import torch.distributed as dist

from . import runtime,rescale
from .analysis import read
from .distributed import barrier,gather_records
from .fast_decode import FastSampler
from .long_run import save_lora,load_lora,checksum_state
from .math_run import IntegerQuestions
from .math_tasks import boxed,last_number
from .models import load_model,Questions,Trajectory
from .online import Online,prompt_hash
from .online_run import draw_id
from .ordered_decode import options
from .packed import compact,packed_hidden
from .quality import validation,Greedy
from .reference_study import TeacherGreedy
from .rollout_pilot import per_token,position

ROOT=runtime.ROOT/"next"
PROTO="next/longmath_protocol.json"
SEEDS=(6101,6113,6131,6151,6163,6173,6197,6211,6221,6247,6257,6271)
METHODS=("full","unitmean","l2")
ORDERS=list(permutations(METHODS))
HORIZON=1024
LATE=640
CHECK=60
BUDGET=450.
WARM=4
PREFIX="math-long-"


def design():
    return dict(seeds=list(SEEDS),arms=list(METHODS),orders=[list(k) for k in ORDERS]*2,
        limit=HORIZON,tail_starts=LATE+1,budget=BUDGET,warmup=WARM,check=CHECK,
        law=[list(x) for x in rescale.law(HORIZON)],decoder=options(),
        decision="Selected after observing MATH speed reversal in the rescale study. Exploratory on reused questions. New seeds.",
        training="Full, uniform observed-token mean or projected weights. Four shared initial full updates counted. Independent model evolution.",
        schedule="All six arm orders twice. Same questions, initial state and draw stream including the cutoff uniforms. One horizon per global batch.",
        clock="Last update within 450 training seconds, sum of per-update max across ranks. Exclude checks, setup, evaluation, storage and first over-budget step.",
        primary=["fixed validation reverse KL on positions 641..1024 at step 60: l2 minus unitmean",
                 "fixed validation reverse KL on all positions at final budget: l2 minus full"],
        tests="Two paired two-sided sign tests over training seeds excluding ties, one Holm family. Additional joint sensitivity over 22 tests.",
        secondary="Fixed early and late KL, fresh KL, reference NLL, throughput, boxed integer accuracy at 1024, prefix at 512 and 256 and EOS-sensitive accuracy. No checkpoint selection.",
        intervals="20000 whole seed bootstrap draws, 10000 paired seed and problem draws for accuracy",
        scope="Reused local MATH integer holdout only. Different horizon and active policy from the 256-token budget trials.",
        sources={k:runtime.digest(ROOT/(k+".json")) for k in
                 ("rescale_summary","rescale_protocol","deployment_protocol","math_protocol")})


def name(method,seed):
    return PREFIX+method+"-"+str(seed)


def train_path(method,seed):
    return "next/train/"+name(method,seed)+".json"


def eval_path(tag):
    return "next/math/"+tag+"-1024.json"


def initial_path(seed):
    return "next/longmath_initial_"+str(seed)+".json"


class Policy(rescale.Scheduled):
    def __init__(self,name,seed,rank,previous,limit,u):
        assert name in METHODS and limit==HORIZON
        super().__init__("l2" if name=="unitmean" else name,seed,rank,previous,limit,u)
        self.name=self.kind=name

    def weights(self,pos,n):
        if self.kind=="unitmean":
            return torch.ones_like(pos,dtype=torch.float32)/n,n.float()
        return super().weights(pos,n)


@torch.no_grad()
def fixed(t,bank):
    """Always average on initial histories, keeping the exact common position subset."""
    sums=torch.zeros(4,device="cuda",dtype=torch.float64)
    for packed,teacher in bank:
        tr=Trajectory.unpack(packed)
        student=packed_hidden(t.student,compact(tr),True)
        loss,_=per_token(student,teacher,t.ws,t.wt)
        tail=position(tr)>=LATE
        sums[0]+=loss.double().sum()
        sums[1]+=len(loss)
        sums[2]+=loss[tail].double().sum()
        sums[3]+=tail.sum()
    dist.all_reduce(sums)
    total,n,late,m=sums.tolist()
    assert 0<m<n
    return dict(fixed_tokens=int(n),tail_tokens=int(m),tail_kl=late/m,early_kl=(total-late)/(n-m),
                fixed_kl=total/n)


def validation_metrics(t,seed,bank,initial=False):
    info=validation(t,seed,bank,make_bank=initial)
    check=fixed(t,bank)
    assert check["fixed_tokens"]==info["fixed_tokens"]
    assert abs(check["fixed_kl"]-info["fixed_kl"])<2e-5
    # The shared validation helper uses a 160-token split for the shorter study.
    # Here replace both late statistics and the full value with FP64 accumulation.
    info.update(check)
    return info


def arm(t,seed,key,bank,questions,prior):
    path=train_path(key,seed)
    if (runtime.ROOT/path).exists():
        r=read(path)
        if r["complete"]:
            verify_run(r,seed,key,prior)
            return
    t.reset(seed)
    r=dict(task="math",method=key,spec=design(),engine=t.engine,packing=t.packing,
           seed=seed,bank=prior["bank"],budget=BUDGET,steps=0,warmup=WARM,updates=[],evals=[],
           deterministic=torch.are_deterministic_algorithms_enabled(),complete=False)
    dt=0.
    for i in range(len(questions)//32):
        mode="full" if i<WARM else key
        before=[p.detach().clone() for p in t.params] if BUDGET-dt<25. else None
        x,_=t.update(mode,questions[i*32:(i+1)*32],draw_id(seed,i),frontier_type=Policy)
        if i<WARM:
            x["state_sha256"]=checksum_state(t)
        if dt+x["seconds"]>BUDGET:
            assert before is not None
            with torch.no_grad():
                for p,s in zip(t.params,before):
                    p.copy_(s)
            r["lookahead"]=x
            break
        dt+=x["seconds"]
        r["updates"].append(x)
        r["steps"]=i+1
        if i+1==CHECK:
            anchor=fixed(t,bank)
            anchor.update(step=CHECK,train_seconds=dt)
            r["evals"].append(anchor)
        if t.rank==1 and (i+1)%20==0:
            print(name(key,seed),i+1,round(dt,2),flush=True)
            runtime.save(path,r)
    else:
        raise RuntimeError("Reached the end of the preassigned prompt stream")
    t.check_replica()
    final=validation_metrics(t,seed,bank)
    final.update(step=r["steps"],train_seconds=dt)
    r["evals"].append(final)
    if t.rank==1:
        r["adapter"]=save_lora(t,name(key,seed))
        r["complete"]=True
        verify_run(r,seed,key,prior)
        runtime.save(path,r)
        print(name(key,seed),r["steps"],dt,final["fixed_kl"],final["tail_kl"],flush=True)
    barrier()


def train(rank,part):
    assert read(PROTO)==design()
    torch.use_deterministic_algorithms(True)
    t=Online(rank,"original","packed")
    t.data=IntegerQuestions(t.data.tokenizer)
    t.engine="flash"
    t.sampler=FastSampler(t.student,16,t.data.max_prompt,limit=HORIZON,engine="flash",**options())
    t.sampler.capture()
    t.max_len=t.sampler.max_len
    for j,key in enumerate(METHODS):
        t.update(key,t.data.heldout[j*32:(j+1)*32],78420+2*j,u=.615,frontier_type=Policy)
    for seed in SEEDS[part*2:part*2+2]:
        t.reset(seed)
        bank=[]
        prior=validation_metrics(t,seed,bank,True)
        prior["bank"]=gather_records([prompt_hash(x) for x,_ in bank])
        path=initial_path(seed)
        if (runtime.ROOT/path).is_file():
            assert prior==read(path)
        elif rank==1:
            runtime.save(path,prior)
        barrier()
        prompts=t.data.order(seed,32*360)
        for k in ORDERS[SEEDS.index(seed)%6]:
            arm(t,seed,k,bank,prompts,prior)
        verify(seed)
        barrier()
    if rank==1:
        runtime.save(f"next/longmath_{part}_environment.json",dict(**runtime.manifest(),part=part,spec=design()))


def verify_run(r,s,k,prior):
    assert r["seed"]==s and r["spec"]==design() and r["method"]==k
    assert r["complete"] and r["bank"]==prior["bank"] and r["deterministic"]
    assert r["budget"]==BUDGET and r["steps"]==len(r["updates"])>=CHECK
    assert len(r["evals"])==2 and r["engine"]=="flash" and r["packing"]=="packed"
    for j,x in enumerate([*r["updates"],r["lookahead"]]):
        mode="full" if j<WARM else k
        p=Policy(mode,draw_id(s,j),0,None,HORIZON,None)
        assert x["variant"]==mode and x["seed"]==draw_id(s,j) and x["limit"]==HORIZON
        assert x["u"]==p.u and x["scheduled_cut"]==p.target and not x["fixed"] and not x["oracle"]
        assert x["tokens"]==sum(sum(g["sequence_lengths"]) for g in x["gpus"])
        assert x["seconds"]==max(g["wall"] for g in x["gpus"])/1000.>0.
        assert abs(x["mass"]-1.)<1.e-5 and all(g["min_weight"]>=-1.e-10 for g in x["gpus"])
    dt=sum(x["seconds"] for x in r["updates"])
    assert dt<=BUDGET<dt+r["lookahead"]["seconds"]
    for e,step in zip(r["evals"],(CHECK,r["steps"])):
        assert e["step"]==step and e["train_seconds"]==sum(x["seconds"] for x in r["updates"][:step])
        n,t=e["fixed_tokens"],e["tail_tokens"]
        assert 0<t<n and t==prior["tail_tokens"] and n==prior["fixed_tokens"]
        assert abs(n*e["fixed_kl"]-t*e["tail_kl"]-(n-t)*e["early_kl"])<1e-6
    p=runtime.ROOT/r["adapter"]["path"]
    assert runtime.digest(p)==r["adapter"]["sha256"] and p.stat().st_size==r["adapter"]["bytes"]


def verify(seed):
    prior=read(initial_path(seed))
    a,b,c=[read(train_path(k,seed)) for k in METHODS]
    for k,r in zip(METHODS,(a,b,c)):
        verify_run(r,seed,k,prior)
    def packet(x):
        return [g["ids_sha256"] for g in x["gpus"]]
    def signature(r):
        return [(x["state_sha256"],x["kl"],packet(x)) for x in r["updates"][:WARM]]
    assert signature(a)==signature(b)==signature(c)
    assert packet(b["updates"][WARM])==packet(c["updates"][WARM])
    for i,j in zip(b["updates"][WARM:],c["updates"][WARM:]):
        assert i["u"]==j["u"] and i["scheduled_cut"]==j["scheduled_cut"]
    return a,b,c


@torch.no_grad()
def score(rank,model,q):
    rows=[]
    for lo in range(rank*32,1024,64):
        ids=list(range(lo,lo+32))
        tr=model.generate(*q.batch(ids),1034000+lo)
        lengths=tr.response.tolist()
        ends=tr.ended.tolist()
        texts=[q.tokenizer.batch_decode(model.generated[:,:m],skip_special_tokens=True)
               for m in (256,512,HORIZON)]
        for i,idx in enumerate(ids):
            y=q.labels[idx]
            a,b,c=[boxed(col[i]) for col in texts]
            z=c if c is not None else last_number(texts[-1][i])
            n=lengths[i]
            assert n>512 or b==c
            assert n>256 or a==b
            rows.append([idx,c,int(c==y),n,int(ends[i]),int(a==y),int(b==y),int(z==y)])
    pairs=sorted(sum(gather_records(rows),[]))
    assert [r[0] for r in pairs]==list(range(1024))
    return dict(rows=pairs,correct=sum(r[2] for r in pairs),n=1024,
                correct_512=sum(r[6] for r in pairs),correct_256=sum(r[5] for r in pairs),
                strict=sum(r[2]*r[4] for r in pairs),truncated=sum(1-r[4] for r in pairs),
                loose=sum(r[7] for r in pairs))


@torch.no_grad()
def evaluate(rank,teacher=False):
    torch.use_deterministic_algorithms(True)
    q=IntegerQuestions(Questions().tokenizer,test=True)
    assert len(q.labels)==1024
    if teacher:
        model=load_model(runtime.TEACHER)
        g=TeacherGreedy(model,32,q.max_prompt,HORIZON)
        names=["teacher"]
    else:
        model=load_model(runtime.STUDENT,True)
        g=Greedy(model,32,q.max_prompt,HORIZON,engine="fast")
        names=["initial"]+[name(k,s) for s in SEEDS for k in METHODS]
    g.capture()
    source=read("next/math_protocol.json")["splits"]["test"]["digest"]
    for tag in names:
        path=eval_path(tag)
        rec=read("next/train/"+tag+".json")["adapter"] if tag.startswith(PREFIX) else None
        if (runtime.ROOT/path).is_file():
            old=read(path)
            assert old["source"]==source and rec==old["adapter"] and len(old["rows"])==1024
            continue
        if rec:
            load_lora(model,rec)
        barrier()
        start=time.perf_counter()
        r=score(rank,g,q)
        r.update(source=source,adapter=rec,engine="original" if teacher else "fast",
                 limit=HORIZON,eval_seconds=time.perf_counter()-start)
        if rank==1:
            print(tag,r["correct"],r["correct_512"],r["truncated"],flush=True)
            runtime.save(path,r)
        barrier()
