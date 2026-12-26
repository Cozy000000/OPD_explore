"""Fixed-step controlled change of KL direction. All arms generate all responses."""
import time

import torch
import torch.distributed as dist

from . import runtime, direction_plan as p
from .analysis import read
from .deployment import prepare
from .direction_kernel import mixture
from .distributed import average_gradients,barrier,gather_records
from .gemm import product
from .long_run import checksum_state,save_lora,load_lora
from .models import Questions,Trajectory,load_model
from .math_run import IntegerQuestions,score
from .online import prompt_hash
from .online_run import draw_id
from .packed import packed_hidden,compact
from .quality import _validation_items,gold_nll,greedy_test,Greedy,TestQuestions,TEST
from .training import Stopwatch


def update(t,ids,seed,alpha):
    t.optimizer.zero_grad(set_to_none=True)
    barrier()
    torch.cuda.reset_peak_memory_stats()
    clock=Stopwatch()
    packed=t._rollout(ids,seed,None)
    clock.mark("rollout")
    tr,x,y=t.train_forward(packed,clock)
    total=torch.tensor(len(x),device=x.device,dtype=torch.long)
    dist.all_reduce(total)
    losses,dx=mixture(x,y,t.ws,t.wt,alpha)
    weights=torch.ones(len(x),device=x.device)/total
    g=(weights[:,None]*dx).to(x.dtype)
    clock.mark("objective")
    x.backward(g)
    clock.mark("backward")
    average_gradients(t.params)
    clock.mark("allreduce")
    t.optimizer.step()
    clock.mark("optimizer")
    local=clock.close()
    local.update(tokens=len(x),loss=losses.double().sum(0).tolist(),
                 ids=prompt_hash(packed),digest=checksum_state(t),capped=int((~tr.ended).sum()))
    sides=gather_records(local)
    assert sides[0]["digest"]==sides[1]["digest"]
    n=int(total)
    assert n==sum(z["tokens"] for z in sides)
    rev,fwd=[sum(z["loss"][i] for z in sides)/n for i in range(2)]
    assert 0<min(rev,fwd)<=max(rev,fwd)<1.e4
    return dict(draw=seed,seconds=max(z["wall"] for z in sides)/1.e3,reverse=rev,forward=fwd,
                tokens=n,capped=sum(z["capped"] for z in sides),state=sides[0]["digest"],
                inputs=[v["ids"] for v in sides],peak_mib=max(z["peak_mib"] for z in sides))


@torch.no_grad()
def gold_bank(t):
    rows=_validation_items(t)
    assert len(rows)==128
    labels=t.data.tokenizer([r["answer"] for r in rows],add_special_tokens=False)["input_ids"]
    bank=[]
    for b in range(4):
        first=b*32+t.rank*16
        ids=list(range(first,first+16))
        prompt=[t.data.questions[t.data.heldout[j]] for j in ids]
        answer=[torch.tensor(labels[j],dtype=torch.long) for j in ids]
        seq=[torch.cat(pair) for pair in zip(prompt,answer)]
        tr=Trajectory(torch.nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=t.data.pad).cuda(),
            torch.tensor(list(map(len,prompt)),device="cuda"),
            torch.tensor(list(map(len,answer)),device="cuda"),
            torch.ones(16,dtype=torch.bool,device="cuda"))
        teacher=packed_hidden(t.teacher,compact(tr),False)
        bank.append((tr.pack(),teacher,torch.cat(answer).cuda()))
    return bank


@torch.no_grad()
def student_bank(t,seed):
    result=[]
    for b in range(4):
        raw=t._rollout(t.data.heldout[b*32:b*32+32],870000000+seed*1000+2*b,None)
        model=packed_hidden(t.teacher,compact(Trajectory.unpack(raw)),False)
        result.append((raw,model,None))
    return result


@torch.no_grad()
def evaluate_bank(t,bank):
    # Plain FP32 log-softmax, independent from the fused training loss.
    stats=torch.zeros(7,device="cuda",dtype=torch.float64)
    raw_labels=bank[0][-1] is not None
    for raw,teacher,target in bank:
        x=packed_hidden(t.student,compact(Trajectory.unpack(raw)),True)
        assert len(x)==len(teacher) and (target is None or len(x)==len(target))
        for i in range(0,len(x),512):
            f=slice(i,i+512)
            lp=product(x[f],t.ws,transpose=True).log_softmax(1)
            lq=product(teacher[f],t.wt,transpose=True).log_softmax(1)
            sp,tq=lp.exp(),lq.exp()
            stats[0]+=len(sp)
            stats[1]+=(sp*(lp-lq)).sum(1).double().sum()
            stats[2]+=(tq*(lq-lp)).sum(1).double().sum()
            stats[3]-=(sp*lp).sum(1).double().sum()
            stats[4]-=(tq*lq).sum(1).double().sum()
            if target is not None:
                stats[5]-=lp.gather(1,target[f,None]).double().sum()
                stats[6]-=lq.gather(1,target[f,None]).double().sum()
            del lp,lq,sp,tq
    dist.all_reduce(stats)
    n,r,w,es,et,s,q=stats.tolist()
    out=dict(tokens=int(n),reverse=r/n,forward=w/n,student_entropy=es/n,teacher_entropy=et/n)
    if raw_labels:
        out.update(student_nll=s/n,teacher_nll=q/n,residual=(s-et-w)/n)
        assert abs(s/n-gold_nll(t))<1.e-4
    return out


def check(t,seed,j,initial,gold):
    frozen=evaluate_bank(t,initial)
    fresh=frozen if not j else evaluate_bank(t,student_bank(t,seed))
    reference=evaluate_bank(t,gold)
    return dict(step=j,fixed=frozen,fresh=fresh,gold=reference)


def completed(path,spec):
    if not (runtime.ROOT/path).is_file():
        return False
    x=read(path)
    assert x["spec"]==spec
    if x["complete"]:
        assert runtime.digest(runtime.ROOT/x["adapter"]["path"])==x["adapter"]["sha256"]
        return True
    return False


def fit(t,task,idx,method,initial,gold,start,ids,pair,spec):
    tag=p.tag(task,idx,method)
    name=p.path(task,idx,method)
    if completed(name,spec):
        return
    seed=p.SEEDS[task][idx]
    t.reset(seed)
    records=[]
    scores=[start]
    barrier()
    begin=time.monotonic_ns()
    for j in range(p.STEPS):
        records.append(update(t,ids[32*j:32*(j+1)],draw_id(seed,j),p.ALPHA[method]))
        if j+1 in p.CHECKS:
            scores.append(check(t,seed,j+1,initial,gold))
        if (j+1)%50==0 and t.rank:
            print(tag,j+1,round(records[-1]["reverse"],5),round(records[-1]["forward"],5),flush=True)
    t.check_replica()
    digest=gather_records([prompt_hash(z) for z,_,_ in initial])
    if t.rank:
        save=dict(spec=spec,seed=seed,task=task,idx=idx,method=method,pair=pair,complete=True,
             alpha=p.ALPHA[method],order=list(p.route(idx)),checks=scores,updates=records,
             start_ns=begin,finish_ns=time.monotonic_ns(),adapter=save_lora(t,tag),
             initial=digest,metadata=runtime.manifest())
        runtime.save(name,save)
        print(tag,"NLL",scores[-1]["gold"]["student_nll"],"fixed",scores[-1]["fixed"]["reverse"],flush=True)
    barrier()


def train(rank,k,task,part,gate):
    spec=runtime.digest(runtime.ROOT/p.PROTO)
    idx=p.launch_index(k,part)
    seed=p.SEEDS[task][idx]
    t,_=prepare(rank,task,"ordered")
    for j,method in enumerate(p.ARMS):
        t.reset(81101+j)
        update(t,t.data.heldout[32*j:32*j+32],542100+j*2,p.ALPHA[method])
    t.reset(seed)
    initial=student_bank(t,seed)
    gold=gold_bank(t)
    start=check(t,seed,0,initial,gold)
    ids=t.data.order(seed,32*p.STEPS)
    gate.wait()
    for method in p.route(idx):
        fit(t,task,idx,method,initial,gold,start,ids,p.PAIRS[k],spec)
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
        idx=p.launch_index(k,part)
        for method in p.route(idx):
            path=p.path(task,idx,method,"score")
            if completed(path,spec):
                continue
            fit=read(p.path(task,idx,method))
            assert fit["complete"] and fit["spec"]==spec
            load_lora(model,fit["adapter"])
            out=greedy_test(rank,sampler,data) if task=="gsm" else score(rank,sampler,data)
            if rank:
                out.update(adapter=fit["adapter"],idx=idx,task=task,method=method,seed=fit["seed"],
                           complete=True,source=source,spec=spec,pair=p.PAIRS[k],limit=512,
                           metadata=runtime.manifest())
                runtime.save(path,out)
                print(p.tag(task,idx,method),out["correct"],flush=True)
            barrier()
    gate.wait()
