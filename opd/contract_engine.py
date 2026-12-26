"""Change only dZ @ frozen base, testing local and distributed computation paths."""
from types import SimpleNamespace

import torch

from . import contract_plan as p, runtime, dual_engine as dual, head_probe as h
from .analysis import read
from .distributed import barrier
from .kernels import _contract
from .long_run import load_lora, save_lora
from .math_run import IntegerQuestions, score
from .measure import deviation
from .models import Questions, Trajectory, load_model
from .packed import compact, packed_hidden
from .quality import _validation_items, Greedy, TestQuestions, TEST, greedy_test
from .stream_model import Engine


class BaseContraction:
    """The two existing head paths contract a float adjoint via 'grad @ wfloat'."""
    def __init__(self,w,residual):
        self.w=w
        self.residual=residual

    def __rmatmul__(self,dz):
        assert dz.dtype==torch.float32 and self.w.dtype==torch.bfloat16
        return _contract(dz if self.residual else dz.bfloat16(),self.w,self.residual)


def choose(t,precision):
    assert precision in p.PRECISIONS
    w,_,teacher,a,b=t.args
    rhs=t.fp32_base if precision=="full" else BaseContraction(w,precision=="two")
    t.args=(w,rhs,teacher,a,b)


def call(t,name,batch,draw,keep=False,origin=None):
    precision,mode=name.split("_")
    choose(t,precision)
    if mode=="local":
        out,aux=t.update("stream_local",batch,draw,t.cuts,keep=keep)
        if keep and t.rank:
            gh,ga,gb,back=aux
            delta=torch.cat([(v.detach()-u).flatten() for v,u in zip(t.parameters,origin[-1][0],strict=True)])
            aux=dict(hidden=gh,body=back,step=delta)
        else:
            aux=None
    elif mode=="dual":
        out=dual.partitioned(t,"dual",batch,draw,t.cuts)
        aux=None
    else:
        raise ValueError(mode)
    out["mode"]=name
    return out,aux


def joint_errors(saved):
    out={}
    for name in ("one","two"):
        here=saved[name]
        ref=saved["full"]
        out[name]={k:deviation(here[k],ref[k]) for k in ref}
        out[name]["different"]=int((here["hidden"]!=ref["hidden"]).sum())
        out[name]["elements"]=int(ref["hidden"].numel())
    return out


def done(path):
    if (runtime.ROOT/path).is_file():
        saved=read(path)
        assert saved["spec"]==runtime.digest(runtime.ROOT/p.PROTO) and saved["complete"]
        return True
    return False


def paired(t,task,i,pair):
    path=p.path(task,i,None,"paired")
    if done(path):
        return
    seed=p.PAIRED[task][i]
    t.reset(seed)
    batch=p.s.BATCH
    ids=t.data.order(seed,batch*p.TRIALS)
    records=[]
    for j in range(p.TRIALS):
        inputs=t.data.batch(ids[j*batch:(j+1)*batch]) if t.rank else None
        origin=t.copy()
        draw=seed*10000+j
        rows=[]
        retained={}
        for m in p.order(i,j):
            t.restore(origin)
            z,aux=call(t,m,inputs,draw,True,origin)
            rows.append(z)
            if aux is not None:
                retained[m.split("_")[0]]=aux
            if m=="full_dual":
                advance=t.copy()
        t.restore(advance)
        assert len({x["packet"] for x in rows})==len({x["student"] for x in rows})==1
        if t.rank:
            records.append(dict(index=j,seed=draw,rows=rows,errors=joint_errors(retained)))
            if (j+1)%6==0:
                print("contractions",task,seed,j+1,[(x["mode"],round(x["seconds"],4)) for x in rows],flush=True)
        barrier()
    if t.rank:
        runtime.save(path,dict(complete=True,pair=pair,seed=seed,task=task,idx=i,
                    spec=runtime.digest(runtime.ROOT/p.PROTO),records=records,metadata=runtime.manifest()))
    barrier()


@torch.no_grad()
def validation(t,bank):
    if not t.rank:
        return None
    choose(t,"full")
    out=t.validate(bank)
    refs=_validation_items(t)
    answers=t.data.tokenizer([r["answer"] for r in refs],add_special_tokens=False)["input_ids"]
    assert len(answers)==len(t.data.heldout)==128
    total=torch.zeros((),dtype=torch.float64,device="cuda")
    length=0
    for i in range(0,len(answers),16):
        prompts=[t.data.questions[j] for j in t.data.heldout[i:i+16]]
        labels=[torch.tensor(a,dtype=torch.long) for a in answers[i:i+16]]
        both=[torch.cat(z) for z in zip(prompts,labels,strict=True)]
        tr=Trajectory(torch.nn.utils.rnn.pad_sequence(both,batch_first=True,padding_value=t.data.pad).cuda(),
                      torch.tensor(list(map(len,prompts)),device="cuda"),
                      torch.tensor(list(map(len,labels)),device="cuda"),
                      torch.ones(len(both),device="cuda",dtype=torch.bool))
        x=packed_hidden(t.net,compact(tr),True)
        gold=torch.cat(labels).cuda()
        assert len(x)==len(gold)
        length+=len(x)
        for a,b in zip(x.split(512),gold.split(512),strict=True):
            lp=t.net.lm_head(a).log_softmax(1)
            total-=lp.gather(1,b[:,None]).double().sum()
    return dict(**out,reference=length,nll=float(total/length))


def fit(t,task,i,pair,name,bank,initial):
    path=p.path(task,i,name)
    if done(path):
        return
    seed=p.SEEDS[task][i]
    t.reset(seed)
    batch=p.s.BATCH
    ids=t.data.order(seed,batch*p.STEPS)
    out=[]
    barrier()
    for j in range(p.STEPS):
        inputs=t.data.batch(ids[j*batch:(j+1)*batch]) if t.rank else None
        z,_=call(t,name,inputs,seed*10000+j)
        out.append(z)
        if (j+1)%25==0 and t.rank:
            print("fit",task,name,seed,j+1,round(z["kl"],5),flush=True)
    final=validation(t,bank)
    if t.rank:
        adapter=save_lora(SimpleNamespace(student=t.net),p.tag(task,i,name))
        runtime.save(path,dict(complete=True,pair=pair,seed=seed,task=task,idx=i,method=name,
                    order=list(p.route(i)),spec=runtime.digest(runtime.ROOT/p.PROTO),updates=out,
                    initial=initial,final=final,adapter=adapter,metadata=runtime.manifest()))
        print(task,seed,name,"NLL",final["nll"],"fixed",final["kl"],flush=True)
    barrier()


@torch.no_grad()
def examine(rank,k,task,gate):
    q=Questions()
    data=TestQuestions(q.tokenizer) if task=="gsm" else IntegerQuestions(q.tokenizer,test=True)
    source=runtime.digest(TEST) if task=="gsm" else read("next/math_protocol.json")["splits"]["test"]["digest"]
    net=load_model(runtime.STUDENT,True)
    w=net.lm_head.weight
    a=torch.nn.Parameter(torch.zeros(p.s.R,p.s.D,device="cuda"))
    b=torch.nn.Parameter(torch.zeros(p.s.V,p.s.R,device="cuda"))
    net.lm_head=h.AdapterHead(w,a,b)
    net.lm_head.bias=None
    sampler=Greedy(net,32,data.max_prompt,512,engine="fast")
    sampler.capture()
    gate.wait()
    for i in range(k,12,3):
        for name in p.route(i):
            path=p.path(task,i,name,"score")
            if done(path):
                continue
            fitrow=read(p.path(task,i,name))
            assert fitrow["complete"] and fitrow["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
            load_lora(net,fitrow["adapter"])
            assert float(a.norm())>0 and float(b.norm())>0
            result=greedy_test(rank,sampler,data) if task=="gsm" else score(rank,sampler,data)
            if rank:
                result.update(adapter=fitrow["adapter"],idx=i,task=task,method=name,seed=fitrow["seed"],
                           complete=True,source=source,spec=fitrow["spec"],pair=p.s.PAIRS[k],limit=512,
                           metadata=runtime.manifest())
                runtime.save(path,result)
                print("contract test",task,fitrow["seed"],name,result["correct"],flush=True)
            barrier()
    gate.wait()


def execute(rank,k,task,phase,gate):
    torch.use_deterministic_algorithms(True)
    if phase=="score":
        examine(rank,k,task,gate)
        return
    i=3*phase+k
    pair=p.s.PAIRS[k]
    t=Engine(rank,task)
    t.fp32_base=t.args[1]
    t.cuts=p.protocol()["cuts"][task]
    gate.wait()
    for j,m in enumerate(p.MODES):
        t.reset(10213+j)
        ids=t.data.order(1991+j,p.s.BATCH)
        call(t,m,t.data.batch(ids) if rank else None,5355011+j)
    gate.wait()
    paired(t,task,i,pair)
    seed=p.SEEDS[task][i]
    t.reset(seed)
    bank=t.bank(seed)
    initial=validation(t,bank)
    gate.wait()
    for m in p.route(i):
        fit(t,task,i,pair,m,bank,initial)
    gate.wait()
