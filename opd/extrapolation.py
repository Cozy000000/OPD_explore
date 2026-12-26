"""Independent prefix-source evaluation beyond the training horizon.

Primary comparisons and length ranges are fixed before the 96 repeat fits.
Greedy generations were already used for accuracy. Exact-model passes on these
fixed prefixes measure distribution fit rather than downstream performance.
"""
import hashlib
import time
import gc
import torch
from . import runtime
from .analysis import read
from .distributed import gather_records,barrier
from .repeat_trial import SEEDS,METHODS,PREFIX
from .quality import TestQuestions,Greedy,answer
from .math_run import IntegerQuestions
from .math_tasks import boxed
from .reference_study import TeacherGreedy
from .models import Trajectory,Questions,load_model
from .long_run import load_lora
from .packed import compact,packed_hidden
from .gemm import product
from .kernels import _row_stats
from .rollout_pilot import per_token

ROOT=runtime.ROOT/"next"
TASKS=("gsm","math")
SOURCES=("initial","teacher")
ENDS=(132,160,192,256,384,512)
FIELDS=("reverse_kl","source_nll","top1_agreement")


def anchor(task,source):
    return ROOT/("test" if task=="gsm" else "math")/(source+"-512.json")


def protocol():
    return dict(tasks=list(TASKS),sources=list(SOURCES),edges=list(ENDS),fields=list(FIELDS),
        methods=list(METHODS),seeds={k:list(v) for k,v in SEEDS.items()},limit=512,training_limit=256,
        question="Does reweighting during training affect agreement with the teacher after position 256?",
        design="after observing earlier six-seed panels and branch errors, before 96 matched-repeat fits",
        parent=runtime.digest(ROOT/"confirm_protocol.json"),
        anchors={t:{s:runtime.digest(anchor(t,s)) for s in SOURCES} for t in TASKS},
        sample="all existing test questions; greedy trajectories from frozen base student or teacher",
        primary="projected weights minus same cutoff uncorrected mean, token-mean reverse KL on positions 257..512",
        family="four two-sided paired exact sign tests across 12 training seeds, omit ties, Holm at 0.05",
        uncertainty="descriptive cross bootstrap of seeds and question IDs, preserve pairing, 10000 draws",
        secondary="earlier positions, 257..384 vs 385..512, source-token NLL, top-1 agreement, other arms",
        eligibility="include generated EOS, no padding, do not filter correctness or completion at 512",
        qualification="same prompts, new diagnostic, fixed prefixes from other policies, no claims about accuracy",
        no_tuning="use all four arms and all final checkpoints after 100 updates, do not select on this score")


def tag(task,arm,seed):
    return f"{PREFIX[task]}{arm}-{seed}"


def names(task):
    return [tag(task,arm,seed) for seed in SEEDS[task] for arm in METHODS]


def filename(task,source):
    return f"next/extension_{task}_{source}.json"


def content_hash(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def dataset(task):
    tokenizer=Questions().tokenizer
    return TestQuestions(tokenizer) if task=="gsm" else IntegerQuestions(tokenizer,test=True)


@torch.no_grad()
def make_bank(rank,task,source,q,student,teacher):
    # Keep the same batch padding and evaluation backend used to obtain the anchor.
    g=(Greedy(student,32,q.max_prompt,512,engine="fast") if source=="initial" else
       TeacherGreedy(teacher,32,q.max_prompt,512))
    g.capture()
    targets=read(anchor(task,source))["rows"]
    bank=[]
    for base in range(0,len(q.labels),64):
        start=base+32*rank
        ids=list(range(start,min(start+32,len(q.labels))))
        if not ids:
            continue
        seed=2*base+rank+(581000 if task=="math" else 0)
        tr=g.generate(*q.batch(ids+[ids[-1]]*(32-len(ids))),seed)
        text=q.tokenizer.batch_decode(g.generated[:len(ids)],skip_special_tokens=True)
        for j,idx in enumerate(ids):
            val=answer(text[j]) if task=="gsm" else boxed(text[j])
            expect=targets[idx]
            if [idx,val,int(tr.response[j]),int(tr.ended[j])]!=[expect[0],expect[1],*expect[3:5]]:
                raise AssertionError(f"Anchor prediction, length or EOS mismatch: {task} {source} {idx}")
        for j in range(0,len(ids),8):
            group=ids[j:j+8]
            packed=tr.pack()[j:j+len(group)].clone()
            bank.append((group,packed))
    assert sum(map(lambda pair:len(pair[0]),bank))>0
    return bank


def segments(values,response):
    """Reduce a packed stream to disjoint per-question sums with FP64 accumulation."""
    starts=response.cumsum(0)-response
    j=torch.arange(ENDS[-1],device=values.device)
    packed=(starts[:,None]+j[None,:]).clamp_max_(len(values)-1)
    matrix=values[packed].masked_fill((j[None,:]>=response[:,None])[:,:,None],0.)
    return torch.stack([matrix[:,lo:hi].sum(1,dtype=torch.float64)
                        for lo,hi in zip((0,*ENDS),ENDS)],1)


def prepare_teacher(tr,teacher,packing):
    h=packed_hidden(teacher,packing,False)
    j=torch.arange(tr.ids.shape[1],device=h.device)[None,:]
    labels=tr.ids[(j>=tr.prompt[:,None]) & (j<(tr.prompt+tr.response)[:,None])]
    assert len(labels)==len(h)==int(tr.response.sum())
    blocks=[]
    for t,y in zip(h.split(2048),labels.split(2048)):
        logits=product(t,teacher.lm_head.weight,transpose=True)
        blocks.append((logits,y,logits.argmax(1)))
    return h,blocks


def measure(x,ws,blocks):
    values=[]
    for sx,(t,y,top) in zip(x.split(2048),blocks,strict=True):
        z=product(sx,ws,transpose=True)
        stats=torch.empty((3,len(z)),dtype=torch.float32,device=x.device)
        _row_stats[(len(z),)](z,t,stats,stats,len(z),len(ws),1.,2,4096,num_warps=8)
        ls,lt,mu=stats
        kl=mu+(lt-ls)
        nll=ls-z.gather(1,y[:,None]).squeeze(1)
        agreement=(z.argmax(1)==top).float()
        values.append(torch.stack([kl,nll,agreement],1))
    return torch.cat(values,0)


@torch.no_grad()
def run(rank,task,source):
    torch.use_deterministic_algorithms(True)
    assert read("next/extension_protocol.json")==protocol()
    key=filename(task,source)
    if (runtime.ROOT/key).is_file():
        validate(task,source)
        return
    q=dataset(task)
    student=load_model(runtime.STUDENT,True)
    teacher=load_model(runtime.TEACHER)
    params=[x for x in student.parameters() if x.requires_grad]
    def snapshot():
        return [x.clone() for x in params]
    states=[snapshot()]
    checkpoint={}
    tags=names(task)
    for name in tags:
        rec=read(f"next/train/{name}.json")
        assert rec["complete"] and rec["steps"]==100
        load_lora(student,rec["adapter"])
        checkpoint[name]=rec["adapter"]["sha256"]
        states.append(snapshot())
    torch._foreach_copy_(params,states[0])
    barrier()
    start=time.perf_counter()
    bank=make_bank(rank,task,source,q,student,teacher)
    gc.collect()
    torch.cuda.empty_cache()
    print("bank verified",rank,task,source,len(bank),flush=True)
    barrier()
    elapsed=time.perf_counter()-start
    hashes=[]
    rows=[]
    checks=[]
    for j,(ids,payload) in enumerate(bank):
        tr=Trajectory.unpack(payload)
        data=compact(tr)
        th,blocks=prepare_teacher(tr,teacher,data)
        hashes.append(dict(indices=ids,sha256=content_hash(payload)))
        parts=[]
        for i,state in enumerate(states):
            torch._foreach_copy_(params,state)
            h=packed_hidden(student,data,True)
            scores=measure(h,student.lm_head.weight,blocks)
            if j in (0,len(bank)-1) and i in (0,1,4,len(states)-1):
                ref,_=per_token(h,th,student.lm_head.weight,teacher.lm_head.weight)
                checks.append(float(abs(ref-scores[:,0]).max()))
            parts.append(segments(scores,tr.response))
        del th,blocks
        summed=torch.stack(parts,1)
        assert torch.isfinite(summed).all()
        for idx,n,values in zip(ids,tr.response.tolist(),summed.cpu().tolist(),strict=True):
            rows.append([idx,n,values])
        if rank==1 and j%12==0:
            print("prefix bank",task,source,j+1,len(bank),flush=True)
    # Statistics are gathered after all model passes. Avoid any gathers per student.
    all_checks,all_hashes,all_rows=[sum(gather_records(z),[]) for z in (checks,hashes,rows)]
    barrier()
    if rank==1:
        result=dict(task=task,source=source,protocol=protocol(),ids=sorted(all_hashes,key=lambda r:r["indices"][0]),
                tags=["untuned"]+tags,adapters=checkpoint,rows=sorted(all_rows),kl_differences=all_checks,
                bank_seconds=elapsed,total_seconds=time.perf_counter()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
        validate(task,source,result)
        runtime.save(key,result)
        runtime.save(key[:-5]+"_environment.json",runtime.manifest())
    barrier()


def validate(task,source,d=None):
    import numpy as np
    if d is None:
        d=read(filename(task,source))
    assert d["protocol"]==protocol() and d["task"]==task and d["source"]==source
    lengths=read(anchor(task,source))["rows"]
    assert len(lengths)==len(d["rows"])==(1319 if task=="gsm" else 1024)
    assert [[z[0],z[3]] for z in lengths]==[r[:2] for r in d["rows"]]
    assert [i for z in d["ids"] for i in z["indices"]]==list(range(len(lengths)))
    assert d["tags"]==["untuned"]+names(task)
    for name in names(task):
        assert d["adapters"][name]==read(f"next/train/{name}.json")["adapter"]["sha256"]
    assert len(d["kl_differences"])==16 and max(d["kl_differences"])<5.e-5
    arr=np.asarray([r[2] for r in d["rows"]])
    assert arr.shape==(len(lengths),49,len(ENDS),len(FIELDS)) and np.isfinite(arr).all()
    counts=np.diff(np.minimum(np.asarray([z[3] for z in lengths])[:,None],[0,*ENDS]),axis=1)
    assert counts.sum()==sum(r[3] for r in lengths)
    assert np.all(arr[:,:,:,0]>=-5.e-5*counts[:,None,:])
    assert np.all(arr[:,:,:,1]>=-5.e-5*counts[:,None,:])
    hit=arr[:,:,:,2]
    assert np.all((hit>=0)&(hit<=counts[:,None,:])&(hit==np.rint(hit)))
    assert (arr.transpose((0,2,1,3))[counts==0]==0).all()
    return d,counts,arr
