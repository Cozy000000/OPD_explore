"""Frozen GSM8K-calibrated policies, trained afresh on a separate integer-answer task."""
import time
import torch

from . import runtime
from .analysis import read
from .distributed import barrier,gather_records
from .models import Questions,load_model
from .fast_decode import FastSampler
from .long_run import load_lora
from .math_tasks import SEEDS,ARMS,PREFIX,FORMAT,boxed,last_number,partition,protocol,order
from .online import Online
from .quality import validation,Greedy
from .reference_study import TeacherGreedy
from .time_trial import _arm


class IntegerQuestions(Questions):
    def __init__(self,tokenizer,test=False):
        splits,_=partition()
        if test:
            rows=splits["test"]
            self.labels=[r["label"] for r in rows]
        else:
            rows=splits["train"]+splits["validation"]
            self.train=list(range(len(splits["train"])))
            self.heldout=list(range(len(self.train),len(rows)))
            self.validation_labels=[r["answer"] for r in splits["validation"]]
        self.tokenizer=tokenizer
        self.pad=tokenizer.pad_token_id
        texts=[tokenizer.apply_chat_template(
               [{"role":"user","content":r["question"]+FORMAT}],add_generation_prompt=True,
                 tokenize=False,enable_thinking=False) for r in rows]
        tokens=tokenizer(texts,add_special_tokens=False)["input_ids"]
        self.questions=[torch.tensor(t,dtype=torch.long) for t in tokens]
        self.max_prompt=max(map(len,self.questions))
        if self.max_prompt>1024:
            raise ValueError("Unexpected integer problem length")


def trainer(rank,options=None):
    torch.use_deterministic_algorithms(True)
    t=Online(rank,"original","packed")
    t.data=IntegerQuestions(t.data.tokenizer)
    t.engine="flash"
    t.sampler=FastSampler(t.student,t.local_batch,t.data.max_prompt,engine=t.engine,**(options or {}))
    t.sampler.capture()
    t.max_len=t.sampler.max_len
    return t


def run(rank):
    t=trainer(rank)
    for j,arm in enumerate(ARMS):
        i=(j%4)*32
        t.update(arm,t.data.heldout[i:i+32],73310+2*j)
    for i,seed in enumerate(SEEDS):
        t.reset(seed)
        bank=[]
        initial=validation(t,seed,bank,make_bank=True)
        if rank==1:
            runtime.save(f"next/{PREFIX}initial-{seed}.json",initial)
        prompts=t.data.order(seed,32*320)
        for arm in order(i):
            _arm(t,seed,arm,bank,prompts,PREFIX)
    if rank==1:
        info=runtime.manifest()
        info.update(task=protocol(),max_prompt=t.data.max_prompt)
        runtime.save("next/math_environment.json",info)


@torch.no_grad()
def score(rank,sampler,q):
    assert sampler.limit==512 and len(q.labels)==1024 and sampler.batch==32
    rows=[]
    for i in range(0,1024,64):
        ids=list(range(i+32*rank,i+32*rank+32))
        tr=sampler.generate(*q.batch(ids),581000+2*i+rank)
        lengths=tr.response.tolist()
        ends=tr.ended.tolist()
        pred,short=[q.tokenizer.batch_decode(sampler.generated[:,:n],skip_special_tokens=True)
                    for n in (512,256)]
        for j,idx in enumerate(ids):
            gold=q.labels[idx]
            a=boxed(pred[j])
            b=boxed(short[j])
            alt=last_number(pred[j]) if a is None else a
            if lengths[j]<=256:
                assert a==b
            # Store just the index and parsed answers. Never store raw model outputs.
            rows.append([idx,a,int(a==gold),lengths[j],int(ends[j]),
                         int(b==gold),int(alt==gold),int(ends[j] and lengths[j]<=256)])
    u,v=gather_records(rows)
    allrows=sorted(u+v)
    assert [x[0] for x in allrows]==list(range(1024))
    return dict(n=1024,rows=allrows,correct=sum(x[2] for x in allrows),
                complete_correct=sum(x[2]*x[4] for x in allrows),
                truncated=sum(1-x[4] for x in allrows),
                pre_correct=sum(x[5] for x in allrows),pre_truncated=sum(1-x[7] for x in allrows),
                loose_correct=sum(x[6] for x in allrows),no_box=sum(x[1] is None for x in allrows))


@torch.no_grad()
def evaluate(rank,teacher=False,subset=None):
    torch.use_deterministic_algorithms(True)
    q=IntegerQuestions(Questions().tokenizer,test=True)
    if teacher:
        model=load_model(runtime.TEACHER)
        sampler=TeacherGreedy(model,32,q.max_prompt,512)
        tags=["teacher"]
    else:
        model=load_model(runtime.STUDENT,True)
        sampler=Greedy(model,32,q.max_prompt,512,engine="fast")
        tags=["initial"]+[f"{PREFIX}{m}-{s}" for s in SEEDS for m in ARMS] if subset is None else subset
        if any(t!="initial" and not t.startswith((PREFIX,"unitmath-","confirmmath-")) for t in tags):
            raise ValueError("Unexpected adapter for the local MATH partition")
    sampler.capture()
    source=protocol()["splits"]["test"]["digest"]
    for tag in tags:
        file=f"next/math/{tag}-512.json"
        rec=read(f"next/train/{tag}.json")["adapter"] if tag.startswith((PREFIX,"unitmath-","confirmmath-")) else None
        if (runtime.ROOT/file).is_file():
            old=read(file)
            assert old["source"]==source and old["adapter"]==rec and len(old["rows"])==1024
            continue
        if rec:
            load_lora(model,rec)
        barrier()
        start=time.perf_counter()
        result=score(rank,sampler,q)
        result.update(source=source,adapter=rec,engine="original" if teacher else "fast",
                      eval_seconds=time.perf_counter()-start)
        if rank==1:
            runtime.save(file,result)
            print(tag,result["correct"],result["pre_correct"],result["truncated"],flush=True)
        barrier()
