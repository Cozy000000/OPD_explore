"""Out-of-band evaluation for uncensored validation rollouts and GSM8K."""
import json
import math
import re
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import runtime
from .fast_decode import FastSampler
from .models import Trajectory,Questions
from .packed import compact, packed_hidden
from .training import Stopwatch
from .rollout_pilot import per_token, position
from .distributed import gather_records,barrier
from .gemm import product

TEST = runtime.DATASET.parents[2]/"test/gsm8k/gsm8k_test_prepared.jsonl"


def answer(text):
    # Same numeric convention as the local benchmark. No judge model.
    marked = re.search(r"####\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)",text)
    candidates = re.findall(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?",text)
    num = marked[1] if marked else (candidates[-1] if candidates else None)
    if num is None:
        return None
    value = float(num.replace(",",""))
    return value if math.isfinite(value) else None


def _validation_items(t):
    if hasattr(t.data,"validation_labels"):
        return [{"answer":s} for s in t.data.validation_labels]
    examples = list(map(json.loads,runtime.DATASET.read_text().splitlines()))
    return [examples[i] for i in t.data.heldout]


@torch.no_grad()
def gold_nll(t):
    """Student token-mean NLL on the raw references, without an EOS or loss mask on prompt."""
    examples=_validation_items(t)
    answers=t.data.tokenizer([item["answer"] for item in examples],
                             add_special_tokens=False)["input_ids"]
    loss=torch.zeros(2,dtype=torch.float64,device="cuda")
    for batch in range(4):
        start=32*batch+t.rank*16
        rows=[]
        lengths=[]
        counts=[]
        for i in range(start,start+16):
            prefix=t.data.questions[t.data.heldout[i]]
            ans=torch.tensor(answers[i],dtype=torch.long)
            rows.append(torch.cat([prefix,ans]))
            lengths.append(len(prefix))
            counts.append(len(ans))
        ids=torch.nn.utils.rnn.pad_sequence(rows,batch_first=True,padding_value=t.data.pad).cuda()
        tr=Trajectory(ids,torch.tensor(lengths,device="cuda"),torch.tensor(counts,device="cuda"),
                      torch.ones(len(rows),device="cuda",dtype=torch.bool))
        x=packed_hidden(t.student,compact(tr),True)
        label=torch.cat([row[l:] for row,l in zip(rows,lengths)]).cuda()
        for y,z in zip(x.split(1024),label.split(1024)):
            loss[0]+=F.cross_entropy(product(y,t.ws,transpose=True),z,reduction="sum")
        loss[1]+=len(x)
    dist.all_reduce(loss)
    return float(loss[0]/loss[1])


@torch.no_grad()
def validation(t,seed,bank,make_bank=False):
    """128 never-trained questions. Fresh uncensored answers + a frozen-prefix control."""
    stats=torch.zeros(7,device="cuda",dtype=torch.float64)
    for b in range(4):
        ids = t.data.heldout[32*b:32*(b+1)]
        # Same noise across checkpoints. Always regenerate from current weights.
        packed = t._rollout(ids,870000000+seed*1000+2*b,None)
        tr,x,y=t.train_forward(packed,Stopwatch())
        loss,_=per_token(x,y,t.ws,t.wt)
        stats[0]+=loss.sum()
        stats[1]+=len(loss)
        stats[2]+=(~tr.ended).sum()
        if make_bank:
            bank.append((packed.clone(),y.detach().clone()))
        old,teacher=bank[b]
        student=packed_hidden(t.student,compact(Trajectory.unpack(old)),True)
        frozen,_=per_token(student,teacher,t.ws,t.wt)
        stats[3]+=frozen.sum()
        stats[4]+=len(frozen)
        pos=position(Trajectory.unpack(old))
        stats[5]+=frozen[pos>=160].sum()
        stats[6]+=(pos>=160).sum()
    dist.all_reduce(stats)
    fresh,n,truncated,fixed,m,tail,k=stats.tolist()
    assert k>0
    return dict(kl=fresh/n,tokens=int(n),censored=int(truncated),prompts=128,
                fixed_kl=fixed/m,fixed_tokens=int(m),tail_kl=tail/k,tail_tokens=int(k),
                answer_nll=gold_nll(t))


class Greedy(FastSampler):
    def _sample(self,logits):
        token=torch.where(self.alive,logits.argmax(1),self.pad)
        self.count.add_(self.alive)
        for eos in self.eos:
            self.alive.logical_and_(token!=eos)
        self.token.copy_(token[:,None])
        self.generated.index_copy_(1,self.step,self.token)
        self.step.add_(1)


class TestQuestions:
    batch=Questions.batch

    def __init__(self,tokenizer):
        self.pad=tokenizer.pad_token_id
        self.tokenizer=tokenizer
        examples=list(map(json.loads,TEST.read_text().splitlines()))
        seen={r["question"] for r in map(json.loads,runtime.DATASET.read_text().splitlines())}
        questions={r["question"] for r in examples}
        if (len(questions)!=len(examples) or len(examples)!=1319 or questions & seen
            or any(r["split"]!="test" for r in examples)):
            raise RuntimeError("Test split is incomplete or overlaps training")
        prompts=[tokenizer.apply_chat_template(
            [{"role":"user","content":r["question"]+"\nGive a short solution and the final answer."}],
            add_generation_prompt=True,tokenize=False,enable_thinking=False) for r in examples]
        self.questions=[torch.tensor(p,dtype=torch.long) for p in
                        tokenizer(prompts,add_special_tokens=False)["input_ids"]]
        self.max_prompt=max(map(len,self.questions))
        self.labels=[answer(r["answer"]) for r in examples]
        if any(g is None for g in self.labels):
            raise RuntimeError("Unparseable reference")


@torch.no_grad()
def greedy_test(rank,sampler,dataset):
    all_rows=[]
    prefix_rows=[]
    batch=sampler.batch
    barrier()
    for start in range(0,len(dataset.labels),2*batch):
        lo=start+rank*batch
        indices=list(range(lo,min(lo+batch,len(dataset.labels))))
        if not indices:
            continue
        padded=indices+[indices[-1]]*(batch-len(indices))
        tr=sampler.generate(*dataset.batch(padded),2*start+rank)
        generated=dataset.tokenizer.batch_decode(sampler.generated[:len(indices)],
                                                  skip_special_tokens=True)
        lengths,ended=tr.response.tolist(),tr.ended.tolist()
        if sampler.limit>256:
            first=dataset.tokenizer.batch_decode(sampler.generated[:len(indices),:256],
                                                  skip_special_tokens=True)
            for i,(idx,pred) in enumerate(zip(indices,first)):
                guess=answer(pred)
                ok=guess is not None and abs(guess-dataset.labels[idx])<=1.e-6
                prefix_rows.append((idx,guess,int(ok),min(lengths[i],256),
                                    int(ended[i] and lengths[i]<=256)))
        for i,(idx,pred) in enumerate(zip(indices,generated)):
            guess=answer(pred)
            ok=guess is not None and abs(guess-dataset.labels[idx])<=1.e-6
            all_rows.append((idx,guess,int(ok),lengths[i],int(ended[i])))
    a,b=gather_records(all_rows)
    rows=sorted(a+b)
    assert [x[0] for x in rows]==list(range(len(dataset.labels)))
    n=len(rows)
    extra={}
    if sampler.limit>256:
        p,q=gather_records(prefix_rows)
        extra["prefix256"]=sorted(p+q)
        assert [x[0] for x in extra["prefix256"]]==list(range(n))
    return dict(n=n,correct=sum(x[2] for x in rows),accuracy=sum(x[2] for x in rows)/n,
                strict_eos=sum(x[2]*x[4] for x in rows)/n,
                undecodable=sum(x[1] is None for x in rows),truncated=sum(1-x[4] for x in rows),
                tokens=sum(x[3] for x in rows),rows=rows,**extra)
