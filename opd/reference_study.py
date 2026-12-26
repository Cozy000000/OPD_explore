"""Evaluate the local answer format separately from mathematical answer accuracy."""
import json
import re

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import runtime
from .analysis import read
from .models import load_model,Questions,GraphSampler,Trajectory
from .quality import TestQuestions,Greedy,greedy_test,TEST
from .long_run import load_lora
from .packed import packed_hidden,compact
from .gemm import product
from .distributed import barrier


class TeacherGreedy(GraphSampler):
    _sample=Greedy._sample


def clean(text):
    rationale,value=text.rsplit("####",1)
    return re.sub(r"<<[^<>]*>>","",rationale).rstrip()+"\nThe answer is "+value.strip()+"."


def prepare(data,rank):
    labels=[json.loads(s)["answer"] for s in runtime.DATASET.read_text().splitlines()][-128:]
    assert len(labels)==len(data.heldout)==128
    assert all("<<" in s and "####" in s for s in labels)
    output=[]
    for raw,items in ((True,labels),(False,list(map(clean,labels)))):
        enc=data.tokenizer(items,add_special_tokens=False,return_offsets_mapping=True)
        answers=enc["input_ids"]
        for group in range(4):
            start=32*group+16*rank
            us,ls,values,masks,ns=[],[],[],[],[]
            for i in range(start,start+16):
                u=data.questions[data.heldout[i]]
                y=torch.tensor(answers[i],dtype=torch.long)
                us.append(torch.cat((u,y)))
                ls.append(len(u))
                ns.append(len(y))
                values.append(y)
                marks=[(m.start(),m.end()) for m in re.finditer(r"<<[^<>]*>>|####",items[i])]
                selected=[any(left<b and right>a for a,b in marks) for left,right in enc["offset_mapping"][i]]
                masks+=selected
            ids=torch.nn.utils.rnn.pad_sequence(us,batch_first=True,padding_value=data.pad).cuda()
            tr=Trajectory(ids,torch.tensor(ls,device="cuda"),torch.tensor(ns,device="cuda"),
                          torch.ones(16,device="cuda",dtype=torch.bool))
            output.append((raw,compact(tr),torch.cat(values).cuda(),torch.tensor(masks,device="cuda")))
    return output


@torch.no_grad()
def score(model,is_student,batches):
    out=torch.zeros(4,2,dtype=torch.float64,device="cuda")
    for raw,tr,ids,mask in batches:
        x=packed_hidden(model,tr,is_student)
        assert len(x)==len(ids)
        values=torch.cat([F.cross_entropy(product(u,model.lm_head.weight,transpose=True),y,
                                           reduction="none") for u,y in zip(x.split(1024),ids.split(1024))])
        def add(i,z):
            out[i,0]+=z.double().sum()
            out[i,1]+=len(z)
        if raw:
            add(0,values)
            add(1,values[mask])
            add(2,values[~mask])
        else:
            add(3,values)
    dist.all_reduce(out)
    return {key:dict(nll=total/n,tokens=int(n)) for key,(total,n) in
            zip(("raw","markup","unmarked","clean"),out.tolist())}


def teacher(rank):
    torch.use_deterministic_algorithms(True)
    data=Questions()
    t=load_model(runtime.TEACHER)
    r=score(t,False,prepare(data,rank))
    tests=TestQuestions(data.tokenizer)
    decoder=TeacherGreedy(t,32,tests.max_prompt,256)
    decoder.capture()
    test=greedy_test(rank,decoder,tests)
    if rank==1:
        test.update(engine="original",limit=256,source=runtime.digest(TEST))
        runtime.save("next/test/teacher-256.json",test)
        runtime.save("next/teacher_nll.json",r)
        print("teacher",r,test["accuracy"],flush=True)


def panels(rank,tags):
    torch.use_deterministic_algorithms(True)
    data=Questions()
    model=load_model(runtime.STUDENT,True)
    examples=prepare(data,rank)
    path="next/reference_diagnostics.json"
    r=read(path) if (runtime.ROOT/path).exists() else {}
    r["initial"]=score(model,True,examples)
    for tag in tags:
        record=read(f"next/train/{tag}.json")
        assert record["complete"]
        info=record["adapter"]
        if r.get(tag,{}).get("adapter")==info:
            continue
        load_lora(model,info)
        res=score(model,True,examples)
        diff=abs(res["raw"]["nll"]-record["evals"][-1]["answer_nll"])
        if diff>=1.e-4:
            raise ArithmeticError(f"Adapter does not reproduce reported NLL for {tag}: {diff}")
        r[tag]=dict(**res,adapter=info)
    barrier()
    if rank==1:
        runtime.save(path,r)
        print("checked adapters",len(r)-1,r["initial"],flush=True)
