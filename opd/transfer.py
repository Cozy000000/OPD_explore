"""Hold-out workload checks; these are speed and prefix-integrity trials only."""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer

from . import runtime
from .models import Questions, load_model, lora_parameters, GraphSampler
from .fast_decode import FastSampler
from .distributed import barrier
from .online import Online


class Prompts(Questions):
    def __init__(self,student,dataset):
        self.tokenizer=AutoTokenizer.from_pretrained(student,local_files_only=True)
        self.pad=self.tokenizer.pad_token_id
        if dataset=="mbpp":
            self.file=runtime.DATASET.parents[1]/"mbppplus"/"mbppplus_train_prepared.jsonl"
            items=[json.loads(line) for line in self.file.read_text().splitlines()]
            prompts=[r["prompt"]+"\nReturn only a Python implementation with signature\n"+
                     r["signature"] for r in items]
            assert len(items)==378
            reserve=64
        elif dataset=="gsm":
            self.file=runtime.DATASET
            items=[json.loads(line) for line in self.file.read_text().splitlines()]
            prompts=[r["question"]+"\nGive a short solution and the final answer." for r in items]
            reserve=128
        else:
            raise ValueError(dataset)
        texts=[self.tokenizer.apply_chat_template([{"role":"user","content":p}],
                   add_generation_prompt=True,tokenize=False,enable_thinking=False) for p in prompts]
        ids=self.tokenizer(texts,add_special_tokens=False)["input_ids"]
        self.questions=[torch.tensor(row,dtype=torch.long) for row in ids]
        self.max_prompt=max(map(len,self.questions))
        self.heldout=list(range(len(items)-reserve,len(items)))
        self.train=list(range(len(items)-reserve))


class Transfer(Online):
    def __init__(self,rank,engine,packing,scenario):
        self.rank=rank
        self.dp=self.has_teacher=self.has_student=True
        self.local_batch=16
        self.engine,self.packing=engine,packing
        self.source=scenario
        self.stu_path=Path("/data/qwen")/scenario.get("student",runtime.STUDENT.name)
        self.tea_path=Path("/data/qwen")/scenario.get("teacher",runtime.TEACHER.name)
        if runtime.digest(self.stu_path/"tokenizer.json")!=runtime.digest(self.tea_path/"tokenizer.json"):
            raise ValueError("Different token vocabularies")
        self.data=Prompts(self.stu_path,scenario.get("data","gsm"))
        self.student=load_model(self.stu_path,True,seed=7)
        self.params=lora_parameters(self.student)
        self.reset(7)
        limit=scenario.get("limit",256)
        if engine=="original":
            self.sampler=GraphSampler(self.student,16,self.data.max_prompt,limit)
        else:
            self.sampler=FastSampler(self.student,16,self.data.max_prompt,limit,engine=engine,
                                     **scenario.get("options",{}))
        self.sampler.capture()
        self.max_len=self.sampler.max_len
        self.teacher=load_model(self.tea_path)
        self.ws,self.wt=self.student.lm_head.weight,self.teacher.lm_head.weight
        assert len(self.ws)==len(self.wt)==151936 and not self.ws.requires_grad
        assert not self.wt.requires_grad
        barrier()

    def spec(self):
        inputs={str(p): runtime.digest(p) for p in
                [self.data.file,*(path/file for path in (self.stu_path,self.tea_path)
                                   for file in ("config.json","tokenizer.json"))]}
        return dict(student=str(self.stu_path),teacher=str(self.tea_path),
                    limit=self.sampler.limit,engine=self.engine,packing=self.packing,
                    data=str(self.data.file),inputs=inputs,max_prompt=self.data.max_prompt)
