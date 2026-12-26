"""Exhaustive stop-and-cache checks before timing any CUDA path."""
from collections import Counter
import itertools
import random
import unittest
from unittest.mock import patch

from opd import runtime
from opd import stream_plan as p
import torch
from opd.models import Trajectory
from opd.packed import compact,packed_hidden
from opd import stream_teacher as t


def manual(q,k,v,cuq,cuk,mq,mk):
    items=[]
    for i,j,a,b in zip(cuq,cuq[1:],cuk,cuk[1:]):
        n,m=int(j-i),int(b-a)
        assert n<=m and m<=mk and n<=mq
        keys=k[a:b].repeat_interleave(q.shape[1]//k.shape[1],1)
        values=v[a:b].repeat_interleave(q.shape[1]//k.shape[1],1)
        score=torch.einsum("qhd,khd->hqk",q[i:j],keys)/q.shape[-1]**.5
        live=torch.arange(m)[None,:]<=torch.arange(n)[:,None]+m-n
        score.masked_fill_(~live,-torch.inf)
        items.append(torch.einsum("hqk,khd->qhd",score.softmax(-1),values))
    return torch.cat(items)


def eager(model,data,fp32):
    def apply(q,k,v,cu,cap):
        return manual(q,k,v,cu,cu,cap,cap)
    with patch("opd.packed.Varlen.apply",side_effect=apply):
        return packed_hidden(model,data,fp32)


def micro():
    from transformers import Qwen3Config,Qwen3ForCausalLM
    c=Qwen3Config(vocab_size=37,hidden_size=16,intermediate_size=32,
                   num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=2,
                   head_dim=4,max_position_embeddings=64,attention_dropout=0.)
    return Qwen3ForCausalLM(c).eval().double().requires_grad_(False)


class Prefix(unittest.TestCase):
    def test_causal(self):
        torch.manual_seed(6247)
        torch.set_num_threads(1)
        model=micro()
        batch,limit,width=6,8,7
        tape=t.Tape(model,batch,width,limit,attend=manual,full=eager)
        errors=[]
        for lengths,responses in [
              ([7,1,5,4,6,3],[1,1,1,1,1,1]),
              ([2,2,3,5,1,4],[1,2,3,4,5,8]),
              ([1,1,1,1,1,1],[8,8,8,8,8,8]),
              ([3,5,4,1,7,2],[7,2,8,6,1,3])]:
            plen,resp=torch.tensor(lengths),torch.tensor(responses)
            prompt=torch.randint(0,37,(batch,max(lengths)))
            ids=torch.zeros(batch,width+limit,dtype=torch.long)
            for j,l in enumerate(lengths):
                ids[j,:l]=prompt[j,-l:]
                ids[j,l:l+responses[j]]=torch.randint(0,37,(responses[j],))
            tr=Trajectory(ids,plen,resp,resp<limit)
            words=t.trajectory_words(tr,limit)
            header=t.prompt_message((prompt,plen),width)
            actual=eager(model,compact(tr),False)
            for route in p.all_paths((0,1,3,6,7,limit),6):
                tape.reset(header)
                tape.kv.fill_(torch.nan)
                tape.out.fill_(torch.nan)
                previous=None
                locations=[]
                for u,v in zip((-1,*route),route):
                    packet=t.offline_message(tr,words,u,v)
                    if v:
                        taken=resp.clamp_max(v)
                        live=resp>v if v<limit else None
                        direct=t.block_message(words,taken,live,max(u,0),v)
                        self.assertTrue(torch.equal(packet,direct))
                    previous,states=tape.step(u,v,previous,packet)
                    self.assertTrue(torch.equal(previous,(resp-1).clamp_max(v)))
                    locations.append(int((plen+previous).sum()))
                self.assertEqual(len(locations),len(route))
                self.assertEqual(locations,sorted(locations))
                self.assertEqual(locations[-1],sum(lengths)+sum(responses)-batch)
                torch.testing.assert_close(states,actual,rtol=0,atol=3.e-13)
                errors.append(float((states-actual).abs().max()))
        self.assertEqual(len(errors),128)
        runtime.save("next/stream/cpu_prefix.json",dict(checked=len(errors),errors=errors,max_error=max(errors)))
        print(len(errors),max(errors))

    def test_release(self):
        """When the first cut is zero, even the prompt must wait during replay."""
        from types import SimpleNamespace
        from opd.stream_model import Engine
        inputs=(torch.arange(6).view(2,3),torch.tensor([3,3]))
        cuts=(0,2,p.LIMIT)
        phase=[]
        sends=[]
        def send(tensor,other):
            sends.append((phase[-1],tensor.clone()))
            return SimpleNamespace(wait=lambda:None)
        sampler=SimpleNamespace(generated=torch.arange(2*p.LIMIT).reshape(2,-1))
        def draw(*a,frontier):
            phase.append("partial")
            frontier.visit(2,torch.tensor([2,2]),torch.tensor([True,False]))
            phase.append("done")
            return SimpleNamespace(response=torch.tensor([5,2]))
        sampler.generate=draw
        obj=SimpleNamespace(width=3,sampler=sampler,net=None)
        observations=[]
        for delayed in (True,False):
            phase[:]=["start"]
            sends.clear()
            with patch("opd.stream_model.dist.isend",side_effect=send),patch("opd.stream_model.compact"),patch("opd.stream_model.packed_hidden"):
                _,wire,_=Engine.learner(obj,inputs,1,cuts,delayed)
            self.assertEqual([a for a,_ in sends],["done"]*3 if delayed else ["start","partial","done"])
            self.assertEqual(wire,sum(b.nbytes for _,b in sends))
            observations.append([v for k,v in sends])
        for x,y in zip(*observations,strict=True):
            self.assertTrue(torch.equal(x,y))

    def test_packet(self):
        import hashlib
        from opd.stream_model import head_packet,unpack,state_digest
        from opd.head_probe import reference
        from opd.online import prompt_hash
        torch.manual_seed(6323)
        torch.set_num_threads(1)
        n=13
        d,t,v,r=7,11,31,3
        w,q=torch.randn(v,d),torch.randn(v,t)
        make=lambda g:torch.nn.Parameter(g.detach().clone(),requires_grad=False)
        first=[make(torch.randn(r,d)*.03),make(torch.randn(v,r)*.01)]
        second=[make(x) for x in first]
        opts=[torch.optim.AdamW(a,lr=1.e-5) for a in (first,second)]
        errors=[]
        for _ in range(100):
            hs=torch.randn(n,d).bfloat16()
            ht=torch.randn(n,t).bfloat16()
            original=reference(hs,ht,w,q,*first)
            packet=head_packet(original)
            self.assertEqual(packet.nbytes,2*n*d+4*(r*(v+d)+1))
            gh,ga,gb,kl=unpack(packet.clone(),n,d,r,v)
            self.assertTrue(torch.equal(gh,original.h.bfloat16()))
            self.assertEqual(prompt_hash(gh),hashlib.sha256(gh.view(torch.uint8).numpy().tobytes()).hexdigest())
            self.assertTrue(all(torch.equal(x,y) for x,y in zip((ga,gb,kl),(original.a,original.b,original.loss))))
            for params,grads,opt in zip((first,second),((original.a,original.b),(ga,gb)),opts):
                for par,grad in zip(params,grads):
                    par.grad=grad
                opt.step()
            self.assertEqual(state_digest(first,opts[0]),state_digest(second,opts[1]))
            errors.append(float((original.h-gh.float()).norm()/original.h.norm()))
        runtime.save("next/stream/cpu_packet.json",dict(mirrored=len(errors),
                     max_hidden_cast=max(errors),state=state_digest(first,opts[0])))
        print("head and Adam payloads match",len(errors),max(errors),flush=True)

    def test_plan(self):
        rng=random.Random(6307)
        checked=0
        for n in range(2,len(p.NODES)+1):
            nodes=p.NODES[:n]
            for _ in range(20):
                ready=dict(zip(nodes,sorted(rng.choice([0,1,5,9,11,19,41,66,87,99]) for u in nodes)))
                service={(u,v):rng.randrange(1,51) for u,v in itertools.combinations((-1,*nodes),2)}
                student=rng.random()*10
                parts=rng.randrange(1,min(n,6)+1)
                answer=p.optimal(ready,service,student,parts)
                exact=min(p.cost(route,ready,service,student) for route in p.all_paths(nodes,parts))
                self.assertEqual(p.cost(answer["cuts"],ready,service,student),exact)
                checked+=1
        self.assertEqual(checked,200)
        self.assertEqual(len(list(p.all_paths(p.NODES,p.PARTS))),386)
        for h in range(6):
            seq=[p.arms(i,h) for i in range(p.HOLD)]
            self.assertEqual(Counter((m,row.index(m)) for row in seq for m in row),
                            {(m,j):4 for m in p.ARMS for j in range(6)})
            self.assertEqual(Counter((a,b) for row in seq for a,b in zip(row,row[1:])),
                            {(a,b):4 for a,b in itertools.permutations(p.ARMS,2)})
        for u in range(1,p.LIMIT+1):
            for total in range(1,p.LIMIT+1):
                self.assertEqual(p.observed(u,min(total,u),total>u,final=u==p.LIMIT),min(u,total-1))
        for n in (1195,1196):
            self.assertEqual(p.bytes_head(n,True)<p.bytes_head(n,False),n==1196)
        runtime.save("next/stream/cpu_plan.json",dict(optima=checked,possible=386,boundaries=p.LIMIT**2))
