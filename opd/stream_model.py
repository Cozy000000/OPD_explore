"""A separate teacher, student and shared output adapter for exact full-response updates."""
import copy
import hashlib
import time

import torch
import torch.distributed as dist

from . import runtime,stream_plan as p,stream_teacher as tape
from .distributed import load_head,barrier,gather_records
from .head_probe import AdapterHead,compute,transfer
from .models import Questions,Trajectory,load_model,lora_parameters
from .online import prompt_hash
from .ordered_decode import OrderedSampler,a800_recipe
from .packed import packed_hidden,compact


def head_packet(z):
    # FP32 fields come first to keep every view aligned, even for an odd
    # number of hidden derivatives. The backbone consumes them in BF16.
    pieces=(z.a,z.b,z.loss.reshape(1),z.h.bfloat16())
    return torch.cat([v.detach().contiguous().view(-1).view(torch.uint8) for v in pieces])


def unpack(pkt,n,d=p.D,r=p.R,v=p.V):
    fa,fb,loss,hidden=pkt.split([4*r*d,4*v*r,4,2*n*d])
    return (hidden.view(torch.bfloat16).reshape(n,d),
            fa.view(torch.float32).reshape(r,d),
            fb.view(torch.float32).reshape(v,r),
            loss.view(torch.float32).reshape(()))


class Delivery:
    """Keep P2P send buffers alive without blocking subsequent student graphs."""
    def __init__(self,sampler,cuts,delayed=False,profile=False):
        self.sampler=sampler
        self.cuts=cuts
        self.censored=None
        self.previous=0
        self.delayed=delayed
        self.profile=profile
        self.events={}
        self.pending=[]
        self.bytes=0

    def service(self,packet):
        self.bytes+=packet.nbytes
        self.pending.append((packet,None if self.delayed else dist.isend(packet,0)))

    def visit(self,i,count,alive):
        if self.profile:
            self.events[str(i)]=torch.cuda.Event(enable_timing=True)
            self.events[str(i)].record()
        else:
            self.service(tape.block_message(self.sampler.generated,count,alive,self.previous,i))
        self.previous=i
        return False

    def close(self,tr):
        self.service(tape.block_message(self.sampler.generated,tr.response,None,self.previous,p.LIMIT))
        if self.delayed:
            self.pending=[(packet,dist.isend(packet,0)) for packet,_ in self.pending]

    def drain(self):
        for _,work in self.pending:
            work.wait()


def state_digest(params,opt):
    h=hashlib.sha256()
    for param in params:
        state=opt.state[param]
        for v in (param.grad,param,state["step"],state["exp_avg"],state["exp_avg_sq"]):
            h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def receive(shape,dtype=torch.int32):
    buf=torch.empty(shape,device="cuda",dtype=dtype)
    dist.irecv(buf,1).wait()
    return buf


class Engine:
    def __init__(self,rank,task):
        self.rank,self.task=rank,task
        self.parameters=[]
        self.a=torch.nn.Parameter(torch.zeros(p.R,p.D,device="cuda"))
        self.b=torch.nn.Parameter(torch.zeros(p.V,p.R,device="cuda"))
        self.head=[self.a,self.b]
        self.data=Questions()
        if task=="math":
            from .math_run import IntegerQuestions
            self.data=IntegerQuestions(self.data.tokenizer)
        assert len(self.data.heldout)==p.FIXED
        self.width=self.data.max_prompt
        if rank:
            self.net=load_model(runtime.STUDENT,True,7)
            w=self.net.lm_head.weight
            t=load_head(runtime.TEACHER,"lm_head.weight")
            self.parameters=lora_parameters(self.net)
            self.net.lm_head=AdapterHead(w,self.a,self.b)
            self.net.lm_head.bias=None
            base,cfg=a800_recipe()
            # Both sampling and gradient computation apply the current BA in FP32.
            cfg["linear"].pop("head")
            s=OrderedSampler(self.net,p.BATCH,self.width,cfg,base_options=base)
            s.project=self.net.lm_head
            s.capture()
            self.sampler=s
        else:
            self.net=load_model(runtime.TEACHER)
            self.tape=tape.Tape(self.net,p.BATCH,self.width)
            w=load_head(runtime.STUDENT,"model.embed_tokens.weight")
            t=self.net.lm_head.weight
        assert w.shape==(p.V,p.D) and t.shape==(p.V,p.T)
        self.args=(w,w.float(),t,self.a,self.b)
        self.reset(7)
        barrier()

    @torch.no_grad()
    def reset(self,seed):
        gen=torch.Generator().manual_seed(seed*83+5)
        self.a.copy_(torch.randn(self.a.shape,generator=gen)/p.D**.5)
        self.b.copy_(torch.randn(self.b.shape,generator=gen)*(.005/p.R**.5))
        self.head_opt=torch.optim.AdamW(self.head,lr=1.e-5,fused=True)
        self.opts=[(self.head,self.head_opt)]
        if self.rank:
            torch.cuda.manual_seed(seed)
            for param in self.parameters:
                if param.shape[0]==8:
                    torch.nn.init.kaiming_uniform_(param,a=5**.5)
                else:
                    param.zero_()
            self.body_opt=torch.optim.AdamW(self.parameters,lr=1.e-5,fused=True)
            self.opts.append((self.parameters,self.body_opt))
        for _,op in self.opts:
            op.zero_grad(set_to_none=True)

    def copy(self):
        return [([q.detach().clone() for q in params],copy.deepcopy(op.state_dict()))
                for params,op in self.opts]

    @torch.no_grad()
    def restore(self,snap):
        for (params,op),(src,old) in zip(self.opts,snap,strict=True):
            for q,s in zip(params,src,strict=True):
                q.copy_(s)
            op.load_state_dict(copy.deepcopy(old))
            op.zero_grad(set_to_none=True)

    @torch.no_grad()
    def bank(self,seed):
        """Cache a fixed validation set outside all step clocks, once per initial student."""
        result=[]
        for i in range(0,p.FIXED,p.BATCH):
            if self.rank:
                start=self.data.batch(self.data.heldout[i:i+p.BATCH])
                tr=self.sampler.generate(*start,seed*10000+4300+i)
                raw=tr.pack()
            else:
                cap=(self.width+p.LIMIT+15)//16*16
                raw=torch.empty((p.BATCH,cap+3),dtype=torch.long,device="cuda")
            dist.broadcast(raw,src=1)
            tr=Trajectory.unpack(raw)
            data=compact(tr)
            ht=(torch.empty((int(tr.response.sum()),p.T),device="cuda",dtype=torch.bfloat16)
                if self.rank else packed_hidden(self.net,data,False))
            transfer(ht,0)
            if self.rank:
                result.append((data,ht,prompt_hash(raw)))
        return result

    @torch.no_grad()
    def validate(self,bank):
        if not self.rank:
            return None
        n,total=0,0.
        prompts=[]
        for data,ht,sha in bank:
            hs=packed_hidden(self.net,data,True)
            value=compute(hs,ht,*self.args).loss
            n+=len(hs)
            total+=float(value)*len(hs)
            prompts.append(sha)
        return dict(n=n,kl=total/n,prompts=prompts)

    def teacher(self,cuts):
        h=receive((p.BATCH,self.width+1))
        sent=h.nbytes
        self.tape.reset(h)
        previous=None
        for u,v in zip((-1,*cuts),cuts):
            msg=receive((p.BATCH,1+v-max(0,u))) if v else None
            if v:
                sent+=msg.nbytes
            previous,states=self.tape.step(u,v,previous,msg)
        return states,sent

    def learner(self,inputs,seed,cuts,delayed):
        header=tape.prompt_message(inputs,self.width)
        # Cut zero is the prompt prefill. Withhold it in the replay control.
        handle=None if delayed else dist.isend(header,0)
        cb=Delivery(self.sampler,cuts,delayed)
        tr=self.sampler.generate(*inputs,seed,frontier=cb)
        if delayed:
            handle=dist.isend(header,0)
        cb.close(tr)
        local=packed_hidden(self.net,compact(tr),True)
        cb.drain()
        handle.wait()
        return tr,header.nbytes+cb.bytes,local

    def update(self,mode,inputs,seed,plan,keep=False):
        cuts=p.path(mode,plan)
        remote=mode.endswith("_remote")
        delayed=mode=="replay_remote"
        inputs_seen=None
        barrier()
        torch.cuda.reset_peak_memory_stats()
        t0=time.perf_counter_ns()
        for _,op in self.opts:
            op.zero_grad(set_to_none=True)
        if self.rank:
            tr,wire,local=self.learner(inputs,seed,cuts,delayed)
        else:
            local,wire=self.teacher(cuts)
        n=len(local)
        assert local.dtype==torch.bfloat16 and 0<n<=p.BATCH*p.LIMIT
        if remote:
            if self.rank:
                transfer(local.detach(),1)
                packet=torch.empty(p.bytes_head(n,True)-2*p.D*n,device="cuda",dtype=torch.uint8)
                transfer(packet,0)
                gh,ga,gb,loss=unpack(packet,n)
            else:
                hs=receive((n,p.D),torch.bfloat16)
                z=compute(hs,local,*self.args)
                packet=head_packet(z)
                transfer(packet,0)
                ga,gb=z.a,z.b
            assert packet.nbytes+2*n*p.D==p.bytes_head(n,True)
        else:
            if self.rank:
                ht=local.new_empty(n,p.T)
                transfer(ht,0)
                z=compute(local.detach(),ht,*self.args)
                gh,ga,gb,loss=z.h.bfloat16(),z.a,z.b,z.loss
            else:
                transfer(local,0)
        # Each GPU sees the same FP32 head factors and gradients. Use an
        # independent, deterministic head optimizer to avoid global norm metadata.
        if remote or self.rank:
            self.a.grad,self.b.grad=ga,gb
            self.head_opt.step()
        if self.rank:
            local.backward(gh)
            self.body_opt.step()
        torch.cuda.synchronize()
        elapsed=(time.perf_counter_ns()-t0)*1.e-9
        peak=torch.cuda.max_memory_allocated()/2**20
        data=dict(seconds=elapsed,peak_mib=peak,tokens=n,inputs=wire,hidden=prompt_hash(local.detach()))
        if remote or self.rank:
            data["head"]=state_digest(self.head,self.head_opt)
        if self.rank:
            data.update(packet=prompt_hash(tr.pack()),kl=float(loss),gradient=prompt_hash(gh),
                        body=state_digest(self.parameters,self.body_opt),responses=tr.response.tolist())
            if keep:
                inputs_seen=(gh,ga,gb,torch.cat([a.grad.flatten() for a in self.parameters]))
        elif keep:
            inputs_seen=(local,)
        a,b=gather_records(data)
        assert a["tokens"]==b["tokens"] and a["inputs"]==b["inputs"]
        if remote:
            assert a["head"]==b["head"],"Remote and local AdamW copies diverged"
        report=dict(mode=mode,cuts=list(cuts),tokens=n,seconds=max(a["seconds"],b["seconds"]),
                    wall=[a["seconds"],b["seconds"]],peak_mib=[a["peak_mib"],b["peak_mib"]],
                    head_bytes=p.bytes_head(n,remote),token_bytes=wire,mirror=a.get("head"),
                    teacher=a["hidden"],student=b["hidden"],
                    **{k:b[k] for k in ("packet","kl","gradient","head","body","responses")})
        return report,inputs_seen
