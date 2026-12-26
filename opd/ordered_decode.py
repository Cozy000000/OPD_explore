"""Replace only validated subroutines of the selected FlashAttention sampler."""
from statistics import mean

import torch
from . import order_gemm as gemm, order_attn, order_sample, runtime, window_attention
from .analysis import read
from .fast_decode import FastSampler, _qkv, _commit, gated, residual

PROBE=(3607,3623,3631,3637)
HELD=(3701,3709,3719,3727,3733,3739,3761,3767)
STEPS=6
PAIRS=("gsm","math")
ROOT=runtime.ROOT/"next"


def options():
    return read("next/challenge_selection.json")["options"]


def a800_recipe():
    """Return fresh dictionaries for the measured 16-row Qwen3-0.6B recipe."""
    base=dict(active=True,commit=True,group=True,thin_mode=[128,2,4],parallel="adapter")
    def matrix(width,stripe,stages):
        return dict(bn=width,stripe=stripe,stages=stages,parts=1,order=0,
                    warps=2,pack=True,single=False)
    kernels=dict(linear=dict(out=matrix(16,128,3),head=matrix(64,32,4)),
                 lookup=512,argmax=[512,2])
    return base,kernels


def a800_decoder(trainer):
    """Construct and capture the local kernel selection without loading any study artifacts."""
    if trainer.local_batch!=16 or not trainer.dp:
        raise ValueError("Expected replicated training and a batch of 16 responses on each GPU")
    base,kernels=a800_recipe()
    g=OrderedSampler(trainer.student,16,trainer.data.max_prompt,kernels,base_options=base)
    g.capture()
    return g


def design():
    return dict(baseline=options(),tasks=list(PAIRS),probe=list(PROBE),holdout=list(HELD),steps=STEPS,
        student="Qwen3-0.6B at 16 rows per rank",reference="tinygroup",
        screen="no BF16 word differences on synthetic gemms and live attention checks, >3% single-op gain",
        selection="fastest eligible combination by median observation on independent rollout seeds",
        safety="zero differing live logit words and equal sampled packets on all probe cases",
        primary="ordered vs tinygroup, two tasks reported separately, paired gain and lower CI >=5%",
        secondary="ordered vs original flash, wall, rollout duration, amortization and peak memory",
        schedule="3 arms, a seed uses every permutation exactly once in cyclic order, advance flash only",
        long="3 x 100 GSM8K pairs vs tinygroup if GSM8K lower confidence limit is positive",
        restrictions="same backend numerical target, no change to prefill, sampling law or training update")


def chosen_ops():
    mm=read("next/order_gemm.json")
    l=read("next/order_sampling.json")
    a=read("next/order_attention.json")
    return dict(linear={k:x["choice"] for k,x in mm.items() if x["choice"]},
                lookup=l["gather"]["choice"],argmax=l["argmax"]["choice"],attn=a["choice"])


def alternatives(bundle):
    mv=dict(linear=bundle["linear"]) if bundle["linear"] else {}
    decode={k:v for k,v in bundle.items() if k not in ("linear","attn") and v}
    attn={"attn":bundle["attn"]} if bundle["attn"] else {}
    pool={}
    for label,mode in (("linear",mv),("output",decode),("attention",attn),
                       ("combined",dict(**mv,**decode,**attn)),
                       ("noise_stream",dict(**mv,**decode,**attn,noise_stream=True))):
        if mode and mode not in pool.values():
            pool[label]=mode
    return pool


class OrderedSampler(FastSampler):
    @torch.no_grad()
    def __init__(self,student,batch,width,features,*,base_options=None):
        self.features=features
        super().__init__(student,batch,width,engine="flash",**(options() if base_options is None else base_options))
        assert self.commit and self.parallel=="adapter" and self.thin_mode and self.active_offsets
        assert student.lm_head.bias is None
        self.stages=[]
        for layer,(w,gu,a,bt) in zip(student.model.layers,self.packed):
            attention=layer.self_attn
            assert attention.o_proj.bias is None and layer.mlp.down_proj.bias is None
            self.stages.append((self.wrap("qkv",w),self.wrap("out",attention.o_proj.weight),
                          self.wrap("gate",gu),self.wrap("down",layer.mlp.down_proj.weight),a,bt))
        self.project=self.wrap("head",student.lm_head.weight)
        self.pick=features.get("argmax")
        self.lut=features.get("lookup")
        self.filter=features.get("attn")
        self.asynchronous=features.get("noise_stream",False)

    def wrap(self,name,w):
        assert w.shape==gemm.SHAPES[name]
        cfg=self.features.get("linear",{}).get(name)
        weight=gemm.transform(w,cfg)
        return lambda x:gemm.apply(x,weight,cfg)

    def decode_logits(self):
        b=self.batch
        indices=None if self.filter else self.active_offsets(self.pos,self.col,self.alive)
        x=(order_sample.lookup(self.token,self.model.model.embed_tokens.weight,self.lut) if self.lut
           else self.model.model.embed_tokens(self.token).view(b,1024))
        delta=None
        primary=torch.cuda.current_stream()
        for i,(layer,(base,output,gate,down,a,bt)) in enumerate(zip(self.model.model.layers,self.stages)):
            x,y=residual(x,delta,layer.input_layernorm.weight)
            self.aux.wait_stream(primary)
            with torch.cuda.stream(self.aux):
                z=self.thin_linear(y,a,self.thin_mode)
            qkv=base(y)
            primary.wait_stream(self.aux)
            att=layer.self_attn
            q=y.new_empty((b,8,2,128))
            k,v=self.cache.key_cache[i],self.cache.value_cache[i]
            _qkv[(b,32)](qkv,z,bt,att.q_norm.weight,att.k_norm.weight,self.cos,self.sin,
                        self.pos,self.col,q,k,v,self.max_len,4096,num_warps=2)
            if self.filter:
                values=order_attn.compute(q,k,v,self.pos,self.col,self.alive,**self.filter)
            else:
                values=window_attention.attention("flash",q,k,v,self.pos,self.col,indices)
            x,y=residual(x,output(values.reshape(b,2048)),layer.post_attention_layernorm.weight)
            delta=down(gated(gate(y)))
        _,y=residual(x,delta,self.model.model.norm.weight)
        if self.asynchronous:
            self.aux.wait_stream(primary)
            with torch.cuda.stream(self.aux):
                self.scratch_noise=torch.empty((b,151936),device=y.device,dtype=torch.float32).exponential_().log_()
            result=self.project(y)
            primary.wait_stream(self.aux)
            return result
        return self.project(y)

    def _sample(self,logits):
        if not self.decoding:
            return super()._sample(logits)
        if self.asynchronous:
            noise=self.scratch_noise
            del self.scratch_noise
        else:
            noise=torch.empty_like(logits,dtype=torch.float32).exponential_().log_()
        if self.pick:
            ids=order_sample.sample(logits,noise,*self.pick)
        else:
            ids=torch.sub(logits,noise).argmax(dim=1)
        _commit[(1,)](ids,self.alive,self.count,self.token,self.generated,self.step,
                      self.col,self.pos,self.generated.shape[1],self.pad,*self.eos,num_warps=1)


def wall_stats(rows):
    from .analysis import resamples, effect
    assert [(r["seed"],r["index"]) for r in rows]==[(s,j) for s in HELD for j in range(STEPS)]
    draw=resamples([r["seed"] for r in rows])
    def fold(k):
        return [[r[k]["tokens"],r[k]["seconds"]] for r in rows]
    exact=sum(all(r["flash"][k]==r["compact"][k]==r["ordered"][k] for k in
              ("kl","ids","state","tokens")) for r in rows)
    record=dict(pairs=len(rows),identical=exact,tokens=sum(t for t,_ in fold("flash")))
    if exact==len(rows):
        for name in ("flash","compact","ordered"):
            assert [sum(r["order"][i]==name for r in rows) for i in range(3)]==[16,16,16]
            record[name]=dict(wall_ms=mean(r[name]["seconds"] for r in rows)*1000,
                             rollout_ms=mean(r[name]["rollout_ms"] for r in rows),
                             peak_mib=max(r[name]["peak_mib"] for r in rows))
        for k,ref in (("compact","flash"),("ordered","flash"),("ordered","compact")):
            record[k+"_vs_"+ref]=effect(fold(ref),fold(k),draw)
        x=record["ordered_vs_compact"]
        record["passes"]=min(x["gain_pct"],x["ci95_pct"][0])>=5.
    return record
