"""Triton + cuBLAS Qwen3-0.6B decoder used by *every* arm in the fast runs.

Use the same full-vocabulary noise sampler as GraphSampler. Pack immutable
base weights once. Refresh low-rank tensors at every new rollout, outside the
captured graph. Never mutate the checkpoint or merge LoRA into BF16 weights.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from .models import GraphSampler
from . import window_attention


@triton.jit
def _commit(ID,ALIVE,COUNT,TOKEN,GENERATED,STEP,COL,POS,
            LIMIT:tl.constexpr,PAD:tl.constexpr,E0:tl.constexpr,E1:tl.constexpr):
    # All lanes share the same current column. Only the first warp updates
    # the scalar counters, after the dependent gather of the old step.
    i=tl.arange(0,16)
    live=tl.load(ALIVE+i)
    y=tl.where(live,tl.load(ID+i),PAD)
    step=tl.load(STEP)
    tl.store(GENERATED+i*LIMIT+step,y)
    tl.store(COUNT+i,tl.load(COUNT+i)+live.to(tl.int64))
    tl.store(ALIVE+i,live&(y!=E0)&(y!=E1))
    tl.store(TOKEN+i,y)
    tl.store(POS+i,tl.load(POS+i)+1)
    tl.store(COL,tl.load(COL)+1)
    tl.store(STEP,step+1)


@triton.jit
def _resnorm(BASE, DELTA, R, W, Y, ADD: tl.constexpr):
    idx = tl.arange(0,1024)
    j = tl.program_id(0)*1024+idx
    x = tl.load(BASE+j).to(tl.float32)
    if ADD:
        x += tl.load(DELTA+j).to(tl.float32)
    tl.store(R+j,x)
    x = x*tl.rsqrt(tl.sum(x*x,0)/1024.+1.e-6)
    tl.store(Y+j, x*tl.load(W+idx).to(tl.float32))


@triton.jit
def _gated(GU, Y, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    a = tl.load(GU+row*6144+j).to(tl.float32)
    b = tl.load(GU+row*6144+3072+j).to(tl.float32)
    silu = (a/(1.+tl.exp(-a))).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+row*3072+j,silu*b)


@triton.jit
def _qkv(X, Z, B, WQ, WK, COS, SIN, POS, COLUMN, Q, K, V, T: tl.constexpr,
         S:tl.constexpr=4096):
    # One 128-wide head per program. Q:16, K:8, V:8. Rank-8 adapters on Q/V.
    r = tl.program_id(0)
    h = tl.program_id(1)
    j = tl.arange(0,64)
    col = tl.load(COLUMN).to(tl.int32)
    base = r*S+h*128
    x0 = tl.load(X+base+j).to(tl.float32)
    x1 = tl.load(X+base+j+64).to(tl.float32)
    if (h<16) | (h>=24):
        bi = tl.where(h<16,h,h-8)*128
        if S==4096:
            zi = r*16+tl.where(h<16,0,8)
        else:
            zi = r*S+4096+tl.where(h<16,0,8)
        g = tl.arange(0,8)
        z = tl.load(Z+zi+g).to(tl.float32)
        b0 = tl.load(B+(bi+j[:,None])*8+g[None,:]).to(tl.float32)
        b1 = tl.load(B+(bi+64+j[:,None])*8+g[None,:]).to(tl.float32)
        d0 = tl.sum(z[None,:]*b0,1).to(tl.bfloat16).to(tl.float32)
        d1 = tl.sum(z[None,:]*b1,1).to(tl.bfloat16).to(tl.float32)
        x0 = (x0+2.*d0).to(tl.bfloat16).to(tl.float32)
        x1 = (x1+2.*d1).to(tl.bfloat16).to(tl.float32)
    if h>=24:
        dst = ((r*8+h-24)*T+col)*128
        tl.store(V+dst+j,x0)
        tl.store(V+dst+j+64,x1)
    else:
        inv = tl.rsqrt((tl.sum(x0*x0,0)+tl.sum(x1*x1,0))/128.+1.e-6)
        if h<16:
            w0 = tl.load(WQ+j)
            w1 = tl.load(WQ+j+64)
        else:
            w0 = tl.load(WK+j)
            w1 = tl.load(WK+j+64)
        y0 = ((x0*inv).to(tl.bfloat16)*w0).to(tl.bfloat16).to(tl.float32)
        y1 = ((x1*inv).to(tl.bfloat16)*w1).to(tl.bfloat16).to(tl.float32)
        offset = tl.load(POS+r).to(tl.int32)*128+j
        c = tl.load(COS+offset).to(tl.float32)
        s = tl.load(SIN+offset).to(tl.float32)
        f0 = (y0*c).to(tl.bfloat16).to(tl.float32)-(y1*s).to(tl.bfloat16).to(tl.float32)
        f1 = (y1*c).to(tl.bfloat16).to(tl.float32)+(y0*s).to(tl.bfloat16).to(tl.float32)
        if h<16:
            dst = (r*16+h)*128
            tl.store(Q+dst+j,f0)
            tl.store(Q+dst+j+64,f1)
        else:
            dst = ((r*8+h-16)*T+col)*128
            tl.store(K+dst+j,f0)
            tl.store(K+dst+j+64,f1)


def residual(base,delta,weight):
    out = torch.empty_like(base,dtype=torch.float32)
    y = torch.empty_like(base,dtype=torch.bfloat16)
    _resnorm[(len(base),)](base,delta if delta is not None else base,
                            out,weight,y,delta is not None,num_warps=4)
    return out,y


def gated(x):
    y = x.new_empty((len(x),3072))
    _gated[(len(x),12)](x,y,256,num_warps=2)
    return y


class FastSampler(GraphSampler):
    @torch.no_grad()
    def __init__(self,model,batch,max_prompt,limit=256,engine="fast",join_width=4096,
                 parallel=None,active=False,thin_mode=None,group=False,commit=False):
        super().__init__(model,batch,max_prompt,limit)
        cfg = model.config
        if (cfg.num_hidden_layers,cfg.hidden_size,cfg.intermediate_size,cfg.num_attention_heads,
            cfg.num_key_value_heads,cfg.head_dim,cfg.rms_norm_eps)!=(28,1024,3072,16,8,128,1.e-6):
            raise ValueError("Only the local Qwen3-0.6B decoder is supported")
        self.engine = engine
        self.kv_width = self.max_len
        self.join_width = join_width
        self.parallel=parallel
        self.commit=commit
        self.decoding=False
        if group and not active:
            raise ValueError("Combining inactive queries requires live offsets")
        if commit and (batch!=16 or len(self.eos)!=2):
            raise ValueError("Fused token update is for 16 rows and two EOS values")
        self.thin_mode=thin_mode
        if thin_mode:
            if batch!=16 or join_width!=4096 or parallel=="base":
                raise ValueError("The small matrix kernel requires a separate 16-row projection")
            from .thin import ordered
            self.thin_linear=ordered
        if active and engine!="flash":
            raise ValueError("Active offsets require varlen attention")
        self.active_offsets=(window_attention.ActiveOffsets(batch,self.max_len,self.pos.device,group)
                             if active else None)
        if parallel is not None:
            if parallel not in ("adapter","base") or join_width!=4096:
                raise ValueError("Parallel streams require two unmerged projections")
            self.aux=torch.cuda.Stream(priority=-1 if parallel=="adapter" else 0)
        if join_width<4096 or join_width%16:
            raise ValueError("QKV width must be 4096 or at least 4112 and 16-aligned")
        self.packed = []
        for layer in model.model.layers:
            a,m = layer.self_attn,layer.mlp
            if any(p.scale!=2. or p.a.shape[0]!=8 for p in (a.q_proj,a.v_proj)):
                raise ValueError("Expected rank 8 and alpha 16")
            qkv = torch.cat([a.q_proj.base.weight,a.k_proj.weight,a.v_proj.base.weight])
            gu = torch.cat([m.gate_proj.weight,m.up_proj.weight])
            if join_width==4096:
                left=qkv.new_zeros((16,1024))
            else:
                # Add two independent 8-wide products without merging BA into
                # a frozen BF16 checkpoint. The left factors are refreshed in place.
                qkv=F.pad(qkv,(0,0,0,join_width-4096))
                left=qkv[4096:4112]
            self.packed.append((qkv,gu,left,qkv.new_zeros((3072,8))))
        self.refresh()
        self.cos,self.sin=model.model.rotary_emb(self.cache.key_cache[0],
                                                 torch.arange(self.max_len,device="cuda")[None,:])
        assert all(x.shape==(batch,8,self.max_len,128) and x.is_contiguous()
                   for x in self.cache.key_cache + self.cache.value_cache)
        if engine not in ("fast","flash","window16","window32","window64"):
            raise ValueError(engine)

    @torch.no_grad()
    def refresh(self):
        left,src,right,target = [],[],[],[]
        for layer,(_,_,a,b) in zip(self.model.model.layers,self.packed):
            q,v = layer.self_attn.q_proj,layer.self_attn.v_proj
            left.extend((a[:8],a[8:]))
            src.extend((q.a,v.a))
            right.extend((b[:2048],b[2048:]))
            target.extend((q.b,v.b))
        torch._foreach_copy_(left+right,src+target)

    @torch.no_grad()
    def generate(self,*args,**kwargs):
        self.refresh()
        return super().generate(*args,**kwargs)

    def decode_logits(self):
        b = self.batch
        offset = None
        if self.engine == "fast":
            self.attn.index_fill_(1,self.col,1)
            mask = torch.where(self.attn[:,None,None,:].bool(),0.,-3.38e38).to(torch.bfloat16)
        elif self.engine == "flash":
            offset = (self.active_offsets(self.pos,self.col,self.alive) if self.active_offsets else
                      window_attention.offsets(b,self.max_len,self.pos,self.col))
        x = self.model.model.embed_tokens(self.token).view(b,1024)
        delta = None
        for i,(layer,(w,gu,a,bt)) in enumerate(zip(self.model.model.layers,self.packed)):
            x,y = residual(x,delta,layer.input_layernorm.weight)
            if self.parallel:
                # Both projections read the same activation. Keep the exact
                # cuBLAS shapes, dispatch them on distinct graph branches,
                # and join only before the rotary/cache kernel consumes both.
                primary=torch.cuda.current_stream()
                self.aux.wait_stream(primary)
                with torch.cuda.stream(self.aux):
                    other=(self.thin_linear(y,a,self.thin_mode) if self.thin_mode else
                           F.linear(y,a if self.parallel=="adapter" else w))
                main=F.linear(y,w if self.parallel=="adapter" else a)
                primary.wait_stream(self.aux)
                qkv,z=(main,other) if self.parallel=="adapter" else (other,main)
            else:
                qkv = F.linear(y,w)
                if self.thin_mode:
                    z=self.thin_linear(y,a,self.thin_mode)
                else:
                    z = F.linear(y,a) if self.join_width==4096 else qkv
            att = layer.self_attn
            q = x.new_empty((b,8,2,128),dtype=torch.bfloat16)
            k,v = self.cache.key_cache[i],self.cache.value_cache[i]
            _qkv[(b,32)](qkv,z,bt,att.q_norm.weight,att.k_norm.weight,self.cos,self.sin,
                         self.pos,self.col,q,k,v,self.max_len,self.join_width,num_warps=2)
            if self.engine == "fast":
                if self.kv_width<self.max_len:
                    n=self.kv_width
                    attn=F.scaled_dot_product_attention(q,k[:,:,:n],v[:,:,:n],
                                                       attn_mask=mask[...,:n],scale=att.scaling)
                else:
                    attn=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=att.scaling)
            else:
                attn = window_attention.attention(self.engine,q,k,v,self.pos,self.col,offset)
            x,y = residual(x,att.o_proj(attn.reshape(b,2048)),layer.post_attention_layernorm.weight)
            delta = layer.mlp.down_proj(gated(F.linear(y,gu)))
        _,y = residual(x,delta,self.model.model.norm.weight)
        return self.model.lm_head(y)

    def _sample(self,logits):
        if not (self.commit and self.decoding):
            return super()._sample(logits)
        noise=torch.empty_like(logits,dtype=torch.float32).exponential_().log_()
        # Mixed-input subtraction promotes BF16 to FP32 without materializing
        # a separate FP32 logits tensor. Keep the exact same CUDA RNG stream.
        ids=torch.sub(logits,noise).argmax(dim=1)
        _commit[(1,)](ids,self.alive,self.count,self.token,self.generated,self.step,
                      self.col,self.pos,self.generated.shape[1],self.pad,*self.eos,num_warps=1)

    def _decode(self):
        self.decoding=True
        self._sample(self.decode_logits())
        self.decoding=False
        if not self.commit:
            self.col.add_(1)
            self.pos.add_(1)
