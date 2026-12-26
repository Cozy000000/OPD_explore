"""Append-only packed teacher prefill. Each causal input reaches the model once.

The sender releases at word u, just before sampling word u+1. A live row
has supplied u teacher inputs after its prompt. A finished row supplies its
response except the terminating token. In both cases keep the last prompt
state as the predictor of response word one. KV memory uses fixed row slots.
"""
import torch
from .models import Trajectory
from .packed import compact,packed_hidden
from .stream_plan import LIMIT


def prompt_message(inputs,width):
    prompts,lengths=inputs
    packet=torch.zeros((len(lengths),width+1),dtype=torch.int32,device=prompts.device)
    packet[:,0]=lengths
    packet[:,-prompts.shape[1]:]=prompts
    return packet


def block_message(words,counts,alive,u,v):
    assert 0<=u<v<=words.shape[1]
    packet=torch.empty((len(counts),1+v-u),dtype=torch.int32,device=counts.device)
    packet[:,0]=counts-1 if alive is None else counts-(~alive).long()
    packet[:,1:]=words[:,u:v]
    return packet


def trajectory_words(tr,limit=LIMIT):
    j=torch.arange(limit,device=tr.ids.device)
    return tr.ids.gather(1,(tr.prompt[:,None]+j[None]).clamp_max(tr.ids.shape[1]-1))


def offline_message(tr,words,u,v):
    a=max(0,u)
    return block_message(words,(tr.response-1).clamp_max(v)+1,None,a,v) if v else None


def attention(q,k,v,cq,ck,mq,mk):
    # ATen uses FlashAttention with a bottom-right aligned causal mask.
    return torch.ops.aten._flash_attention_forward(q,k,v,cq,ck,mq,mk,0.,True,False)[0]


class Tape:
    def __init__(self,model,batch,width,limit=LIMIT,*,attend=attention,full=packed_hidden):
        self.net=model
        target=model.model.embed_tokens.weight
        self.batch,self.width,self.limit=batch,width,limit
        self.size=width+limit
        self.attend,self.full=attend,full
        self.j=torch.arange(self.size,device=target.device)
        self.ids=torch.empty((batch,self.size),device=target.device,dtype=torch.long)
        self.index=torch.arange(self.size*batch,device=target.device).view(batch,-1)
        self.out=target.new_empty(batch*limit,target.shape[1])
        cfg=model.config
        self.kv=target.new_empty(len(model.model.layers),2,batch*self.size,
                              cfg.num_key_value_heads,cfg.head_dim)
        self.base=torch.arange(batch,device=target.device)*limit

    def reset(self,header):
        assert header.shape==(self.batch,self.width+1)
        self.lengths=header[:,0].long()
        col=self.j[:self.width]
        self.ids[:,:self.width]=header[:,1:].gather(1,(
            self.width-self.lengths[:,None]+col).clamp_max(self.width-1))
        self.zero=torch.zeros_like(self.lengths)

    def step(self,u,v,previous,message):
        """Write only the new non-padding positions, optionally returning all predictions."""
        end=self.zero
        if v:
            # IDs beyond the count are padding or a last token. They are never read.
            end=message[:,0].long()
            a=max(u,0)
            self.ids.scatter_(1,self.lengths[:,None]+self.j[a:v],message[:,1:].long())
        if u<0 and v==self.limit:
            tr=Trajectory(self.ids,self.lengths,end+1,torch.ones_like(end,dtype=torch.bool))
            return end,self.full(self.net,compact(tr),False)
        start=self.zero if u<0 else self.lengths+previous
        stop=self.lengths+end
        self.extend(start,stop,v<self.limit,u<0)
        if v==self.limit:
            out=self.out.view(self.batch,self.limit,-1)
            return end,out[self.j[:self.limit][None,:]<=end[:,None]]
        return end,None

    @torch.no_grad()
    def extend(self,start,stop,save,first):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        active=stop>start
        lengths=torch.stack((stop-start,stop))[:,active]
        if not lengths.shape[1]:
            return
        cq,ck=torch.nn.functional.pad(lengths.cumsum(1,dtype=torch.int32),(1,0)).unbind()
        mq,mk=lengths.amax(1).tolist()
        new=(self.j[None,:]>=start[:,None])&(self.j[None,:]<stop[:,None])
        rid,pos=new.nonzero(as_tuple=True)
        ids=self.ids[rid,pos]
        location=self.index[rid,pos]
        if not first:
            valid=self.index[active[:,None]&(self.j[None,:]<stop[:,None])]
        core=self.net.model
        x=core.embed_tokens(ids)
        cos,sin=core.rotary_emb(x,pos[None,:])
        for i,layer in enumerate(core.layers):
            y=layer.input_layernorm(x)
            attn=layer.self_attn
            shape=(len(y),-1,attn.head_dim)
            q=attn.q_norm(attn.q_proj(y).view(shape))
            k=attn.k_norm(attn.k_proj(y).view(shape))
            v=attn.v_proj(y).view(shape)
            q,k=apply_rotary_pos_emb(q,k,cos[0],sin[0],unsqueeze_dim=1)
            if save or not first:
                key,value=self.kv[i].unbind()
                key.index_copy_(0,location,k)
                value.index_copy_(0,location,v)
                if not first:
                    k,v=key.index_select(0,valid),value.index_select(0,valid)
            z=self.attend(q,k,v,cq,ck,mq,mk)
            x=x+attn.o_proj(z.reshape(len(x),-1))
            x=x+layer.mlp(layer.post_attention_layernorm(x))
        targets=pos-self.lengths[rid]+1
        live=targets>=0
        ix=(self.base[rid]+targets)[live]
        self.out.index_copy_(0,ix,core.norm(x[live]))
