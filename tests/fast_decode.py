"""Performance and forced-prefix conditional-distribution tests of the fast decoder."""
import unittest
import torch
from torch.nn import functional as F

from tests.decode_probe import init_gpu, decode_profile
from opd import runtime
from opd.fast_decode import FastSampler
from opd.models import GraphSampler,Questions,load_model


class Logits:
    def _sample(self,x):
        self.logits.copy_(x)
        super()._sample(x)


class Original(Logits,GraphSampler):
    pass


class Fast(Logits,FastSampler):
    pass


@torch.no_grad()
def compare(model,q,engine,steps=200):
    generators = [Original(model,16,q.max_prompt), Fast(model,16,q.max_prompt,engine=engine)]
    for s in generators:
        s.logits = torch.empty(16,model.config.vocab_size,dtype=model.dtype,device="cuda")
        s.capture()
    a,b = generators
    stats = []
    for updated in [False,True]:
        if updated:
            torch.cuda.manual_seed(411)
            for layer in model.model.layers:
                for proj in [layer.self_attn.v_proj,layer.self_attn.q_proj]:
                    proj.b.normal_(0.,.004)
        args=q.batch(q.order(7+int(updated),16))
        for s in generators:
            s.limit=1
            s.generate(*args,8003)
            s.limit=256
        torch.testing.assert_close(a.logits,b.logits,atol=0.,rtol=0.)
        steps_stats = []
        for j in range(steps):
            b.token.copy_(a.token)
            b.alive.copy_(a.alive)
            active = a.alive.clone()
            a.graph.replay()
            b.graph.replay()
            z,t = a.logits.float(), b.logits.float()
            p,qlog = z.log_softmax(-1),t.log_softmax(-1)
            kl = (p.exp()*(p-qlog)).sum(-1)
            tv = (p.exp()-qlog.exp()).abs().sum(-1)*.5
            cos = F.cosine_similarity(z,t)
            error = (z-t).norm(dim=-1)/z.norm(dim=-1)
            same = (z.argmax(-1)==t.argmax(-1)).float()
            exact = (z==t).float().mean(-1)
            steps_stats.append(torch.stack([active,kl,tv,cos,error,same,exact],1))
        metrics = torch.cat(steps_stats)
        vals = metrics[metrics[:,0]>0,1:]
        assert torch.isfinite(vals).all()
        result = dict(updated=updated,positions=len(vals))
        for k,name in enumerate(("kl","tv","cos","rel","same_top","exact_logits")):
            values = vals[:,k]
            result[name]=dict(mean=float(values.mean()),p95=float(values.quantile(.95)),
                              max=float(values.max()),min=float(values.min()))
        print(engine,{k:result[k]["mean"] for k in ("kl","tv","cos","rel","same_top")},flush=True)
        stats.append(result)
    return stats


class Decode(unittest.TestCase):
    def run_engine(self,engine):
        init_gpu()
        q,model = Questions(),load_model(runtime.STUDENT,True)
        s = FastSampler(model,16,q.max_prompt,engine=engine)
        bench = decode_profile(s,q,16)
        runtime.save(f"next/{engine}_profile.json",bench)
        del s
        rows=compare(model,q,engine)
        runtime.save(f"next/{engine}_logits.json",rows)
        for r in rows:
            self.assertLess(r["kl"]["mean"],1.e-3)
            self.assertGreater(r["cos"]["mean"],.9999)
            self.assertLess(r["rel"]["mean"],.01)

    def test_fast(self):
        self.run_engine("fast")

    def test_flash(self):
        self.run_engine("flash")

    def test_window(self):
        from .window_attention import cases
        from opd.analysis import read
        times={}
        for b in (16,32,64):
            rec=read(f"next/attention_window{b}.json")
            times[b]=sum(r["us"] for r in rec if r["b"]==16 and r["last"]>0)
        self.run_engine(f"window{min(times,key=times.get)}")
