"""Integrate both rollout outcomes on GPU and compare with independent KL autograd."""
import os
import unittest
import torch
import torch.distributed as dist

from opd import runtime
from opd.analysis import read
from opd.distributed import launch, gather_records
from opd.online import Online, Frontier, check_nested
from opd.online_run import draw_id
from opd.training import Stopwatch
from opd.rollout_pilot import per_token,position
from opd.measure import deviation
from tests.full_batch import autograd_reference
from tests.dp_accuracy import _combined


def _grad(t,x,v):
    parts=torch.autograd.grad(x,t.params,v.bfloat16(),retain_graph=True)
    g=torch.cat([p.flatten() for p in parts])
    dist.all_reduce(g)
    return g


def _one(t,seed,step,cuts):
    order = t.data.order(seed,32*(step+1))[step*32:]
    draw = draw_id(seed,step)
    args = t.local_batch_inputs(order)

    def branch(name="full",u=None):
        policy=Frontier(name,draw,t.rank,u=u)
        p=t.sampler.generate(*args,draw+t.rank,frontier=policy if policy.cuts else None).pack()
        tr,x,y=t.train_forward(p,Stopwatch())
        obj,dx=per_token(x,y,t.ws,t.wt)
        n=torch.tensor(len(x),device=x.device)
        dist.all_reduce(n)
        w,_=policy.weights(position(tr),n)
        value=w@obj
        dist.all_reduce(value)
        d=dx*w[:,None]
        return dict(packed=p,tr=tr,w=w,dx=dx,obj=obj,x=x,y=y,n=int(n),g=_grad(t,x,d),
                    d=d,front=policy,loss=float(value))

    base=branch()
    n=base["n"]
    loss,dh=autograd_reference(base["x"],base["y"],t.ws,t.wt)
    dist.all_reduce(loss)
    gold=_grad(t,base["x"],dh/n)
    data=dict(seed=seed,step=step,n=n,full_hidden=_combined(base["dx"],dh),
              full_lora=deviation(base["g"],gold),full_kl=abs(base["loss"]-float(loss)/n),
              repeat_reference=deviation(_grad(t,base["x"],dh/n),gold),cuts={})
    for cut in cuts:
        name=f"exact_{cut}"
        left=branch(name,0.)
        right=branch(name,1.-1.e-12)
        for a in (left,right):
            check_nested(a["packed"],base["packed"])
        assert torch.equal(right["packed"],base["packed"])
        stop=left["front"].choice.cdf
        part=position(base["tr"]) < cut
        assert left["x"].shape==base["x"][part].shape
        assert torch.equal(left["tr"].response,base["tr"].response.clamp_max(cut))
        avg=stop*left["g"]+(1.-stop)*right["g"]
        d=(1.-stop)*right["d"]
        d[part]+=stop*left["d"]
        # Same partial rollout, but use self-normalized IPW on continuation.
        p=1.-stop
        weights=torch.where(part,1.,1./p if p>0 else 1.)
        denom=weights.sum()
        dist.all_reduce(denom)
        sn=(stop*left["g"]+p*_grad(t,base["x"],base["dx"]*(weights/denom)[:,None]))
        diff_kl=abs(stop*left["loss"]+p*right["loss"]-float(loss)/n)
        var=float((stop*(left["g"]-avg).square().sum()+p*(right["g"]-avg).square().sum())/
                  gold.square().sum())
        row=dict(p_stop=stop,tail=n-left["n"],kl_error=diff_kl,mean_hidden=_combined(d,dh/n),
                 mean_lora=deviation(avg,gold),mean_vs_kernel=deviation(avg,base["g"]),
                 self_normalized=deviation(sn,gold),fixed=deviation(left["g"],gold),
                 rel_variance=var,full_kl=float(loss)/n,prefix_exact=True)
        data["cuts"][str(cut)]=row
        if t.rank==1:
            print(seed,step,cut,round(stop,4),row["mean_lora"]["rel_l2"],row["kl_error"],
                  row["self_normalized"]["rel_l2"],flush=True)
        del left,right
    return data


def _audit(rank,engine,file):
    torch.use_deterministic_algorithms(True)
    t=Online(rank,engine,"packed")
    results=[]
    for seed in (7,13,37):
        t.reset(seed)
        for i in (0,1):
            if i:
                t.update("full",t.data.order(seed,32),draw_id(seed,0))
            row=_one(t,seed,i,(128,160))
            results.append(row)
            if rank==1:
                runtime.save(file,results)


class Conditional(unittest.TestCase):
    def test_mean(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        file="next/conditional.json"
        launch(_audit,"fast",file)
        rows=read(file)
        self.assertEqual(len(rows),6)
        for r in rows:
            for k,c in r["cuts"].items():
                with self.subTest(seed=r["seed"],step=r["step"],cut=k):
                    self.assertLess(c["kl_error"],1.e-4)
                    for v in [r["full_hidden"],r["full_lora"],c["mean_hidden"],c["mean_lora"]]:
                        self.assertLess(v["rel_l2"],.01)
                        self.assertGreater(v["cosine"],.9999)
