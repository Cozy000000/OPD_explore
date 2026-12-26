"""Compare the entire one-step transition with ordinary full AdamW."""
import os
import unittest

import torch

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.measure import deviation
from opd.online import Online,check_nested
from opd.online_run import draw_id
from opd.transition import propose,split,state,reachable


def _run(rank,method="adam_160"):
    torch.use_deterministic_algorithms(True)
    t=Online(rank,"fast","packed")
    data=[]
    for seed in (7,13,37):
        t.reset(seed)
        order=t.data.order(seed,32*22)
        for j in range(21):
            args=(order[j*32:j*32+32],draw_id(seed,j))
            if j not in (10,20):
                t.update("full",*args)
                continue
            before=t.snapshot()
            base,step,cfg,*_=state(t.params,t.optimizer)
            f=None
            vectors={}
            rows={}
            for mode,u,k in (("full",None,"full"),("exact_160",.0,"prefix"),
                             ("exact_160",.999999999,"grad"),(method,.0,"early"),
                             (method,.999999999,"late")):
                if k!="full":
                    t.restore(before)
                rec,packet=t.update(mode,*args,u=u)
                if k=="full":
                    full=packet
                    after=t.snapshot()
                else:
                    check_nested(packet,full)
                    if f is None:
                        f=rec["visits"][0]["cdf"]
                    assert f==rec["visits"][0]["cdf"] and 0<f<1
                if k=="prefix":
                    left=packet
                if k=="early":
                    assert torch.equal(packet,left)
                if k in ("late","grad"):
                    assert torch.equal(packet,full)
                (params,m,v),updated,*_=state(t.params,t.optimizer)
                assert updated==step+1 and v.min()>=0.
                g=torch.cat([p.grad.flatten() for p in t.params])
                vectors[k]=dict(direction=params-base[0],m=m,v=v,gradient=g,
                                innovation=v-cfg["beta2"]*base[2])
                rows[k]=dict(time=rec["seconds"],n=rec["tokens"])
            ref=vectors["full"]
            checks={}
            for name,a,b in [("gradient_only","prefix","grad"),("transition","early","late")]:
                result={}
                for key,truth in ref.items():
                    first,second=vectors[a][key].double(),vectors[b][key].double()
                    mean=first*f+second*(1.-f)
                    result[key]=dict(**deviation(mean,truth),
                            variance=float(f*(1.-f)*(first-second).square().sum()/truth.double().square().sum()))
                checks[name]=result
            v0=base[2]*cfg['beta2']
            coeff=reachable(step)[0]
            violations={}
            for k in ("early","late"):
                if method=="adam_160":
                    assert torch.all(vectors[k]["v"]>=(.5-1.e-6)*v0)
                violations[k]=float((vectors[k]["v"]<coeff*(1.-1.e-6)*vectors[k]["m"].square()).float().mean())
                if method=="cone_160":
                    assert violations[k]==0.
            projected=float((vectors["prefix"]["v"]-v0>(1-f)/f*.5*v0).float().mean())
            if method=="cone_160":
                projected=float((abs(vectors["early"]["v"]-vectors["prefix"]["v"])>
                    1.e-5*vectors["prefix"]["v"]).float().mean())
            sample=dict(seed=seed,warmup=j,probability=f,methods=checks,projected_fraction=projected,branches=rows)
            sample.update(method=method,domain_violations=violations)
            data.append(sample)
            t.restore(after)
            if rank==1:
                print(seed,j,[(k,round(z["direction"]["rel_l2"],6),
                      round(z["innovation"]["rel_l2"],6)) for k,z in checks.items()],flush=True)
                runtime.save("next/"+("transition" if method=="adam_160" else "cone")+"_gpu.json",data)


class Optimizer(unittest.TestCase):
    def test_algebra(self):
        torch.manual_seed(4417)
        errors=[]
        count=0
        for step in (1,2,10,51,512):
            for f in (.01,.25,.5,.75,.95):
                for reserve in (0.,.5,1.):
                    th,m,p,g=[torch.randn(4096,dtype=torch.float64) for _ in range(4)]
                    v=torch.rand_like(m).pow(5)
                    g[:900]=0.
                    v[::5]=0.
                    full=propose(th,m,v,g,step)
                    a=split(th,m,v,p,None,step,f,True,reserve=reserve)
                    b=split(th,m,v,g,p,step,f,False,reserve=reserve)
                    for x,y,z in zip(a,b,(*full,g)):
                        errors.append(float((x*f+(1.-f)*y-z).abs().max()))
                    for s in (a,b):
                        self.assertTrue(torch.all(s[2]>=reserve*.999*v-1.e-12))
                    count+=1
        self.assertLess(max(errors),1.e-11)
        runtime.save("next/transition_checks.json",dict(cases=count,max_error=max(errors)))

    def test_gpu(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(_run)
        rows=read("next/transition_gpu.json")
        self.assertEqual(len(rows),6)
        for r in rows:
            for key in ("direction","m","v","gradient","innovation"):
                x=r["methods"]["transition"][key]
                with self.subTest(seed=r["seed"],step=r["warmup"],quantity=key):
                    self.assertLess(x["rel_l2"],.01)
                    self.assertGreater(x["cosine"],.9999)
