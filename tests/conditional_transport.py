"""GPU integration over all supported physical endpoints of the horizon laws."""
import os
import unittest
from collections import defaultdict

import torch
import torch.distributed as dist

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.online import Online, Frontier, check_nested, SPECTRAL, MINIMAX, PENALIZED
from opd.spectral import integrate
from opd.online_run import draw_id
from opd.training import Stopwatch
from opd.rollout_pilot import per_token,position
from opd.measure import deviation
from tests.conditional import _grad
from tests.full_batch import autograd_reference
from tests.dp_accuracy import _combined


def _branches(new=False):
    outcomes=defaultdict(list)
    designs=read("next/transport.json")
    if new:
        designs={k:d for k,d in designs.items() if k in ("power","transport","matched")}
        designs.update(read("next/minimax.json"))
        designs.update({k:v for k,v in read("next/bias_laws.json").items() if k in PENALIZED})
    for name,plan in designs.items():
        cumulative=0.
        for j,p in enumerate(plan["prob"]):
            if p>0:
                stop=(j+1)*plan["stride"]
                outcomes[stop].append((name,p,cumulative+.5*p))
            cumulative+=p
        assert abs(cumulative-1.)<1.e-8
    return outcomes


def _add_spectral(outcomes,traj,new=False):
    pieces=[None,None]
    dist.all_gather_object(pieces,traj.response.tolist())
    for name,c in read("next/spectral.json").items():
        if new and name!="spectral":
            continue
        for s in integrate(sum(pieces,[]),c["cuts"],c["rho"],c["cap"],adaptive=c["adaptive"]):
            outcomes[s.cut].append((name,s.mass,s.cdf-.5*s.mass))


def _row(t,seed,i,new=False,extra=None,*,verify_minimum=False):
    draw=draw_id(seed,i)
    indices=t.data.order(seed,32*(i+1))[i*32:]
    args=t.local_batch_inputs(indices)
    outcomes=_branches(new) if extra is None else extra()
    full=None
    accum={}
    endpoints=set(outcomes)
    for method,schedule in (read("next/spectral.json").items() if extra is None else ()):
        if new and method!="spectral":
            continue
        endpoints.update(schedule["cuts"])
    for end in sorted(endpoints,reverse=True):
        frontier=Frontier(f"fixed_{end}",draw,t.rank) if end<256 else None
        packet=t.sampler.generate(*args,draw+t.rank,frontier=frontier).pack()
        if full is None:
            full=packet
        check_nested(packet,full)
        traj,x,y=t.train_forward(packet,Stopwatch())
        losses,dx=per_token(x,y,t.ws,t.wt)
        pos=position(traj)
        n=torch.tensor(len(x),device="cuda")
        dist.all_reduce(n)
        if end==256:
            if extra is None:
                _add_spectral(outcomes,traj,new)
            total=int(n)
            obj,reference=autograd_reference(x,y,t.ws,t.wt)
            dist.all_reduce(obj)
            obj=float(obj)/total
            g0=_grad(t,x,reference/total)
            fullpos=pos
        idx=fullpos<end
        assert int(idx.sum())==len(pos)
        assert torch.equal(pos,fullpos[idx])
        for name,prob,u in outcomes[end]:
            policy=Frontier(name,draw,t.rank,u=u)
            if name in SPECTRAL:
                for j in policy.cuts:
                    if j>end:
                        break
                    alive=(traj.response>j)|((traj.response==j)&~traj.ended)
                    if policy.visit(j,traj.response.clamp_max(j),alive):
                        break
                assert (policy.choice.cut if policy.choice else 256)==end
            else:
                assert policy.target==end
            weights,_=policy.weights(pos,n)
            checks=torch.stack((weights.double().sum(),(losses.double()@weights.double())))
            dist.all_reduce(checks)
            coeff,loss=checks.tolist()
            assert abs(coeff-1.)<1.e-6 and weights.min()>=-1.e-9
            peak=weights.max().double()
            dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            leverage=float(peak)*total
            if name in ("transport","quick","lowvar")+SPECTRAL+MINIMAX+PENALIZED:
                assert leverage<4.00001
            v=dx*weights[:,None]
            g=_grad(t,x,v)
            if name not in accum:
                accum[name]=dict(g=torch.zeros_like(g,dtype=torch.float64),
                                 h=torch.zeros_like(reference,dtype=torch.float64),
                                 info=[])
            a=accum[name]
            a["g"].add_(g.double(),alpha=prob)
            a["h"][idx]+=prob*v.double()
            a["info"].append(dict(end=end,p=prob,kl=loss,n=int(n),leverage=leverage,
                                  deviation=deviation(g,g0)))
            if verify_minimum:
                minimum=weights.min().double()
                dist.all_reduce(minimum,op=dist.ReduceOp.MIN)
                a["info"][-1]["min_ratio_to_visible"]=float(minimum)*int(n)
        del x,y
    results={}
    for name,a in accum.items():
        pieces=a['info']
        error=deviation(a['g'],g0)
        mse=sum(b["p"]*b["deviation"]["rel_l2"]**2 for b in pieces)
        expected_kl=sum(b["p"]*b["kl"] for b in pieces)
        results[name]=dict(mean_lora=error,mean_hidden=_combined(a["h"],reference/total),
                           kl_error=abs(expected_kl-obj),relative_mse=mse,
                           variance=mse-error["rel_l2"]**2,branches=pieces)
    return dict(seed=seed,step=i,n=total,kl=obj,methods=results)


def _run(rank,path):
    torch.use_deterministic_algorithms(True)
    t=Online(rank,"fast","packed")
    data=[]
    for seed in (7,13,37):
        t.reset(seed)
        for i in (0,1):
            if i:
                t.update("full",t.data.order(seed,32),draw_id(seed,0))
            r=_row(t,seed,i)
            data.append(r)
            if rank==1:
                print(seed,i,{k:round(v["mean_lora"]["rel_l2"],6)
                              for k,v in r["methods"].items()},flush=True)
                runtime.save(path,data)


class Integration(unittest.TestCase):
    def test_all_endpoints(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        path="next/conditional_transport.json"
        launch(_run,path)
        data=read(path)
        self.assertEqual(len(data),6)
        for r in data:
            for name in ("transport","quick","lowvar")+SPECTRAL:
                value=r["methods"][name]
                with self.subTest(seed=r["seed"],i=r["step"],name=name):
                    self.assertLess(value["kl_error"],1.e-4)
                    for field in ("mean_lora","mean_hidden"):
                        self.assertLess(value[field]["rel_l2"],.01)
                        self.assertGreater(value[field]["cosine"],.9999)
