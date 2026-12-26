"""Training gradients on new states, separate from timing and the prior studies."""
import json
import os
import unittest
from unittest.mock import patch
from functools import partial

import torch

from opd import positive_trial as p,runtime
from opd.analysis import read
from opd.distributed import launch
from opd.online import cover_policy,Frontier
from opd.positive import token_weights
from opd.online_run import draw_id,timed_pairs
from opd.unit_trial import dataset
from .balance_gpu import outcomes
from .conditional_transport import _row


def integrate(rank,task):
    torch.use_deterministic_algorithms(True)
    t=dataset(rank,task=="math")
    path=f"next/positive_{task}.json"
    prior=read(path) if (runtime.ROOT/path).is_file() else []
    rows=[]
    for seed in p.SEEDS:
        ready=[r for r in prior if r["seed"]==seed]
        if [r["step"] for r in ready]==list(p.STATES):
            rows.extend(ready)
            continue
        t.reset(seed)
        ids=t.data.order(seed,32*(1+max(p.STATES)))
        for i in range(1+max(p.STATES)):
            if i in p.STATES:
                r=_row(t,seed,i,extra=partial(outcomes,p.NAMES),verify_minimum=True)
                rows.append(r)
                if rank==1:
                    print(task,seed,i,{m:round(v["relative_mse"],5) for m,v in r["methods"].items()},flush=True)
                    runtime.save(path,rows)
            if i<max(p.STATES):
                t.update("full",ids[32*i:32*(i+1)],draw_id(seed,i))
    if rank==1:
        runtime.save(path[:-5]+"_environment.json",dict(**runtime.manifest(),task=task,spec=p.protocol()))


def build(rank,engine,packing,config):
    torch.use_deterministic_algorithms(True)
    assert engine=="flash" and packing=="packed"
    return dataset(rank,config["task"]=="math")


class Floor(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0spec(self):
        path="next/positive_protocol.json"
        spec=p.protocol()
        self.assertEqual(spec["rows"],json.loads(json.dumps(cover_policy("positive"))))
        self.assertEqual(len(p.ROWS),6)
        self.assertEqual(sum(map(len,outcomes(p.NAMES).values())),38)
        if (runtime.ROOT/path).exists():
            self.assertEqual(read(path),spec)
        else:
            for k in p.TASKS:
                for name in ("positive_","positive_time_"):
                    self.assertFalse((p.ROOT/(name+k+".json")).exists())
            runtime.save(path,spec)

    def test_0curve(self):
        from opd.positive_curve import curve
        result=curve()
        self.assertEqual(len(result["rows"]),42)
        row=result["rows"][result["default"]]
        self.assertAlmostEqual(row["bound"],13./17.)
        self.assertEqual(row["stops"],[r.cut for r in p.ROWS])
        for name in p.TASKS:
            a,b=result["rows"][0][name],row[name]
            print(name,[(key,100*(b[key]/a[key]-1.)) for key in ("mean_seen","mean_ess")],flush=True)
        runtime.save("next/positive_curve.json",result)

    def test_0weights(self):
        generator=torch.Generator().manual_seed(4628)
        worst_mean=worst_fp32=worst_full=0.
        cases=0
        for j in range(54):
            rng=torch.randint(1,257,(12,),generator=generator)
            if j<18:
                rng.fill_(min(256,p.ROWS[j//3].cut+(j%3-1)))
            elif j==18:
                rng[:]=torch.tensor([1,112,113,114,150,151,152,153,203,204,205,256])
            lens=rng.tolist()
            pos=torch.arange(256).expand(len(lens),-1)
            valid=pos<rng[:,None]
            e=torch.randn((len(lens),256,9),generator=generator,dtype=torch.float64,requires_grad=True)
            ws=torch.randn((23,9),generator=generator,dtype=torch.float64,requires_grad=True)
            q=torch.randn((len(lens),256,23),generator=generator,dtype=torch.float64).log_softmax(-1)
            logp=(e@ws.T).log_softmax(-1)
            loss=(logp.exp()*(logp-q)).sum(-1)
            def grad(x):
                a,b=torch.autograd.grad(x,(e,ws),retain_graph=True)
                return torch.cat([x.detach().reshape(1),a.flatten(),b.flatten()])
            full=grad(loss[valid].mean())
            weights=torch.zeros_like(loss)
            start=0.
            average=torch.zeros_like(full)
            for row in p.ROWS:
                active=valid & (pos<row.cut)
                values=torch.tensor(token_weights(row,[min(n,row.cut) for n in lens]),dtype=torch.float64)
                reference=values[pos[active]]
                policy=Frontier("positive",7,0,u=start+.5*row.p)
                self.assertEqual(row.cut,policy.target)
                start+=row.p
                with patch("opd.online.dist.all_reduce",side_effect=lambda x:None):
                    gpu,_=policy.weights(pos[active],active.sum())
                self.assertGreaterEqual(float(gpu.min()*active.sum()),p.RHO-1.e-6)
                worst_fp32=max(worst_fp32,float((gpu.double()-reference).abs().max()*valid.sum()))
                weights[active]+=row.p*reference
                average+=row.p*grad(loss[active]@reference)
                cases+=1
            worst_mean=max(worst_mean,float((weights*valid.sum()-valid.double()).abs().max()))
            worst_full=max(worst_full,float((average-full).abs().max()))
        print(cases,worst_mean,worst_full,worst_fp32,flush=True)
        self.assertLess(max(worst_mean,worst_full),1.e-10)
        self.assertLess(worst_fp32,1.e-6)
        runtime.save("next/positive_autograd.json",dict(branches=cases,max_mean=worst_mean,
              max_kl_or_gradient=worst_full,rounding_normalized=worst_fp32))

    def test_1grad(self):
        self.test_0spec()
        from opd.positive_report import branch
        for k in p.TASKS:
            launch(integrate,k)
            r=branch(k)
            print(k,"paired estimates",r["reduction"],r["sign"],flush=True)
            self.assertGreaterEqual(r["minimum"],p.RHO-1.e-6)

    def test_2speed(self):
        self.test_0spec()
        from opd.positive_report import snapshot
        for k in p.TASKS:
            path=f"next/positive_time_{k}.json"
            launch(timed_pairs,"flash","packed",p.TIMING,6,list(p.WALL),path,dict(task=k),build)
        v=snapshot()
        self.assertTrue(v["complete"])
        print({k:x["sign"] for k,x in v["branch"].items()},flush=True)
        print({k:x["positive"]["rate"] for k,x in v["speed"].items()},flush=True)
        runtime.save("next/positive_summary.json",v)
