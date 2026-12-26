"""Test last-pair projection on new student states from the selected decoder."""
from collections import defaultdict
import os
import unittest
import torch

from opd import balance as b,runtime
from opd.analysis import read
from opd.distributed import launch
from opd.online import allocation,cover_policy,COVER
from opd.online_run import draw_id,timed_pairs
from opd.unit_trial import dataset
from .conditional_transport import _row


def outcomes(methods=b.METHODS):
    data=defaultdict(list)
    for k in methods:
        if k in COVER:
            rows=[(v["cut"],v["p"]) for v in cover_policy(k)]
        else:
            stride,F,_=allocation(k)
            rows=[(stride*(i+1),r-l) for i,(l,r) in enumerate(zip([0.]+F,F)) if r-l>1.e-10]
        cdf=0.
        for cut,p in rows:
            data[cut].append((k,p,cdf+.5*p))
            cdf+=p
        assert abs(cdf-1.)<1.e-8
    return data


def integrate(rank,task):
    torch.use_deterministic_algorithms(True)
    t=dataset(rank,task=="math")
    path=f"next/balance_{task}.json"
    prior=read(path) if (runtime.ROOT/path).exists() else []
    rows=[]
    for seed in b.TRIAL:
        completed=[r for r in prior if r["seed"]==seed]
        if [r["step"] for r in completed]==list(b.STEPS):
            rows+=completed
            continue
        t.reset(seed)
        order=t.data.order(seed,32*(1+max(b.STEPS)))
        for i in range(max(b.STEPS)+1):
            if i in b.STEPS:
                r=_row(t,seed,i,extra=outcomes)
                rows.append(r)
                if rank==1:
                    print(task,seed,i,{m:round(x["relative_mse"],6) for m,x in r["methods"].items()},flush=True)
                    runtime.save(path,rows)
            if i<max(b.STEPS):
                t.update("full",order[32*i:32*(i+1)],draw_id(seed,i))
    if rank==1:
        runtime.save(path.replace(".json","_environment.json"),
            dict(**runtime.manifest(),task=task,spec=b.protocol()))


class HeldOut(unittest.TestCase):
    def setUp(self):
        self.assertEqual(read("next/balance_protocol.json"),b.protocol())
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_branches(self):
        for task in b.TASKS:
            with self.subTest(task=task):
                launch(integrate,task)
                d=b.branches(task)
                self.assertLessEqual(d["summary"]["l2"]["max_leverage"],4.00001)
                print(task,"conditional gates",d["checks"],d["contrasts"],flush=True)

    def test_wall(self):
        path="next/balance_speed.json"
        spec=dict(joined=4096,options=b.protocol()["decoder"]["options"])
        launch(timed_pairs,"flash","packed",b.TIMED,6,list(b.T_SPEED),path,spec,None,"gsm")
        d=b.speed()
        print("l2 vs full",d["all"]["l2"],"l2 vs original",d["direct"],flush=True)
        self.assertEqual(d["all"]["l2"]["pairs"],48)
