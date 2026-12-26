"""Independent audit of the risk-constrained allocations against fresh full gradients."""
import os
import unittest

import torch

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.online import Online,PENALIZED
from opd.online_run import draw_id,timed_pairs
from opd.online_stats import all_endpoints
from .conditional_transport import _row


BRANCH_SEEDS=(911,919,929,937,941,953)
SPEED_SEEDS=(971,977,983,991,997,1009)
ARMS=("full","robust","power","spectral","transport","minimax")


def integrate(rank,scenario="gsm"):
    torch.use_deterministic_algorithms(True)
    if scenario=="gsm":
        t=Online(rank,"flash","packed")
    elif scenario=="math":
        from opd.math_run import trainer
        t=trainer(rank)
    else:
        from opd.transfer import Transfer
        from opd.integrated import SCENARIOS
        engine,case=SCENARIOS[scenario]
        t=Transfer(rank,"original" if engine=="original" else "flash","packed",case)
    path="next/conditional_guard"+("" if scenario=="gsm" else "_"+scenario)+".json"
    prior=read(path) if (runtime.ROOT/path).exists() else []
    data=[]
    for seed in BRANCH_SEEDS:
        keep=[r for r in prior if r["seed"]==seed]
        if [r["step"] for r in keep]==[0,1,4]:
            data.extend(keep)
            continue
        t.reset(seed)
        order=t.data.order(seed,32*5)
        for i in range(5):
            if i in (0,1,4):
                r=_row(t,seed,i,True)
                data.append(r)
                if rank==1:
                    print(seed,i,[(k,round(v["relative_mse"],4)) for k,v in r["methods"].items()],
                          flush=True)
                    runtime.save(path,data)
            if i<4:
                t.update("full",order[32*i:32*(i+1)],draw_id(seed,i))
    if rank==1:
        manifest=runtime.manifest()
        manifest.update(scenario=(t.spec() if hasattr(t,"spec") else scenario))
        runtime.save(path.replace(".json","_environment.json"),manifest)


class Robust(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_branches(self):
        launch(integrate)
        rows=read("next/conditional_guard.json")
        self.assertEqual(len(rows),18)
        summary=all_endpoints(rows)
        self.assertEqual(set(summary),set(ARMS[1:]+PENALIZED+("matched",)))
        for method,v in summary.items():
            print(method,v,flush=True)
            if method in ("matched","power") or method in PENALIZED:
                continue
            with self.subTest(method=method):
                self.assertLess(v["max_leverage"],4.00001)
                self.assertLess(v["kl_error"],1.e-4)
                for key in ("mean_lora","mean_hidden"):
                    self.assertLess(v[key]["max_rel"],.01)
                    self.assertGreater(v[key]["min_cos"],.9999)

    def test_speed(self):
        file="next/pairs_risk.json"
        launch(timed_pairs,"flash","packed",SPEED_SEEDS,6,list(ARMS),file,{"joined":4096})
        rows=read(file)
        self.assertEqual(len(rows),36)
        for r in rows:
            self.assertEqual(sorted(x["variant"] for x in r["steps"]),sorted(ARMS))
            self.assertTrue(r["prefix_match"])
