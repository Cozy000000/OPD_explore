"""Run the analytic, zero-pilot token policy under a strong shared decoder."""
from collections import defaultdict
import itertools
import os
import json
import unittest

import torch

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.long_run import evaluate_adapters,verify_warmup
from opd.math_run import evaluate as evaluate_math
from opd.online import COVER,cover_policy,allocation
from opd.online_run import draw_id,timed_pairs
from opd.online_stats import all_endpoints,paired,contrasts
from opd.unit_trial import (SEEDS,MATH_SEEDS,SPEED,BRANCH,ARMS,METHODS,PREFIX,MATH_PREFIX,
                            BUDGET,MATH_BUDGET,order,protocol,run,dataset)
from .conditional_transport import _row


def outcomes():
    table=defaultdict(list)
    for name in ARMS[1:]:
        if name in COVER:
            plans=[(r["cut"],r["p"]) for r in cover_policy(name)]
        else:
            stride,cdf,_=allocation(name)
            plans=[(stride*(i+1),b-a) for i,(a,b) in enumerate(zip([0.]+cdf,cdf)) if b-a>1.e-10]
        f=0.
        for cut,p in plans:
            table[cut].append((name,p,f+p/2))
            f+=p
        assert abs(f-1.)<1.e-8
    return table


def integrate(rank,task):
    torch.use_deterministic_algorithms(True)
    t=dataset(rank,task=="math")
    path=f"next/unit_integral_{task}.json"
    previous=read(path) if (runtime.ROOT/path).is_file() else []
    data=[]
    for seed in BRANCH:
        part=[r for r in previous if r["seed"]==seed]
        if [r["step"] for r in part]==[0,1,4]:
            data+=part
            continue
        t.reset(seed)
        indices=t.data.order(seed,32*5)
        for i in range(5):
            if i in (0,1,4):
                r=_row(t,seed,i,extra=outcomes)
                data.append(r)
                if rank==1:
                    print(task,seed,i,[(k,round(v["relative_mse"],5))
                                      for k,v in r["methods"].items()],flush=True)
                    runtime.save(path,data)
            if i<4:
                t.update("full",indices[32*i:32*(i+1)],draw_id(seed,i))
    if rank==1:
        runtime.save(path.replace(".json","_environment.json"),dict(**runtime.manifest(),
              task=task,decoder=read("next/challenge_selection.json")))


class TokenPolicy(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_protocol(self):
        path="next/unit_protocol.json"
        data=protocol()
        if (runtime.ROOT/path).exists():
            self.assertEqual(read(path),json.loads(json.dumps(data)))
        else:
            runtime.save(path,data)
        rows=data["orders"]
        self.assertEqual(set(sum([list(zip(r,r[1:])) for r in rows],[])),
                         set(itertools.permutations(METHODS,2)))
        for col in rows+list(zip(*rows)):
            self.assertEqual(sorted(col),sorted(METHODS))
        for k in ARMS[1:]:
            depths=[(j,p) for j,items in outcomes().items() for m,p,_ in items if k==m]
            self.assertAlmostEqual(sum(j*p for j,p in depths),178.20525122407508,places=7)

    def test_branches(self):
        self.test_protocol()
        for task in ("gsm","math"):
            with self.subTest(task=task):
                launch(integrate,task)
                data=read(f"next/unit_integral_{task}.json")
                self.assertEqual([(r["seed"],r["step"]) for r in data],
                                 [(s,j) for s in BRANCH for j in (0,1,4)])
                summary=all_endpoints(data)
                self.assertEqual(set(summary),set(ARMS[1:]))
                for name,x in summary.items():
                    self.assertLess(x["max_leverage"],4.00001)
                    print(task,name,x["mse"],x["mean_lora"]["max_rel"],x["kl_error"],flush=True)
                    if name in ("unit","cover32","robust","transport"):
                        print(name,"conditional gate",x["kl_error"]<1.e-4 and all(
                          x[k]["max_rel"]<.01 and x[k]["min_cos"]>.9999 for k in
                            ("mean_lora","mean_hidden")),flush=True)
                for r in data:
                    a,b=[r["methods"][k]["branches"] for k in ("unit","unitmean")]
                    for x,y in zip(a,b,strict=True):
                        self.assertEqual([x[f] for f in ("end","p","n")],[y[f] for f in ("end","p","n")])
                        if x["end"]<=133:
                            self.assertEqual(x,y)

    def test_speed(self):
        self.test_protocol()
        opts=read("next/challenge_selection.json")["options"]
        path="next/pairs_unit.json"
        launch(timed_pairs,"flash","packed",SPEED,8,list(ARMS),path,dict(joined=4096,options=opts))
        rows=read(path)
        self.assertEqual([(r["seed"],r["group"]) for r in rows],
                         [(s,j) for s in SPEED for j in range(8)])
        for r in rows:
            u={s["variant"]:s for s in r["steps"]}
            a,b=u["unit"],u["unitmean"]
            self.assertEqual(a["tokens"],b["tokens"])
            self.assertEqual([g["ids_sha256"] for g in a["gpus"]],[g["ids_sha256"] for g in b["gpus"]])
            self.assertTrue(all(abs(s["mass"]-1.)<1.e-5 for s in u.values()))
        for name,d in paired(rows).items():
            self.assertEqual(d["position_counts"],[8]*8)
            print(name,d["gain_pct"],d["ci95_pct"],d["candidate_tps"],flush=True)
        self.assertEqual(len([k for k in contrasts(rows) if k.startswith("unit-vs-")]),6)

    def _train(self,math):
        self.test_protocol()
        seeds,prefix,seconds=(MATH_SEEDS,MATH_PREFIX,MATH_BUDGET) if math else (SEEDS,PREFIX,BUDGET)
        launch(run,math)
        for s in seeds:
            verify_warmup(METHODS,s,prefix)
            for name in METHODS:
                r=read(f"next/train/{prefix}{name}-{s}.json")
                self.assertTrue(r["complete"])
                self.assertEqual(r["engine"],"flash")
                self.assertEqual(len(r["updates"]),r["steps"])
                self.assertEqual(r["budget"],seconds)
                t=sum(z["seconds"] for z in r["updates"])
                self.assertTrue(t<=seconds<t+r["lookahead"]["seconds"])
                self.assertEqual(t,r["evals"][0]["train_seconds"])

    def test_train(self):
        self._train(False)

    def test_train_math(self):
        self._train(True)

    def test_students(self):
        tags=["initial"]+[f"{PREFIX}{m}-{s}" for s in SEEDS for m in METHODS]
        launch(evaluate_adapters,tags)
        for tag in tags:
            q=read(f"next/test/{tag}-256.json")
            self.assertEqual(q["n"],1319)
            self.assertEqual(sum(row[2] for row in q["rows"]),q["correct"])

    def test_students_math(self):
        from opd.math_tasks import partition
        from opd.math_report import validate_item
        tags=[f"{MATH_PREFIX}{m}-{s}" for s in MATH_SEEDS for m in METHODS]
        launch(evaluate_math,False,tags)
        labels=[r["label"] for r in partition()[0]["test"]]
        cfg=read("next/math_protocol.json")
        for tag in tags:
            validate_item(tag,cfg,labels)
