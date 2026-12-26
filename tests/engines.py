"""Validate the calibrated stopping rules with the faster live-cache decoder."""
import os
import unittest

from opd import runtime
from opd.analysis import read
from opd.online_run import timed_pairs
from opd.distributed import launch
from opd.engine_study import best_width,run_strict
from opd.long_run import SEEDS
from opd.online_stats import paired


class Engines(unittest.TestCase):
    def test_fastest(self):
        width=best_width()
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        seeds=(659,691,709,743,751,769)
        arms=["full","exact_160","power","transport","adaptive","adam_160"]
        path="next/pairs_live.json"
        launch(timed_pairs,"flash","packed",seeds,6,arms,path,{"joined":width})
        r=read(path)
        self.assertEqual(len(r),36)
        for block in r:
            s={a["variant"]:a for a in block["steps"]}
            self.assertEqual(s["adam_160"]["tokens"],s["exact_160"]["tokens"])
            self.assertEqual([g["ids_sha256"] for g in s["adam_160"]["gpus"]],
                             [g["ids_sha256"] for g in s["exact_160"]["gpus"]])
        summary=paired(r)
        print("Live",width,[(k,v["gain_pct"],v["ci95_pct"]) for k,v in summary.items()],flush=True)

    def test_strict(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        runs=[("trim","fast",read("next/trim_summary.json")["tile"],4096,{})]
        # Select the fastest passing combination without inspecting training quality.
        short=[]
        for name in ("join","parallel","thin","active"):
            if (runtime.ROOT/f"next/{name}_summary.json").exists():
                d=read(f"next/{name}_summary.json")
                if d["ci95_pct"][0]>=5:
                    short.append((d["gain_pct"],name,d))
        if short:
            _,label,d=max(short)
            options=dict(d.get("options",{}))
            if d.get("parallel"):
                options.update(parallel=d["parallel"])
            runs.append((label,"flash",None,d["width"],options))
        for mode,engine,tile,width,options in runs:
            launch(run_strict,mode,engine,tile,width,options)
            for seed in SEEDS:
                r=read(f"next/strict/{mode}-{seed}.json")
                self.assertTrue(r["complete"])
                self.assertEqual(len(r["steps"]),100)
                self.assertTrue(all(s["match"] for s in r["steps"]))
                self.assertEqual([x["updates"] for x in r["evals"]],[25,50,75,100])
