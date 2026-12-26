"""Independent speed challenge using the faster trajectory-preserving live decoder.

All six arms share this decoder. Selection uses only previous dense-pair results.
The two-ended correction must also face uncorrected deterministic truncation.
"""
import os
import json
import unittest

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.online_run import timed_pairs
from opd.online_stats import paired,contrasts

SEEDS=(1601,1613,1627,1637,1657,1669,1693,1709,1723,1741,1753,1777)
ARMS=("full","exact_160","fixed_160","power","transport","robust")


def protocol():
    return dict(seeds=SEEDS,blocks=6,arms=ARMS,packing="packed",engine="flash",length=256,
        choose="higher previous full-step paired gain of active and compact after bitwise match",
        compare=["exact_160 vs full","exact_160 vs fixed_160","robust vs full",
                 "robust vs power","robust vs transport","robust vs exact_160"],
        timing="same decoder, full online two-rank wall time, actual supervised tokens only",
        policy="comparison of stochastic rules only; this does not change any dense speed gate",
        files={k:runtime.digest(runtime.ROOT/f"next/{k}.json") for k in ("minimax","transport")})


def choose():
    candidates={}
    for k in ("active","compact"):
        r=read(f"next/{k}_summary.json")
        trials=read(f"next/{k}_pairs.json")
        assert len(trials)==r["pairs"] and r["engine"]=="flash" and r["width"]==4096
        if r["max_rel"]==0 and all(row["match"] and row["grad"]["rel_l2"]==0 and
               row[k]["state_sha256"]==row["flash"]["state_sha256"] and row[k]["kl"]==row["flash"]["kl"]
               for row in trials):
            candidates[k]=r
    name=max(candidates,key=lambda k:candidates[k]["gain_pct"])
    best=candidates[name]
    return dict(name=name,options=dict(best["options"],parallel=best["parallel"]),
                prior_gain={k:r["gain_pct"] for k,r in candidates.items()})


class Challenge(unittest.TestCase):
    def test_protocol(self):
        path="next/challenge_protocol.json"
        p=protocol()
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),json.loads(json.dumps(p)))
        else:
            runtime.save(path,p)

    def test_run(self):
        self.test_protocol()
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        cfg=choose()
        path="next/challenge_selection.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),cfg)
        else:
            runtime.save(path,cfg)
        file="next/pairs_challenge.json"
        spec=dict(joined=4096,options=cfg["options"])
        launch(timed_pairs,"flash","packed",SEEDS,6,list(ARMS),file,spec)
        rows=read(file)
        self.assertEqual([(v["seed"],v["group"]) for v in rows],
                         [(s,i) for s in SEEDS for i in range(6)])
        r=paired(rows)
        self.assertEqual(set(r),set(ARMS))
        for k,v in r.items():
            self.assertEqual(v["position_counts"],[12]*6)
            print(k,v["gain_pct"],v["ci95_pct"],v["candidate_tps"],flush=True)
        others=contrasts(rows)
        for key in protocol()["compare"]:
            if key.endswith(" vs full"):
                continue
            self.assertIn(key.replace(" vs ","-vs-"),others)
        self.assertEqual(read("next/pairs_challenge_environment.json")["scenario"]["options"],cfg["options"])
