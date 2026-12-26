"""Extra equal-time control on the lower-overhead FlashAttention rollout engine."""
import itertools
import os
import unittest
import json
from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.long_run import evaluate_adapters,verify_warmup
from opd.guard_trial import SEEDS,METHODS,PREFIX,order,protocol,run
from opd.time_trial import SECONDS


class Guard(unittest.TestCase):
    def test_protocol(self):
        rows=[order(i) for i in range(len(SEEDS))]
        self.assertEqual(set(sum([list(zip(r,r[1:])) for r in rows],[])),
                         set(itertools.permutations(METHODS,2)))
        for x in rows+list(zip(*rows)):
            self.assertEqual(sorted(x),sorted(METHODS))
        path="next/guard_protocol.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),json.loads(json.dumps(protocol())))
        else:
            runtime.save(path,protocol())

    def test_train(self):
        self.test_protocol()
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(run)
        for s in SEEDS:
            verify_warmup(METHODS,s,PREFIX)
            for name in METHODS:
                r=read(f"next/train/{PREFIX}{name}-{s}.json")
                self.assertTrue(r["complete"])
                self.assertEqual(r["engine"],"flash")
                self.assertEqual(len(r["updates"]),r["steps"])
                t=sum(x["seconds"] for x in r["updates"])
                self.assertLessEqual(t,SECONDS)
                self.assertGreater(t+r["lookahead"]["seconds"],SECONDS)
                self.assertEqual(r["evals"][0]["train_seconds"],t)
                self.assertEqual(r["lookahead"]["seed"],s*100000+2*r["steps"])

    def test_testset(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        tags=["initial"]+[f"{PREFIX}{name}-{s}" for s in SEEDS for name in METHODS]
        launch(evaluate_adapters,tags)
        for tag in tags:
            result=read(f"next/test/{tag}-256.json")
            self.assertEqual(len(result["rows"]),1319)
            self.assertEqual(sum(x[2] for x in result["rows"]),result["correct"])
