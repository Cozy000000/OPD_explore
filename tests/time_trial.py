"""Five new seeds, identical step-time budget and downstream evaluation."""
import unittest
import os

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.long_run import evaluate_adapters, verify_warmup
from opd.time_trial import run,SEEDS,METHODS,SECONDS,tag_for,protocol,SUPPLEMENT


class Trial(unittest.TestCase):
    def test_protocol(self):
        self.assertTrue(set(SEEDS).isdisjoint({7,13,37,19,29,41}))
        self.assertEqual(len(set(SEEDS)),5)
        self.assertEqual(len(set(METHODS)),len(METHODS))
        path="next/budget_protocol.json"
        if (runtime.ROOT/path).is_file():
            import json
            self.assertEqual(read(path),json.loads(json.dumps(protocol())))
        else:
            runtime.save(path,protocol())
        supp=dict(methods=SUPPLEMENT,order="counterbalanced after the 9 original arms",seeds=SEEDS,
                  reason="Separate one-step AdamW experiment justified a follow-up arm",
                  seconds=SECONDS)
        runtime.save("next/budget_supplement.json",supp)

    def test_train(self):
        self.test_protocol()
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(run,SEEDS)
        for seed in SEEDS:
            verify_warmup(METHODS+SUPPLEMENT,seed,"budget-")
            for m in METHODS+SUPPLEMENT:
                row=read(f"next/train/{tag_for(m,seed)}.json")
                self.assertTrue(row["complete"])
                self.assertEqual(row["steps"],len(row["updates"]))
                self.assertGreater(row["steps"],row["warmup"])
                seconds=sum(u["seconds"] for u in row["updates"])
                self.assertLessEqual(seconds,SECONDS)
                self.assertGreater(seconds+row["lookahead"]["seconds"],SECONDS)
                self.assertEqual(row["evals"][0]["train_seconds"],seconds)
                self.assertEqual(row["lookahead"]["seed"],seed*100000+2*row["steps"])

    def test_testset(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        tags=["initial"]+[tag_for(m,s) for s in SEEDS for m in METHODS+SUPPLEMENT]
        launch(evaluate_adapters,tags)
        for tag in tags:
            r=read(f"next/test/{tag}-256.json")
            self.assertEqual(r["n"],1319)
            self.assertEqual(sum(x[2] for x in r["rows"]),r["correct"])
