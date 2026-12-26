"""No fitted thresholds. The same timing seeds as the matched four-stop microstudy."""
import os
import unittest
import torch

from opd import runtime,balance,cross_speed as c
from opd.analysis import read
from opd.distributed import launch
from opd.math_run import trainer
from opd.transfer import Transfer
from opd.online_run import timed_pairs


def build(rank,engine,packing,settings):
    torch.use_deterministic_algorithms(True)
    if settings.get("data")=="integer":
        return trainer(rank,settings["options"])
    return Transfer(rank,engine,packing,settings)


class TransferTiming(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_protocol(self):
        path="next/cross_protocol.json"
        data=c.protocol()
        if (runtime.ROOT/path).exists():
            self.assertEqual(read(path),data)
        else:
            for k in c.EXTRA:
                self.assertFalse((c.ROOT/(c.filename(k)+".json")).exists())
            runtime.save(path,data)
        for r in (.7,.95,1.):
            x=c.margin(r,1.,r*.75)
            self.assertAlmostEqual(r*(1.+x)/(r*.75+x),1.05)
            self.assertGreater(x,0)
        self.assertLess(c.margin(.9,1.,.9),0)

    def test_matched(self):
        self.test_protocol()
        self.assertTrue((c.ROOT/"balance_speed_environment.json").is_file())
        for k,config in c.protocol()["configs"].items():
            with self.subTest(task=k):
                path="next/"+c.filename(k)+".json"
                launch(timed_pairs,config["engine"],"packed",balance.TIMED,6,
                       list(balance.T_SPEED),path,config,build,k)
                v=c.metrics(path)
                x=v["all"]["l2"]
                print(k,x["base_tps"],x["candidate_tps"],x["gain_pct"],x["ci95_pct"],v["cost_ms"],flush=True)
                self.assertEqual(x["pairs"],48)
        self.assertEqual(set(c.snapshot()),set(c.LABELS))
