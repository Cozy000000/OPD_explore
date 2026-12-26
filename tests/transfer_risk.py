"""Run the pre-fitted allocation on other questions and model sizes without refitting."""
import os
import unittest
import math

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.online_stats import all_endpoints
from opd.risk_report import comparisons
from .risk_gpu import integrate,BRANCH_SEEDS


class Transfer(unittest.TestCase):
    def test_generalization(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        results={}
        for name in ("code","math","large_teacher","large_student"):
            with self.subTest(workload=name):
                launch(integrate,name)
                data=read(f"next/conditional_guard_{name}.json")
                self.assertEqual(len(data),18)
                self.assertEqual([(r["seed"],r["step"]) for r in data],
                                 [(s,j) for s in BRANCH_SEEDS for j in (0,1,4)])
                summary=all_endpoints(data)
                self.assertEqual(len(summary),10)
                for method,x in summary.items():
                    self.assertGreaterEqual(x["mse"],0.)
                    self.assertTrue(math.isfinite(x["mse"]))
                    self.assertLess(x["max_leverage"],4.00001)
                checks={k:(r["kl_error"]<1.e-4 and all(r[z]["max_rel"]<.01 and
                        r[z]["min_cos"]>.9999 for z in ("mean_lora","mean_hidden")))
                        for k,r in summary.items() if k in ("robust","minimax","spectral","transport")}
                results[name]=dict(checks=checks,methods=summary,comparisons=comparisons(data))
                runtime.save("next/risk_transfer.json",results)
                print(name,checks,[(k,round(v["mse"],4)) for k,v in summary.items()],flush=True)
        self.assertEqual(len(results),4)
