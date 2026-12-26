"""Five transfer settings, always checkpoint 160, two real stopping outcomes per update."""
import os
import unittest

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.integrated import SCENARIOS,run,summary


class Workload(unittest.TestCase):
    def test_cases(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        values={}
        for label in SCENARIOS:
            with self.subTest(case=label):
                launch(run,label)
                rows=read(f"next/integral/{label}.json")
                r=summary(rows)
                values[label]=r
                runtime.save("next/integrated.json",values)
                print(label,r,flush=True)
                self.assertTrue(r["min_cos"]>0.)
                self.assertEqual(r["n"],36)
                self.assertTrue(all(s["prefix"] for s in rows))
