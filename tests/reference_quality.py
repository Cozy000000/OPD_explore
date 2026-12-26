"""Reference-format sensitivity plus a separate teacher baseline."""
import os
import unittest

from opd.analysis import read
from opd.distributed import launch
from opd.reference_study import teacher,panels
from opd.next_report import PANELS


class References(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_teacher(self):
        launch(teacher)
        r=read("next/test/teacher-256.json")
        self.assertEqual(len(r["rows"]),1319)
        self.assertEqual(r["correct"],sum(x[2] for x in r["rows"]))

    def _run(self,panel_names):
        tags=[]
        for label in panel_names:
            prefix,arms,seeds=PANELS[label]
            tags+=[f"{prefix}{m}-{s}" for s in seeds for m in arms]
        launch(panels,tags)
        rows=read("next/reference_diagnostics.json")
        for tag in tags:
            r=rows[tag]
            self.assertEqual(r["raw"]["tokens"],r["markup"]["tokens"]+r["unmarked"]["tokens"])
            self.assertGreater(r["clean"]["tokens"],0)
            self.assertEqual(r["adapter"],read(f"next/train/{tag}.json")["adapter"])

    def test_first(self):
        self._run(("exploratory",))

    def test_complete(self):
        self._run(tuple(PANELS))
