"""Held-out 512-token source trajectories with no checkpoint selection."""
import os
import unittest
import torch
from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd import extrapolation as e


class Transfer(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        spec=e.protocol()
        name="next/extension_protocol.json"
        if (runtime.ROOT/name).is_file():
            self.assertEqual(read(name),spec)
        else:
            self.assertFalse(any((e.ROOT/"train").glob("confirm*.json")))
            self.assertFalse(any(e.ROOT.glob("extension_*_*.json")))
            runtime.save(name,spec)
        # Check the inclusive 1-based cutoffs and disjoint packed-sequence reductions.
        n=torch.tensor([1,132,133,159,160,161,192,256,257,511,512])
        val=torch.randn((int(n.sum()),3),dtype=torch.float32)
        out=e.segments(val,n)
        for row,block in zip(out,val.split(n.tolist())):
            for item,lo,hi in zip(row,(0,*e.ENDS),e.ENDS):
                torch.testing.assert_close(item,block[lo:hi].double().sum(0),rtol=0,atol=1.e-10)
        for task in e.TASKS:
            for source in e.SOURCES:
                raw=read(e.anchor(task,source))
                self.assertGreater(sum(r[3]>256 for r in raw["rows"]),100)

    def _score(self,task,source):
        self.test_0protocol()
        launch(e.run,task,source)
        d,counts,arr=e.validate(task,source)
        print(task,source,len(counts),int(counts.sum()),int(counts[:,4:].sum()),
              max(d["kl_differences"]),d["total_seconds"],flush=True)
        self.assertLess(runtime.bytes_used(),runtime.LIMIT)

    def test_1student_gsm(self):
        self._score("gsm","initial")

    def test_2teacher_gsm(self):
        self._score("gsm","teacher")

    def test_3student_math(self):
        self._score("math","initial")

    def test_4teacher_math(self):
        self._score("math","teacher")

    def test_5tables(self):
        from opd.extension_report import write
        record=write()
        self.assertEqual(record["questions"],2*(1319+1024))
        for k,g in record["groups"].items():
            self.assertEqual(g["questions"],g["segments"]["early"]["questions"])
            self.assertEqual(sum(g["segments"][j]["tokens"] for j in ("early","tail","beyond")),
                             g["segments"]["up_to_512"]["tokens"])
            print(k,g["sign"],g["segments"]["beyond"]["delta"],flush=True)
