import os
import unittest
from opd import service_repeat as s,runtime
from opd.analysis import read
from opd.distributed import launch


class Replay(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        if (runtime.ROOT/s.SPEC).is_file():
            self.assertEqual(read(s.SPEC),s.protocol())
        else:
            runtime.save(s.SPEC,s.protocol())

    def test_1worker(self):
        self.test_0protocol()
        launch(s.run)
        d=s.snapshot()
        self.assertEqual(len(d["counts"]),6)
        print(d,flush=True)
