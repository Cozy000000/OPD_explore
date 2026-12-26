import json
import os
import unittest
from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.decode_ladder import MODES,TASKS,protocol,run,summarize


class Attribution(unittest.TestCase):
    def test_protocol(self):
        x=protocol()
        self.assertEqual(x["options"]["tinygroup"],
                         dict(read("next/compact_selection.json")["options"],parallel="adapter"))
        for r in x["orders"]+list(zip(*x["orders"])):
            self.assertEqual(sorted(r),sorted(MODES))
        path="next/ladder_protocol.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),json.loads(json.dumps(x)))
        else:
            runtime.save(path,x)

    def test_wall(self):
        self.test_protocol()
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        data={}
        for name in TASKS:
            with self.subTest(name=name):
                launch(run,name)
                data[name]=summarize(read(f"next/ladder_{name}.json"))
                runtime.save("next/ladder_summary.json",data)
                for m,v in data[name].items():
                    print(name,m,v,flush=True)
                    if v["matched"]!=36:
                        self.assertNotIn("overall",v)
        self.assertEqual(len(data),2)
