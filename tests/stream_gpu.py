"""Six-GPU training trials with observed release times and a frozen schedule."""
import unittest

from opd import runtime,stream_plan as p,stream_worker
from opd.analysis import read


class Stream(unittest.TestCase):
    def test_0protocol(self):
        from opd import stream_trial
        self.assertEqual(p.STEPS,100)
        self.assertEqual(len(set(sum([list(x) for x in (*p.SEEDS.values(),*p.PILOTS.values())],[]))),24)
        self.assertEqual(read(p.ROOT/"cpu_prefix.json")["checked"],128)
        self.assertEqual(read(p.ROOT/"cpu_plan.json")["optima"],200)
        self.assertEqual(read(p.ROOT/"cpu_packet.json")["mirrored"],100)
        spec=p.protocol()
        if (runtime.ROOT/p.PROTO).is_file():
            self.assertEqual(read(p.PROTO),spec)
        else:
            self.assertFalse(any(p.ROOT.glob("pilot_*.json")))
            self.assertFalse(any(p.ROOT.glob("run_*.json")))
            runtime.save(p.PROTO,spec)

    def test_1gsm_pilot(self):
        stream_worker.launch("gsm",-1)

    def test_2math_pilot(self):
        stream_worker.launch("math",-1)

    def test_3freeze(self):
        design=p.select()
        if (runtime.ROOT/p.DESIGN).is_file():
            self.assertEqual(read(p.DESIGN),design)
        else:
            self.assertFalse(any(p.ROOT.glob("run_*.json")))
            runtime.save(p.DESIGN,design)
        for key,d in design["tasks"].items():
            self.assertEqual(d["enumerated"],386)
            print(key,d["cuts"],d["critical_ms"],d["post_ms"],d["regular_ms"],flush=True)

    def test_4gsm_first(self):
        stream_worker.launch("gsm",0)

    def test_5math_first(self):
        stream_worker.launch("math",0)

    def test_6gsm_second(self):
        stream_worker.launch("gsm",1)

    def test_7math_second(self):
        stream_worker.launch("math",1)

    def test_8results(self):
        from opd import stream_results as s
        data=s.summary()
        s.export(data)
        for key,x in data["tasks"].items():
            print(key,x["checks"],x["comparisons"][0],x["validation"],flush=True)
            self.assertEqual(x["checks"]["mirrors"],p.STEPS*6)
            self.assertEqual(x["checks"]["paired"],p.HOLD*6)
            self.assertEqual(x["checks"]["stable"],p.STEPS*6)
