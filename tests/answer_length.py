"""Additional paired checks on both caps drawn from the same long rollout."""
import unittest

from opd import runtime,answer_length as p,direction_plan as train
from opd.analysis import read


class Sensitivity(unittest.TestCase):
    def test_0protocol(self):
        spec=p.protocol()
        self.assertEqual(len(spec["prior"]),74)
        self.assertEqual(len(set(spec["seeds"]["math"])),12)
        for i in range(12):
            for m in train.ARMS:
                q=read(train.path("math",i,m,"score"))
                self.assertEqual(runtime.digest(runtime.ROOT/q["adapter"]["path"]),q["adapter"]["sha256"])
        if (runtime.ROOT/p.PROTOCOL).exists():
            self.assertEqual(read(p.PROTOCOL),spec)
        else:
            self.assertFalse(list((runtime.ROOT/p.ROOT).glob("*-*.json")))
            runtime.save(p.PROTOCOL,spec)

    def test_1answer(self):
        p.launch()

    def test_2results(self):
        from opd import answer_results as r
        x=r.analyze()
        self.assertEqual(x["new_answers"],73728)
        self.assertEqual(x["pairs"],84348)
        self.assertEqual(len(x["adjusted"]),6)
        r.export(x)
        print(x["checked"],x["adjusted"])
        for k,v in x["tasks"].items():
            print(k,v["contrasts"]["forward"],flush=True)
