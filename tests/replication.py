"""Independent reproduction of the four-microbatch training protocol with two controls."""
from collections import Counter
import unittest
from opd import retake_plan as p,retake_worker as w,runtime
from opd.analysis import read


class Fresh(unittest.TestCase):
    def test_0protocol(self):
        from opd import retake_trial,accum_plan,cap_plan
        from opd.online import Frontier
        pre=p.protocol()
        self.assertTrue(read("next/accum_train/summary.json")["runs"]==48)
        self.assertEqual(len(set(sum(p.SEEDS.values(),[]))),24)
        for old in (accum_plan,cap_plan):
            self.assertTrue(set(sum(old.SEEDS.values(),[])).isdisjoint(sum(p.SEEDS.values(),[])))
        for k in range(3):
            for slot in range(4):
                self.assertEqual(Counter(p.order(i)[slot] for i in range(k,12,3)),Counter(p.ARMS))
        for group in p.SEEDS.values():
            for seed in group:
                for j in range(p.STEPS):
                    for arm in p.ARMS:
                        values=p.choices(seed,j,arm)
                        cuts=p.cuts(values)
                        self.assertEqual(len(cuts),4)
                        if arm=="full":
                            self.assertEqual(cuts,[256]*4)
                            self.assertFalse(Frontier("full",seed,0).cuts)
                        else:
                            self.assertEqual(cuts,[Frontier("l2",seed,0,u=v).target for v in values])
                        if arm=="stratified":
                            self.assertIn(sum(cuts),(712,713))
                            self.assertEqual(cuts.count(256),1)
                        if arm=="cap836":
                            self.assertLessEqual(sum(cuts),836)
        for key,value in pre["code"].items():
            self.assertEqual(runtime.digest(runtime.PROJECT/f"opd/{key}.py"),value,key)
        if (runtime.ROOT/p.PROTO).exists():
            self.assertEqual(pre,read(p.PROTO))
        else:
            self.assertFalse(any(p.ROOT.glob("*/*.json")))
            runtime.save(p.PROTO,pre)

    def test_1a(self):
        w.launch("gsm",0)

    def test_1b(self):
        w.launch("math",0)

    def test_1c(self):
        w.launch("gsm",1)

    def test_1d(self):
        w.launch("math",1)

    def test_1e(self):
        w.launch("gsm",2)

    def test_1f(self):
        w.launch("math",2)

    def test_1g(self):
        w.launch("gsm",3)

    def test_1h(self):
        w.launch("math",3)

    def test_2gsm(self):
        w.launch("gsm",4)

    def test_3math(self):
        w.launch("math",4)

    def test_4results(self):
        from opd import retake_results as a
        result,steps=a.aggregate()
        self.assertEqual(result["runs"],96)
        self.assertEqual(result["updates"],9600)
        self.assertEqual(result["micro"],38400)
        self.assertEqual(result["answers"],48*(1319+1024))
        a.export(result,steps)
        for task,x in result["tasks"].items():
            for group in (p.QUALITY,p.PERF):
                for ref,method,key in group:
                    z=x["comparisons"][f"{method}-vs-{ref}"][key]
                    print(task,ref,method,key,z["delta"],z["sign"]["holm"],z.get("confirmed"),flush=True)
