"""Out-of-distribution schedules on new draws, no extra checkpoint downloads."""
import unittest
from opd.analysis import read
from opd.distributed import launch
from opd.online_run import timed_pairs


class Transfer(unittest.TestCase):
    def run_case(self,label,scenario,arms,engine="fast",blocks=4):
        file=f"next/pairs_{label}.json"
        launch(timed_pairs,engine,"packed",(131,151,163),blocks,arms,file,scenario)
        rows=read(file)
        self.assertEqual(len(rows),3*blocks)
        self.assertTrue(all(r["prefix_match"] for r in rows))

    def test_grid(self):
        self.run_case("grid",{},["full","grid2","grid4","fitted","exact_160","shared_128"],
                      blocks=6)

    def test_allocation(self):
        file="next/pairs_allocation.json"
        arms=["full","power","transport","matched","lowvar","quick"]
        launch(timed_pairs,"fast","packed",(173,181,197,223,241,269),6,arms,file)
        rows=read(file)
        self.assertEqual(len(rows),36)
        for block in rows:
            a={s["variant"]:s for s in block["steps"]}
            self.assertEqual(a["transport"]["scheduled_cut"],a["matched"]["scheduled_cut"])
            self.assertEqual([g["ids_sha256"] for g in a["transport"]["gpus"]],
                             [g["ids_sha256"] for g in a["matched"]["gpus"]])
            for k in ("transport","lowvar","quick"):
                self.assertLessEqual(a["full"]["tokens"]*max(g["max_weight"] for g in a[k]["gpus"]),4.00001)

    def test_adaptive(self):
        from opd.online import SPECTRAL,risk_schedule
        from opd.spectral import integrate
        file="next/pairs_adaptive.json"
        arms=["full","power","transport","spectral","adaptive","guarded"]
        launch(timed_pairs,"fast","packed",(293,313,331,349,359,383),6,arms,file)
        rows=read(file)
        self.assertEqual(len(rows),36)
        for block in rows:
            a={s["variant"]:s for s in block["steps"]}
            lengths=sum([g["sequence_lengths"] for g in a["full"]["gpus"]],[])
            for name in SPECTRAL:
                c=risk_schedule(name)
                b=a[name]
                choices=integrate(lengths,c["cuts"],c["rho"],c["cap"],adaptive=c["adaptive"])
                predicted=next(r for r in choices if r.cdf>b["u"])
                self.assertEqual(predicted.cut,b["stop"]["cut"])
                self.assertEqual(predicted.seen,b["tokens"])
                self.assertAlmostEqual(predicted.mass,b["stop"]["mass"])
                self.assertLessEqual(sum(lengths)*max(g["max_weight"] for g in b["gpus"]),4.00001)

    def test_longer(self):
        self.run_case("longer",dict(limit=512),["full","exact_160","exact_256","exact_320"])

    def test_code(self):
        self.run_case("code",dict(data="mbpp"),["full","exact_128","exact_160","fitted"])

    def test_large_teacher(self):
        self.run_case("large_teacher",dict(teacher="Qwen3-14B"),
                      ["full","exact_160","exact_128","fitted"])

    def test_large_student(self):
        self.run_case("large_student",dict(student="Qwen3-4B-Instruct-2507"),
                      ["full","exact_160"],engine="original")
