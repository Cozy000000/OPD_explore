"""Reconstruct whole-panel summaries. A partial snapshot must identify itself."""
import unittest
from opd import runtime
from opd.next_report import write,ROOT,WORK


class Results(unittest.TestCase):
    def test_snapshot(self):
        d=write()
        print(d["status"],flush=True)
        self.assertEqual(d["paired"]["paired_fast"]["full"]["pairs"],48)
        self.assertEqual(d["conditional"]["160"]["batches"],6)
        text=(ROOT/"report.md").read_text()
        self.assertIn("阶段报告" if not d["complete"] else "全部核心面板完成",text)
        self.assertTrue((ROOT/"summary.json").stat().st_size>1024)
        if not d["complete"]:
            import re
            page=(ROOT/"START_HERE.md").read_text()
            self.assertIn("阶段报告",page)
            for path in re.findall(r"\]\(([^:)]+)\)",page):
                self.assertTrue((ROOT/path).is_file(),path)
        self.assertLess(runtime.bytes_used(),runtime.LIMIT)

    def test_final(self):
        d=write()
        self.assertTrue(d["complete"])
        self.assertEqual(set(d["paired"]),set(WORK))
        self.assertEqual(len(d["panels"]),5)
        for p in d["panels"].values():
            self.assertEqual(p["questions"]["initial"]["n"],1319)
        self.assertEqual(len(d["endpoints"]),8)
        self.assertEqual(len(d["guard_audit"]),10)
        self.assertEqual(len(d["risk_transfer"]),4)
        self.assertTrue(d["math_transfer"]["complete"])
        self.assertTrue(d["math_unit"]["complete"])
        self.assertTrue(d["balance"]["complete"])
        self.assertTrue(d["repeat"]["complete"])
        self.assertTrue(d["positive"]["complete"])
        self.assertTrue(d["floor_fit"]["complete"])
        self.assertTrue(d["accumulation"]["complete"])
        self.assertTrue(d["decoder_confirmation"]["complete"])
        self.assertTrue(d["deployment"]["complete"])
        self.assertTrue(d["longmath"]["complete"])
        self.assertEqual(set(d["host_load"]),{"gsm","math"})
        self.assertEqual(len(d["extended_signs"]["rows"]),22)
        self.assertEqual(len(d["common_prefix"]),2)
        self.assertTrue(d["service"]["complete"])
        self.assertEqual(d["shrink"]["blocks"],96)
        self.assertEqual(d["shrink"]["updates"],1152)
        self.assertEqual(d["atomic"]["updates"],1536)
        self.assertEqual(d["atomic"]["benchmarks"],1176)
        self.assertEqual(d["head_probe"]["cases"],72)
        self.assertEqual(len(d["checkpoints"]),4)
        self.assertEqual(d["stream"]["calls"],5040)
        self.assertEqual(d["stream"]["fits"],36)
        self.assertEqual((d["dual"]["states"],d["dual"]["calls"]),(576,3456))
        self.assertEqual((d["targets"]["states"],d["targets"]["calls"]),(1152,6912))
        self.assertEqual((d["replica"]["cases"],d["replica"]["calls"]),(192,6912))
        self.assertEqual(tuple(d["contraction"][k] for k in ("states","calls","fits","updates","answers")),
                         (576,3456,72,7200,84348))
        self.assertEqual(tuple(d["widths"][k] for k in ("states","calls","probes","link_calls")),
                         (1152,6912,3456,17280))
        self.assertEqual(d["directions"]["training_steps"],14400)
        self.assertEqual(d["answer_length"]["new_answers"],73728)
        self.assertEqual(d["directions"]["fits"],72)
        self.assertEqual(d["accum_train"]["runs"],48)
        self.assertEqual(d["accum_train"]["micro"],19200)
        self.assertEqual(d["caps"]["trials"],4320)
        self.assertEqual(tuple(d["replication"][k] for k in ("runs","updates","micro","answers")),
                         (96,9600,38400,112464))
        self.assertEqual(len(d["rescale"]),2)
        self.assertEqual(len(d["extension"]["groups"]),4)
        self.assertEqual(len(d["tails"]),4)
        self.assertEqual(len(d["math_transfer"]["questions"]["contrasts"]),5)
