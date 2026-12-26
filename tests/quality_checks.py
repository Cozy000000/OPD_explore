import unittest
from opd.quality import answer,TEST
import json


class Scoring(unittest.TestCase):
    def test_answer(self):
        cases={"#### 7 and 33":7., "Answer = -13,250.5.":-13250.5, "":None,
               "First 6, then 72.":72., "no prediction":None}
        for text,value in cases.items():
            self.assertEqual(answer(text),value)
        rows=[json.loads(s) for s in TEST.read_text().splitlines()]
        self.assertEqual(len(rows),1319)
        self.assertTrue(all(answer(r["answer"]) is not None for r in rows))
