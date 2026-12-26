import unittest

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.online_run import timed_pairs
from opd.pilot_analysis import screen


class Comparisons(unittest.TestCase):
    def test_initial(self):
        pilot=read("next/pilot.json")
        self.assertEqual(len(pilot),24)
        results = screen(pilot)
        self.assertLess(max(row["max_bias"] for row in results),1e-12)
        runtime.save("next/screen.json",results)
        name="next/paired_original.json"
        launch(timed_pairs,"original","padded",(7,13,37),4,
               ["full","exact_128","exact_160","iid_128"],name)
        self.assertEqual(len(read(name)),12)

    def test_fast(self):
        name="next/paired_fast.json"
        launch(timed_pairs,"fast","packed",(7,13,37,53,79,101),8,
               ["full","exact_128","exact_160","iid_128"],name)
        self.assertEqual(len(read(name)),48)
