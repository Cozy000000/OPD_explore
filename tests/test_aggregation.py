import unittest

import numpy as np

from opd.analysis import effect, gate_arrays, paired_summary, resamples


class Metrics(unittest.TestCase):
    def test_use_sum_not_mean_ratios(self):
        draws = resamples([1, 2], 1000)
        scores = effect([[20, 1], [10, 2]], [[20, .5], [10, 2]], draws)
        self.assertAlmostEqual(scores["base_tps"], 10)
        self.assertAlmostEqual(scores["candidate_tps"], 12)
        self.assertAlmostEqual(scores["gain_pct"], 20)
        self.assertTrue(np.array_equal(draws, resamples([1, 2], 1000)))

    def test_reject_unmatched_data(self):
        steps = [dict(tokens=n, oracle=o, fixed=False, seconds=1)
                 for n, o in zip([7, 7, 8, 7], [False, True, True, False])]
        with self.assertRaises(ValueError):
            gate_arrays([{"steps": steps}])
        with self.assertRaises(ValueError):
            paired_summary([{"steps": [dict(variant="A", tokens=3, fixed=True, oracle=False)]}], "A")
        a = dict(variant="A", tokens=3, fixed=False, oracle=False)
        b = dict(a, variant="B")
        with self.assertRaises(ValueError):
            paired_summary([{"steps": [a,b]}, {"steps": [a]}], "A")

    def test_paired_seeds(self):
        draws = resamples([7, 7, 13, 13, 37, 37], 200)
        self.assertEqual(draws.shape, (200, 6))
        np.testing.assert_array_equal(draws[:, ::2]//2, draws[:, 1::2]//2)
