"""Record the secondary tail comparison before either new set of model fits."""
import unittest

from opd import runtime
from opd.analysis import read
from opd.tail_effect import protocol,signs,holm,headtail


class Tail(unittest.TestCase):
    def test_protocol(self):
        path="next/tail_protocol.json"
        plan=protocol()
        if (runtime.ROOT/path).exists():
            self.assertEqual(read(path),plan)
        else:
            for prefix in ("unit-","unitmath-"):
                self.assertFalse(any((runtime.ROOT/"next/train").glob(prefix+"*.json")))
            runtime.save(path,plan)
        self.assertEqual(signs([-1.]*6)["p"],.03125)
        self.assertEqual(signs([1.,-1.,0.])["p"],1.)
        self.assertEqual(signs([0.]*6)["p"],1.)
        self.assertEqual(holm(dict(a=.03125,b=.03125)),dict(a=.0625,b=.0625))
        self.assertEqual(holm(dict(a=.03125,b=.625)),dict(a=.0625,b=.625))
        ex=dict(fixed_tokens=10,tail_tokens=3,fixed_kl=.13,tail_kl=.2,kl=.3,answer_nll=1.)
        self.assertAlmostEqual(headtail(ex)["early"],.1)
