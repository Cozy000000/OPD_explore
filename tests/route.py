"""Prospective rule, timing-independent algebra checks and held-out pilot separation."""
import unittest

from opd import route,runtime
from opd.analysis import read
from opd.cross_speed import LABELS,filename
from opd.balance import TIMED,TRIAL
from opd.repeat_trial import SEEDS as CONFIRM


class Rule(unittest.TestCase):
    def test_protocol(self):
        plan=route.protocol()
        path="next/route_protocol.json"
        if (runtime.ROOT/path).exists():
            self.assertEqual(read(path),plan)
        else:
            for k in LABELS:
                self.assertFalse((route.ROOT/(filename(k)+".json")).exists())
                self.assertFalse((route.ROOT/("pilot_route_"+k+".json")).exists())
            runtime.save(path,plan)
        seen=set(TIMED+TRIAL+CONFIRM["gsm"]+CONFIRM["math"])
        self.assertTrue(seen.isdisjoint(route.SEEDS))

        def probe(lens,ms=750.):
            pairs=[dict(ms={"rollout":ms},sequence_lengths=g) for g in (lens[:16],lens[16:])]
            return route.predict([dict(variant="full",limit=256,tokens=sum(lens),seconds=1.,gpus=pairs)])
        self.assertLess(probe([256]*32)["gain"],0.)
        self.assertAlmostEqual(probe([256]*32,1000.)["gain"],0.,places=10)
        self.assertAlmostEqual(probe([120]*32)["gain"],0.,places=10)
        self.assertTrue(probe([50]*31+[256])["candidate"])
        self.assertFalse(probe([50]*31+[256],10.)["candidate"])
