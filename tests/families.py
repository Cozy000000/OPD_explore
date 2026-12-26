"""Synthetic checks for dependence-safe reporting across all 20 sign tests."""
import copy
import unittest

from opd.families import collect,section
from opd.next_report import mdtable
from opd.tail_effect import signs
from opd.study_check import tests_of_sign


def test_data():
    d=dict(tails={},repeat={"groups":{}},extension={"groups":{}},
           rescale={},positive={"branch":{}},floor_fit={"groups":{}},service={"tasks":{}})
    d["deployment"]={"tasks":{}}
    for task,arm in [("gsm","unit"),("math","math_unit")]:
        short=[-1.]*6
        d["tails"][arm]=[dict(summary=dict(tail=dict(delta_per_seed=short)),
                                 sign=dict(signs(short),holm=0.0625))]
        long=[-1.]*12
        def stats(n):
            return dict(signs(long),holm=n/2048)
        def row():
            return dict(tail_kl=dict(delta_per_seed=long),tail_sign=stats(4))
        d["repeat"]["groups"][task]=dict(comparisons={k+"-vs-unitmean":row() for k in ("unit","l2")})
        for origin in ("initial","teacher"):
            d["extension"]["groups"][task+"_"+origin]=dict(task=task,source=origin,sign=stats(4),
                segments=dict(beyond=dict(per_seed=long)))
        d["rescale"][task]=dict(change=dict(seed_deltas=long,sign=stats(2)))
        d["deployment"]["tasks"][task]=dict(fixed_kl=dict(delta_per_seed=long),sign=stats(2))
        d["positive"]["branch"][task]=dict(delta=long,sign=stats(2))
        d["service"]["tasks"][task]=dict(arms={"vllm-l2":dict(by_seed=long)},sign=stats(2))
        d["floor_fit"]["groups"][task]=dict(comparisons=dict(posmean=dict(
            tail_kl=dict(delta_per_seed=long),sign=stats(2))))
    return d


class Broad(unittest.TestCase):
    def test_adjust(self):
        d=test_data()
        y=collect(d)
        self.assertEqual(y["local"],18)
        self.assertEqual(y["joint"],18)
        self.assertEqual(len(y["rows"]),20)
        self.assertEqual({x["holm20"] for x in y["rows"]},{20/2048,.0625})
        self.assertTrue("合并" in "".join(section(y,mdtable)))
        tests_of_sign([(x["id"],[-1.]*x["seeds"],dict(x,holm=x["holm20"])) for x in y["rows"]])
        for key in ("p","holm","lower","ties"):
            f=copy.deepcopy(d)
            f["positive"]["branch"]["math"]["sign"][key]+=1
            with self.assertRaises(AssertionError):
                collect(f)

    def test_ties_and_reversal(self):
        d=test_data()
        a=d["rescale"]["gsm"]["change"]
        a.update(seed_deltas=[0]*12,sign=dict(signs([0]*12),holm=1.))
        b=d["rescale"]["math"]["change"]
        b.update(seed_deltas=[1]*12,sign=dict(signs([1]*12),holm=2/2048))
        y=collect(d)
        self.assertEqual(y["joint"],17)
        self.assertEqual(y["local"],17)
        pair=[x for x in y["rows"] if x["family"]=="duration"]
        self.assertEqual(pair[0]["ties"],12)
        self.assertEqual(pair[0]["holm20"],1.)
        self.assertEqual(pair[1]["higher"],12)
