"""Exhaustively integrate out all possible cutoff decisions on small batches."""
import itertools
import os
import unittest
import numpy as np

from opd import runtime
from opd.horizon import Horizon, enumerate_stops


class HorizonProperties(unittest.TestCase):
    def test_all_completions(self):
        count = 0
        errors = dict(sum_one=0., coefficient=0., variance=0., envelope=0.)
        for limit in (2,3,4,5,6):
            for batch in (1,2,3,4):
                for lengths in itertools.product(range(1,limit+1), repeat=batch):
                    pos = np.array([j for l in lengths for j in range(1,l+1)])
                    grids = [(list(range(1, limit+1)), 1.)]
                    grids += [([j,limit],cap) for j in range(1,limit) for cap in (1.,.6)]
                    for grid,cap in grids:
                        stops = list(enumerate_stops(lengths,[True]*batch,grid,limit,cap))
                        w = np.array([[r.coeff(j) if j <= r.cut else 0. for j in pos] for r in stops])
                        prob = np.array([r.mass for r in stops])
                        self.assertGreaterEqual(float(w.min()),0.)
                        errors['sum_one']=max(errors['sum_one'], float(abs(w.sum(1)-1).max()),
                                              abs(float(prob.sum())-1.))
                        errors['coefficient']=max(errors['coefficient'],
                                                  float(abs(prob@w-1/len(pos)).max()))
                        if cap==1.:
                            for r in stops:
                                errors['envelope']=max(errors['envelope'], abs(r.cdf-r.seen/r.upper))
                        if len(stops)==2:
                            target = prob[0]/prob[1]*np.square(w[0]-1/len(pos)).sum()
                            got = prob @ np.square(w-1/len(pos)).sum(axis=1)
                            errors['variance']=max(errors['variance'], abs(float(got)-target))
                        count += 1
        self.assertLess(max(errors.values()),1e-12)
        print("Frontier cases", count, errors, flush=True)
        if runtime.ROOT.exists() and os.access(runtime.ROOT,os.W_OK):
            runtime.save("next/theory.json",dict(cases=count,errors=errors))

    def test_edges(self):
        s = Horizon(6)
        a = s.observe(2,4,2)
        b = s.observe(4,8,2)
        c = s.observe(6,12,0)
        self.assertAlmostEqual(a.cdf,1/3)
        self.assertEqual(b.old,0.)
        self.assertEqual(c.old,0.)
        with self.assertRaises(ValueError):
            s.observe(6,12,0)
        with self.assertRaises(ValueError):
            list(enumerate_stops([1],[False],[1,2],2))
        s = Horizon(8)
        s.observe(3,5,1)
        with self.assertRaises(ValueError):
            s.observe(6,8,1,.1)
