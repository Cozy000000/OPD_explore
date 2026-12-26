"""Illustrative risk/fit trade-off. The recorded policy remains fixed."""
import unittest

from threadpoolctl import threadpool_limits

from opd import runtime
from opd.analysis import read
from opd.minimax import robust,verify_guard
from opd.transport import risk_metrics


class Tradeoff(unittest.TestCase):
    @threadpool_limits.wrap(limits=1)
    def test_curve(self):
        pilot=read("next/pilot.json")
        fit=[r for r in pilot if r["seed"] in (19,29)]
        valid=[r for r in pilot if r["seed"]==41]
        plans=read("next/minimax.json")
        baseline=plans["minimax"]
        fixed=plans["robust"]
        caps=[.53,.54,.55,.565,.58,.6,.615,fixed["cap_risk"],.65,.68,.71,.74,.77,.8,.82,.84]
        data=[]
        for cap in caps:
            if cap==fixed["cap_risk"]:
                x=fixed
            else:
                x=robust(fit,baseline,cap,tol=1.e-5,maxiter=480)
            lo=verify_guard(x,fit)
            self.assertLess(abs(lo-x["lower"]),1.e-8)
            self.assertLess(x["gap"],3.e-5)
            self.assertLessEqual(x["risk"],cap+1.e-8)
            a=risk_metrics(fit,x)["mse"]
            t=risk_metrics(valid,x)["mse"]
            self.assertAlmostEqual(a,x["upper"],places=7)
            self.assertAlmostEqual(x["rounds"],fixed["rounds"],places=6)
            self.assertLess(x["residual"],1.e-7)
            if data:
                self.assertLessEqual(a,data[-1]["fit_mse"]+3.e-5)
            print(round(cap,4),round(lo,6),round(a,6),round(t,6),flush=True)
            data.append(dict(cap=cap,risk=x["risk"],fit_mse=a,validation_mse=t,
                             lower=lo,gap=x["gap"],prob=x["prob"],rows=x["rows"]))
        runtime.save("next/minimax_curve.json",data)
