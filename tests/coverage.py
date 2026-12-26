"""LPs do not use the suffix deficit formula or the new recursion."""
import json
import unittest

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
from opd import runtime
from opd.analysis import read
from opd.coverage import envelope,pooled,profile,evidence
from opd.bias_tradeoff import assess
from opd.transport import power


def verify_lp(k,w,tv):
    # Y_ij with j<=i, K column deficits. Every row total is a decision variable.
    i,j=np.tril_indices(k)
    n=len(i)
    row=np.eye(k)[:,i]
    col=np.eye(k)[:,j]
    cap=np.eye(n)-(w/k)*row.T@row
    ub=np.block([[cap,np.zeros((n,k))],[-col,-np.eye(k)],
                 [np.zeros((1,n)),np.ones((1,k))]])
    rhs=np.r_[np.zeros(n),np.full(k,-1./k),tv]
    one=np.r_[np.ones(n),np.zeros(k)]
    avg=np.r_[i+1,np.zeros(k)]
    def program(c,depth=None):
        ae=[one] if depth is None else [one,avg]
        b=[1.] if depth is None else [1.,depth]
        return linprog(c,A_eq=ae,b_eq=b,A_ub=ub,b_ub=rhs,bounds=(0.,None),
                       method="highs-ds",options=dict(primal_feasibility_tolerance=1.e-9,
                                                    dual_feasibility_tolerance=1.e-9))
    r=program(avg)
    assert r.success
    low=min(float(k),r.fun)
    err=0.
    assert envelope(k,w,low,tv) is not None
    assert envelope(k,w,low-.00001,tv) is None
    trials=1
    for t in (low,.61*low+.39*k,.14*low+.86*k):
        data=envelope(k,w,t,tv)
        assert data is not None
        p,tail=data
        for cutoff in range(1,k):
            loss=np.r_[np.maximum(0,i+1-cutoff),np.zeros(k)]
            a=program(loss,t)
            assert a.success
            err=max(err,abs(a.fun-tail[cutoff]))
            trials+=1
    return err,trials


class Coverage(unittest.TestCase):
    def test_envelope(self):
        maximum=0.
        programs=0
        cases=0
        with threadpool_limits(1):
            for k in (2,3,4,5,6,7,8,10):
                for w in sorted({1.,1.5,2.,2.9,3.25,4.,k-.125,k,k+1.25}):
                    for tv in (0.,.057,.25,1.):
                        with self.subTest(k=k,leverage=w,tv=tv):
                            err,n=verify_lp(k,w,tv)
                            maximum=max(maximum,err)
                            cases+=1
                            programs+=n
                            self.assertLess(err,1.e-7)
        rng=np.random.default_rng(7091)
        patterns=0
        laws=0
        mx=0.
        for k in (1,2,4,6,8,9,10,12,16,24,32,48,64):
            for w in range(1,k+1):
                if k%w:
                    continue
                step=k//w
                for depth in np.linspace((k+step)/2,k,13):
                    item=pooled(k,w,depth)
                    p,z=np.array(item["prob"]),np.array(item["rows"])
                    _,t=envelope(k,w,depth)
                    grid=np.arange(k+1)
                    t0=np.maximum(depth-grid,
                      np.maximum(0,step*np.arange(1,w+1)[:,None]-grid).mean(0))
                    self.assertTrue(np.allclose(t,t0,atol=1.e-10,rtol=0))
                    self.assertTrue(np.allclose(profile(item),depth-t,atol=1.e-10,rtol=0))
                    self.assertLess(abs(p@z-1./k).max(),1.e-9)
                    self.assertLess(np.max(np.triu(z,1)),1.e-12)
                    self.assertLess(z.max(),w/k+1.e-9)
                    laws+=1
                    for counts in ([1]*k,[4]+[0]*(k-1),
                        *[sorted(rng.integers(0,18,k).tolist(),reverse=True) for _ in range(4)]):
                        counts[0]=max(1,counts[0])
                        d=assess(item,counts)
                        self.assertLess(d["worst_tv"],1.e-9)
                        self.assertLessEqual(d["max_weight"],w+1.e-8)
                        self.assertLessEqual(d["mse"],1.+1.e-8)
                        mx=max(mx,d["worst_tv"])
                        patterns+=1
        r=dict(lps=programs,settings=cases,max_lp_error=maximum,laws=laws,patterns=patterns,
               max_tv=mx)
        print(r,flush=True)
        runtime.save("next/coverage_checks.json",r)

    def test_schedule(self):
        a=read("next/transport.json")
        b=read("next/minimax.json")
        c=read("next/bias_laws.json")
        # Recreate the average budget from only the analytic baseline.
        rounds=64.*float(np.arange(1,5)@power())
        self.assertAlmostEqual(rounds,a["power"]["rounds"],places=8)
        plan=pooled(8,4,rounds/32,32)
        self.assertTrue(np.array_equal(np.where(np.asarray(plan["prob"])>0)[0]+1,[4,5,6,8]))
        self.assertTrue(np.allclose(plan["rows"][-1],[0]*6+[.5,.5]))
        path="next/coverage.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),json.loads(json.dumps(plan)))
        else:
            runtime.save(path,plan)
        laws=dict(power=a["power"],transport=a["transport"],robust=b["robust"],
                  minimax=b["minimax"],spectral=c["analytic"])
        groups={k:read("next/"+k+".json") for k in
                ("paired_fast","pairs_live","pairs_code","pairs_large_student","pairs_large_teacher")}
        data=evidence(plan,laws,groups,read("next/pilot.json"))
        self.assertAlmostEqual(data["plans"]["coverage"]["worst"],1.)
        for name,x in data["plans"].items():
            if name!="power":
                self.assertLess(x["bias_mass"],1.e-8)
            self.assertGreaterEqual(x["min_gain"],-1.e-6)
        runtime.save("next/coverage_summary.json",data)
        print(data["plans"]["coverage"],data["groups"]["paired_fast"]["stats"],flush=True)

    def test_unit(self):
        from opd.coverage import coefficients,token_plans,compressed_metrics
        from opd.online import Frontier
        plans=token_plans()
        file="next/token_plans.json"
        if (runtime.ROOT/file).exists():
            self.assertEqual(read(file),json.loads(json.dumps(plans)))
        else:
            runtime.save(file,plans)
        self.assertEqual([x["cut"] for x in plans["unit"]],[132,133,192,256])
        rng=np.random.default_rng(20261224)
        max_mean=max_lev=0.
        cases=0
        for lengths in ([256]*32,[1]*32,[132,133,192,256]*8,[1,256]*16,
                        *[rng.integers(1,257,32) for _ in range(256)]):
            n=sum(lengths)
            for k,rows in plans.items():
                total=np.zeros(n)
                f=0.
                for x in rows:
                    value=Frontier(k,17,0,u=f+.5*x["p"])
                    f+=x["p"]
                    assert value.target==x["cut"]
                    w=coefficients(value.terms,lengths)
                    max_lev=max(max_lev,float(w.max()*n))
                    assert w.min()>-1.e-12 and abs(w.sum()-1)<1.e-10
                    assert w.max()*n<4.+1.e-10
                    total+=x["p"]*w
                    cases+=1
                if k in ("unit","cover32"):
                    max_mean=max(max_mean,float(abs(total*n-1).max()))
                    self.assertLess(max_mean,1.e-10)
        dense=pooled(256,4,sum(x["p"]*x["cut"] for x in plans["unit"]))
        value=profile(dense)
        g=read("next/coverage_summary.json")
        results={}
        for key,v in g["groups"].items():
            rows=read(f"next/{key}.json")
            lengths=[sum((z["sequence_lengths"] for z in
                next(s for s in r["steps"] if s["variant"]=="full")["gpus"]),[]) for r in rows]
            b={k:compressed_metrics(lengths,z) for k,z in plans.items()}
            for m,q in v["stats"]["coverage"].items():
                self.assertAlmostEqual(q,b["cover32"][m],places=7)
            self.assertAlmostEqual(float(value[lengths].sum()/len(lengths)),b["unit"]["mean_seen"])
            self.assertGreaterEqual(b["unit"]["mean_seen"],b["cover32"]["mean_seen"]-1.e-7)
            results[key]=b
        self.assertGreaterEqual(min(value-profile(read("next/coverage.json"))),-1.e-8)
        runtime.save("next/unit_results.json",dict(max_mean=max_mean,max_leverage=max_lev,
                     tests=cases,groups=results,profile=value.tolist()))
        print(plans["unit"],cases,max_mean,max_lev,results["paired_fast"]["unit"],flush=True)
