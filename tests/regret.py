"""Sensitivity to continuations hidden behind the second stop."""
import itertools
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from opd import runtime
from opd.analysis import read
from opd.balance import solve
from opd.regret import Law, current, check, point, info


class Trace(unittest.TestCase):
    @threadpool_limits.wrap(limits=1)
    def test_sharp(self):
        rng=np.random.default_rng(24122507)
        rows=[]
        laws=(current(),
              Law((6,7,9,12),(.25,.25,.25,.25),4.),
              Law((9,10,12,16),(.125,.375,.25,.25),4.),
              Law((12,13,16,20),(.22,.28,.3,.2),5.),
              Law((19,23,27,36),(.2,.3,.25,.25),5.),
              Law((16,20,24,32),(.19,.31,.25,.25),4.),
              Law((17,21,24,32),(.15,.3,.3,.25),4.),
              Law((30,36,42,63),(.23,.17,4/15,1/3),4.))
        largest={"feasible":0.,"oracle_gap":0.,"excess":0.,"witness":0.,"published_rows":0.}
        for law in laws:
            s,t,h,k=law.cuts
            candidates=sorted(set([1,s//2,s-1,s,s+1,t,t+1,h-1,h,h+1,k-1,k]))
            examples=list(itertools.combinations_with_replacement(candidates,3))
            examples+=list(itertools.combinations_with_replacement(range(1,k+1),2)) if k<=20 else []
            examples.extend(rng.integers(1,k+1,size=(96,32)).tolist())
            examples.extend(rng.integers(t,k+1,size=(48,9)).tolist())
            examples.extend([[t+1],[k],[t+1]*32,[k]*32,[t+1]+[1]*31,[k]+[1]*31])
            m={key:0 for key in ("left","right","equalized")}
            for i,lens in enumerate(examples):
                result=check(law,lens)
                if law==laws[0] and i%5==0:
                    cnt,n,U,g=info(law,lens)
                    recovered=point(law,lens,law.lo)
                    ref=solve(lens)[0]
                    e=abs(recovered[:,cnt>0]-ref[:,cnt>0]).max()*n[-1]
                    largest["published_rows"]=max(largest["published_rows"],float(e))
                for tag,d in result.items():
                    for y in ("feasible","oracle_gap","excess"):
                        largest[y]=max(largest[y],d[y])
                    m[tag]=max(m[tag],d["replay"])
            for length in (t+1,k):
                for batch in (1,32):
                    x=check(law,[length]*batch)["equalized"]
                    largest["witness"]=max(largest["witness"],abs(x["bound"]-x["replay"]))
            rows.append(dict(cuts=law.cuts,prob=law.prob,cap=law.cap,paths=len(examples),
                left=law.lo,right=law.hi,equalized=law.minimax,value=law.value(law.minimax),
                observed=m))
        print(largest,rows[0],flush=True)
        self.assertLess(max(largest.values()),2.e-8)
        law=laws[0]
        for j in (134,256):
            x=check(law,[j]+[1]*31)["equalized"]
            self.assertAlmostEqual(x["bound"],x["replay"],places=9)
        runtime.save("next/trace_regret_checks.json",dict(families=rows,errors=largest,
             paths=sum(x["paths"] for x in rows),max_d_gap=256./132/133*law.value(law.minimax),
             worst_iid_32=law.value(law.minimax)/(163*164),
             numerical="active-set quadratic programs, hypothetical lengths, no model gradients"))

    @threadpool_limits.wrap(limits=1)
    def test_replay(self):
        law=current()
        replay={}
        max_gap=0.
        stems=["pairs_unit","pairs_large_student","pairs_large_teacher","pairs_live","pairs_code"]
        if (runtime.ROOT/"next/cross_math_environment.json").exists():
            stems.append("cross_math")
        for stem in stems:
            gaps=[]
            for item in read("next/"+stem+".json"):
                s=next(x for x in item["steps"] if x["variant"]=="full")
                lens=sum((d["sequence_lengths"] for d in s["gpus"]),[])
                self.assertEqual(sum(lens),s["tokens"])
                d=check(law,lens)
                gaps.append([d[k]["trace_gap"] for k in ("left","equalized")])
                max_gap=max(max_gap,d["equalized"]["excess"])
            m=np.array(gaps)
            replay[stem]=dict(count=len(m),average=m.mean(0).tolist(),maximum=m.max(0).tolist(),
                     equalized_lower=int((m[:,1]<m[:,0]-1.e-11).sum()))
        print(replay,flush=True)
        self.assertLess(max_gap,2.e-8)
        runtime.save("next/trace_regret_replay.json",dict(fields=["left","equalized"],replay=replay,
            interpretation="ex-post with recorded complete lengths, fixed online four-stop rules"))
