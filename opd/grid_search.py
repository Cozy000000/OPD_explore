"""Cost and gradient MSE are additive over consecutive (decode depth, CDF) states."""
from functools import lru_cache
from itertools import accumulate
import numpy as np


def nodes(blocks,denominator):
    return [(b,h) for b in range(1,blocks) for h in range(1,denominator*b//blocks+1)]+[
        (blocks,denominator)]


def parents(current,states,blocks,leverage):
    b,h=current
    # Nonnegative old weights, and max leverage on new weights. Both inequalities
    # are necessary on the all-live batch, and sufficient on every batch.
    return [s for s in states if s[0]<b and s[1]*b<=h*s[0] and
            leverage*b*(h-s[1])>=blocks*h]


def metrics_table(rows,denominator=32,leverage=4):
    stride=rows[0]["stride"]
    blocks=len(rows[0]["counts"])
    total=stride*blocks
    counts=np.array([r["counts"] for r in rows])
    seen=np.pad(counts.cumsum(1),((0,0),(1,0)))
    n=seen[:,-1]
    length=np.array([max(r["lengths"]) for r in rows])
    # Each saved gradient already includes the final 1/N.
    gram=np.array([r["gram"] for r in rows])
    gram/=gram.sum((1,2))[:,None,None]
    errors=np.zeros((len(rows),blocks+1,blocks))
    for j in range(1,blocks):
        errors[:,j,:]=-1.
        errors[:,j,:j]+=n[:,None]/seen[:,j,None]
    covariance=errors@gram@errors.transpose(0,2,1)
    # Possible natural EOS right on a decision point: integrate remaining mass now.
    def cdf(s):
        return np.where(length<=s[0]*stride,1.,s[1]/denominator)
    @lru_cache(None)
    def edge(a,b):
        f,g=cdf(a),cdf(b)
        da,db=a[0],b[0]
        mass=g-f
        num=f*f*covariance[:,da,da]+g*g*covariance[:,db,db]-2.*f*g*covariance[:,da,db]
        risk=np.divide(num,mass,out=np.zeros_like(num),where=mass>0.)
        return (float(risk.mean()),float((mass*np.minimum(length,db*stride)).mean()),
                float((mass*seen[:,db]).mean()))
    return blocks,stride,edge


def all_plans(rows,denominator=32,leverage=4):
    blocks,stride,edge=metrics_table(rows,denominator,leverage)
    dp={(0,0):[(0.,0.,0.,())]}
    for b in nodes(blocks,denominator):
        candidates=[]
        for a in parents(b,dp,blocks,leverage):
            v,c,n=edge(a,b)
            candidates.extend((v+v0,c+c0,n+n0,path+(b,)) for v0,c0,n0,path in dp[a])
        if candidates:
            dp[b]=candidates
    return dp[(blocks,denominator)]


def score(rows,plan,denominator=32,leverage=4):
    blocks,stride,edge=metrics_table(rows,denominator,leverage)
    transitions=zip(((0,0),)+plan[:-1],plan)
    v,c,n=np.sum([edge(a,b) for a,b in transitions],axis=0)
    return dict(schedule=[[a*stride,b/denominator] for a,b in plan],mse=float(v),
                rounds=float(c),tokens=float(n),tokens_per_round=float(n/c))


def select(rows,denominator=32,leverage=4):
    # Fit on 16 batches; seed 41 never enters this choice.
    fit=[r for r in rows if r["seed"] in (19,29)]
    validation=[r for r in rows if r["seed"]==41]
    assert len(fit)==16 and len(validation)==8
    plans=all_plans(fit,denominator,leverage)
    risk_ref=((4,denominator//2),(8,denominator))
    def describe(path):
        return dict(fit=score(fit,path,denominator,leverage),
                    validation=score(validation,path,denominator,leverage))
    ref=describe(risk_ref)
    # Equal pilot MSE to the two equiprobable blocks. Count actual observed tokens.
    budget=ref["fit"]["mse"]
    feasible=[p for p in plans if p[0]<=budget+1.e-12]
    best=max(feasible,key=lambda p:p[2]/p[1])
    most_rounds_saved=min(feasible,key=lambda p:p[1])
    return dict(choices=len(plans),eligible=len(feasible),fit_seeds=[19,29],
                validation_seeds=[41],denominator=denominator,leverage=leverage,
                reference=ref,best=describe(best[3]),min_rounds=describe(most_rounds_saved[3]),
                full=describe(((8,denominator),)),
                uniform4=describe(tuple((i*2,i*denominator//4) for i in range(1,5))),
                pareto=[dict(mse_budget=t,**describe(max(
                    (p for p in plans if p[0]<=t),key=lambda p:p[2]/p[1])[3]))
                    for t in (.01,.025,.05,.075,.1,.15,.2,.3,.5)])
