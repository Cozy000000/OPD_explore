"""Independent finite LP over *all* causal weights, with no prefix-uniform hypothesis."""
from collections import defaultdict
import itertools
import unittest

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from opd import runtime


def frontier_lp(batch,limit,grid,cap=None,minimax=False):
    paths=list(itertools.product(range(1,limit+1),repeat=batch))
    var={}  # Variables are *unconditional* masses on a compatible path.
    branches={}
    def xid(key):
        if key not in var:
            var[key]=len(var)
        return var[key]
    objective=defaultdict(float)
    eq,ineq=[],[]
    if minimax:
        objective[xid("depth")]=1.
    upper_costs=[]
    for path in paths:
        offered=defaultdict(list)
        depth={}
        prob={}
        fprev,cost=0.,0.
        for step in grid:
            key=(step,tuple(l if l<=step else 0 for l in path))
            if key not in branches:
                # 0 denotes a still-active response. The longest extension has length L.
                available=[(i,j) for i,l in enumerate(path) for j in range(1,min(l,step)+1)]
                upper=sum(l or limit for l in key[1])
                p=xid(("stop",key))
                w={tok:xid(("weight",key,tok)) for tok in available}
                branches[key]=(upper,p,w)
                eq.append(({p:-1.,**{k:1. for k in w.values()}},0.))
                if cap is not None:
                    for k in w.values():
                        ineq.append(({k:float(upper),p:-float(cap)},0.))
            upper,p,w=branches[key]
            c=min(step,max(path))
            if not minimax:
                objective[p]+=c/len(paths)
            depth[p]=c
            prob[p]=1.
            for tok,k in w.items():
                offered[tok].append(k)
            if minimax:
                f=1. if max(path)<=step else step/limit
            elif cap is None:
                f=len(w)/upper
            else:
                assert len(grid)==2
                f=(1. if max(path)<=step else 0. if cap*len(w)<upper
                   else min(len(w)/upper,1.-1./cap))
            cost+=(f-fprev)*c
            fprev=f
        upper_costs.append(cost)
        # For each possible completion, preserve each normalized weight individually.
        for indices in offered.values():
            eq.append(({j:1. for j in indices},1./sum(path)))
        eq.append((prob,1.))
        if minimax:
            depth[xid("depth")]=-1.
            ineq.append((depth,0.))
    def csr(rows):
        if not rows:
            return None,None
        i,j,x=zip(*[(i,j,v) for i,(coefs,_) in enumerate(rows) for j,v in coefs.items()])
        return coo_matrix((x,(i,j)),shape=(len(rows),len(var))).tocsr(),np.array([b for _,b in rows])
    ae,be=csr(eq)
    au,bu=csr(ineq)
    res=linprog([objective[j] for j in range(len(var))],A_eq=ae,b_eq=be,
                A_ub=au,b_ub=bu,bounds=(0,None),method="highs")
    if not res.success:
        raise ArithmeticError(res.message)
    predicted=(limit+limit/cap)/2 if minimax else float(np.mean(upper_costs))
    return dict(batch=batch,limit=limit,grid=grid,cap=cap,minimax=minimax,paths=len(paths),
                variables=len(var),constraints=len(eq)+len(ineq),lp=float(res.fun),
                analytic=predicted,abs_error=abs(float(res.fun)-predicted))


class LP(unittest.TestCase):
    def test_optimum(self):
        results=[]
        for batch,limit in [(1,4),(2,4),(2,6),(3,4),(3,5),(2,8)]:
            every=list(range(1,limit+1))
            results.append(frontier_lp(batch,limit,every))
            for w in [1,2,3,4]:
                for cut in range(1,limit):
                    results.append(frontier_lp(batch,limit,[cut,limit],w))
                if limit%w==0:
                    # Unlike the constructive policy, the LP can stop on any round.
                    results.append(frontier_lp(batch,limit,every,w,True))
        err=max(r['abs_error'] for r in results)
        print("finite causal programs",len(results),"worst error",err,flush=True)
        self.assertLess(err,1.e-7)
        runtime.save("next/optimality_lp.json",results)
