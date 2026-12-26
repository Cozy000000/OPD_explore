"""Test exact moment schedules by enumeration, LP and stored full-gradient Gram matrices."""
from itertools import product
from . import strata,moment_coupling as law
from .analysis import read


def audit():
    import numpy as np
    from scipy.optimize import linprog
    p=np.array(strata.MASS)
    h=np.array(strata.ENDS)
    cells=np.array([z for z in product(range(5),repeat=4) if sum(z)==4])
    assert cells.shape==(35,4)
    target=12*p[:,None]*p[None,:]+4*np.diag(p)
    a=np.array([cells[:,i]*cells[:,j] for i,j in law.PAIRS])
    b=np.array([target[i,j] for i,j in law.PAIRS])
    out=[]
    for cutoff in sorted(set(cells@h)):
        keep=cells@h<=cutoff
        r=linprog((cells[keep,-1]==0).astype(float),A_eq=a[:,keep],b_eq=b,method="highs")
        if cutoff<836:
            assert not r.success and r.status==2
            optimum=None
        else:
            goal=.375 if cutoff<900 else .25 if cutoff<1024 else .1875
            assert r.success and abs(r.fun-goal)<1.e-9
            optimum=float(r.fun)
        out.append(dict(rounds=int(cutoff),minimum_miss=optimum))
    records=[]
    plans={}
    for cap in (0,*law.BASIS):
        z=law.analyze(cap)
        assert abs(z["mean"]-strata.cost()["total"])<1.e-10 and abs(z["sd"]-strata.cost()["iid_sd"])<1.e-10
        terms=law.enumerate_law(cap)
        keys=np.array(list(terms.keys()))+np.array([0,4,8,12])
        weights=np.array(list(terms.values()))
        design=np.eye(16)[keys].sum(axis=1)/4.
        moment=(design.T*weights)@design
        grad=weights@design
        if cap==0:
            ref=moment
            m=grad
        z["second_max"]=float(abs(moment-ref).max())
        z["first_max"]=float(abs(grad-m).max())
        assert z["second_max"]<1.e-14 and z["first_max"]<1.e-14
        plans[str(cap)]=z
        for task in ("gsm","math"):
            groups=read("next/accumulation_"+task+".json")
            assert len(groups)==24
            for item in groups:
                for arm,g in item["grams"].items():
                    x=np.array(g)
                    # Sum every assignment's squared error by picking all 16 Gram entries directly.
                    total=float(weights@(x[keys[:,:,None],keys[:,None,:]].sum(axis=(1,2))/16))
                    direct=item["risks"][arm]["iid"]
                    assert direct>0. and abs(total/direct-1)<1.e-10
                    records.append(dict(task=task,stage=item["stage"],group=item["group"],policy=arm,
                                        cap=cap,mse=total,iid=direct,relative_gap=abs(total/direct-1)))
    assert len(records)==384
    return dict(plans=plans,analytic=law.certificate(),frontier=out,checks=records,
                worst_relative=max(z["relative_gap"] for z in records))
