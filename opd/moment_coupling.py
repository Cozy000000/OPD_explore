"""Pairwise independent four-horizon designs with a bounded sum.

Use exact rational certificates for all p132 in [0.29474,0.29476].  Each
count string records the multiplicity of (132,133,192,256).  The bases
were discovered with an LP.  The proof and sampler do not use a solver.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement,permutations,product
from math import isqrt,fsum,prod
import random
from . import strata

BASIS={
    836:"0121 0130 0301 1012 1021 1102 2011 2110 3010 3100".split(),
    900:"0031 0301 0310 1003 1111 1120 2011 3001 3010 3100".split(),
    1024:"0004 0031 0121 0310 1120 1201 1210 2011 2101 3010".split()}
NO_FULL={836:F(3,8),900:F(1,4),1024:F(3,16)}
LO,HI=F(29474,100000),F(29476,100000)
PAIRS=tuple(combinations_with_replacement(range(4),2))


def probs(x):
    return (x,F(1,2)-x,F(1,4),F(1,4))


def solve(cap,x):
    """Solve E[Ni Nj] = 12 pi pj + 4 pi 1{i=j}, using rational arithmetic."""
    p=probs(F(x))
    faces=[tuple(map(int,s)) for s in BASIS[cap]]
    assert len(faces)==len(PAIRS)==10
    b=[12*p[i]*p[j]+4*p[i]*(i==j) for i,j in PAIRS]
    a=[[F(v[i]*v[j]) for v in faces] for i,j in PAIRS]
    mat=[r+[c] for r,c in zip(a,b)]
    for j in range(len(mat)):
        i=next(i for i in range(j,len(mat)) if mat[i][j])
        mat[j],mat[i]=mat[i],mat[j]
        mat[j]=[v/mat[j][j] for v in mat[j]]
        for i in range(len(mat)):
            if i!=j and mat[i][j]:
                mat[i]=[v-mat[i][j]*u for v,u in zip(mat[i],mat[j])]
    law=[r[-1] for r in mat]
    assert sum(law)==1 and min(law)>0
    assert all(sum(v*t for v,t in zip(row,law))==target for row,target in zip(a,b))
    assert [sum(r[j]*z for r,z in zip(faces,law)) for j in range(4)]==[4*a for a in p]
    assert sum(z for v,z in zip(faces,law) if v[-1]==0)==NO_FULL[cap]
    assert all(sum(v)==4 for v in faces)
    assert max(sum(h*k for h,k in zip(strata.ENDS,v)) for v in faces)==cap
    return law


def certificate():
    den=10**10
    a,b=(F(isqrt(k*den**2),den) for k in (2,3))
    upper=F(165,2)-32*a-F(64,3)*b
    lower=upper-(32+F(64,3))/den
    assert LO<lower<upper<HI and lower<F(strata.MASS[0])<upper
    tables={}
    for cap in BASIS:
        x,y,z=[solve(cap,h) for h in (LO,(LO+HI)/2,HI)]
        coeff=[(u,2*v-(u+w)/2,w) for u,v,w in zip(x,y,z)]
        assert min(min(row) for row in coeff)>0
        tables[str(cap)]={s:list(map(str,row)) for s,row in zip(BASIS[cap],coeff)}
    return dict(interval=[str(LO),str(HI)],p132_bounds=[str(lower),str(upper)],bernstein=tables)


@lru_cache(None)
def law(cap):
    return tuple(zip(BASIS[cap],map(float,solve(cap,F(strata.MASS[0])))))


def draw(seed,j,cap):
    """One shuffled assignment, represented by interior points of the four CDF cells."""
    rng=random.Random(f"moments-windows-{seed}-{j}")
    if cap==0:
        return [rng.random() for _ in range(4)]
    u=rng.random()
    for s,w in law(cap):
        u-=w
        if u<0.:
            break
    ids=[i for i,n in enumerate(s) for _ in range(int(n))]
    rng.shuffle(ids)
    return [sum(strata.MASS[:i])+.5*strata.MASS[i] for i in ids]


def enumerate_law(cap):
    if cap==0:
        return {k:prod(strata.MASS[i] for i in k)
                for k in product(range(4),repeat=4)}
    terms={}
    for row,w in law(cap):
        idx=[i for i,k in enumerate(row) for _ in range(int(k))]
        slots=set(permutations(idx))
        terms.update({s:w/len(slots) for s in sorted(slots)})
    return terms


def analyze(cap):
    pi=enumerate_law(cap)
    assert abs(fsum(pi.values())-1.)<1.e-12
    delta=max(abs(fsum(w for v,w in pi.items() if v[i]==a and v[j]==b)-strata.MASS[a]*strata.MASS[b])
        for i,j,a,b in product(range(4),repeat=4) if i<j)
    assert delta<1.e-14
    times={}
    for v,w in pi.items():
        k=sum(strata.ENDS[j] for j in v)
        times[k]=times.get(k,0.)+w
    mu=fsum(x*y for x,y in times.items())
    sd=fsum((x-mu)**2*y for x,y in times.items())**.5
    assert max(times)==(cap or 1024)
    return dict(cap=cap,maximum=max(times),support=len(pi),mean=mu,sd=sd,
                p95=next(k for k in sorted(times) if fsum(v for j,v in times.items() if j<=k)>=.95),
                miss=fsum(w for v,w in pi.items() if 3 not in v),
                pair_error=delta,by_round={str(k):times[k] for k in sorted(times)},
                counts={s:w for s,w in law(cap)} if cap else {})
