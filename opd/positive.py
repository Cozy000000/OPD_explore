"""Maximum token visibility with strictly positive weights and an upper cap.

This planner uses only the Python standard library. A coefficient multiplying
a prefix mean may be negative even though all token weights are nonnegative.
For a batch with at most K rounds, sample one row globally and apply the row
to the means of the valid positions through its listed rounds, including EOS.
"""
from dataclasses import dataclass
from math import ceil, floor, fsum, isfinite, ulp


@dataclass(frozen=True)
class Row:
    cut: int
    p: float
    terms: tuple[tuple[int,float],...]


def _validate(k,cap,fraction):
    if not isinstance(k,int) or k<1 or not isfinite(cap) or cap<1:
        raise ValueError("Positive integer horizon and finite cap >= 1 required")
    if not isfinite(fraction) or not 0.<=fraction<=1.:
        raise ValueError("Expected a lower fraction in [0,1]")


def _last(h,upper,fraction):
    """Return q[j]-q[j+1] of the row filling the newest positions first."""
    lo=fraction/h
    if fraction==1. or upper<=lo:
        return {h:1./h}
    width=min(h,(1.-fraction)/(upper-lo))
    if abs(width-round(width))<=8*ulp(width):
        width=round(width)
    num=floor(width)
    if num==h:
        return {h:1./h}
    middle=h-num
    partial=lo+(width-num)*(upper-lo)
    out={h:upper if num else partial}
    if num:
        out[middle]=partial-upper
    if middle>1:
        out[middle-1]=lo-partial
    return out


def _knots(k,cap,fraction):
    """Reverse recurrence. All the propagated differences are nonnegative."""
    _validate(k,cap,fraction)
    minimum=ceil(k/cap)
    upper=min(cap,k)/k
    demand=[0.]*(k+1)
    demand[k]=1./k
    atom=[0.]*(k+1)
    first=[0.]*(k+1)
    means=[0.]*(k+1)
    first[k]=1.
    means[k]=float(k)
    for h in range(k,minimum,-1):
        levels=_last(h,upper,fraction)
        p=demand[h]/levels[h]
        atom[h]=p
        for j,v in levels.items():
            if j<h:
                demand[j]-=p*v
        if first[h]-p < -1.e-10:
            raise ArithmeticError("Invalid residual mass")
        first[h-1]=max(0.,first[h]-p)
        means[h-1]=means[h]-first[h-1]
    return minimum,atom,first,means


def least_mean(k,cap,fraction):
    """Minimum planned number of rounds permitting all the guarantees."""
    a,_,_,m=_knots(k,cap,fraction)
    return m[a]


def max_fraction(k,cap,mean):
    """Largest admissible uniform lower fraction for a given mean, to rounding."""
    if not isfinite(mean) or not least_mean(k,cap,0.)-1.e-10<=mean<=k:
        raise ValueError("Infeasible mean even without a lower fraction")
    if mean==k:
        return 1.
    l,r=0.,1.
    for _ in range(52):
        v=.5*(l+r)
        if least_mean(k,cap,v)>mean:
            r=v
        else:
            l=v
    return l


def plan(k,cap,mean,fraction):
    """Compute the coverage-optimal distribution and sparse causal rows in O(K).

    Each observed token gets at least fraction divided by the observed count
    and at most cap divided by the unknown full count. The conditional mean
    of the weights is the complete batch's uniform token distribution.
    """
    a,p,r,mu=_knots(k,cap,fraction)
    if not isfinite(mean) or mean<mu[a]-1.e-10 or mean>k:
        raise ValueError(f"Mean must be in [{mu[a]:.12f}, {k}]")
    if mean==k:
        return (Row(k,1.,((k,1.),)),)
    m=a
    while m<k and mu[m+1]<=mean:
        m+=1
    if m>=k:
        return (Row(k,1.,((k,1.),)),)
    t=max(0.,min(1.,(mean-mu[m])/(mu[m+1]-mu[m])))
    joint={}
    for b,scale in ((m,1.-t),(m+1,t)):
        if not scale:
            continue
        for h in range(b,k+1):
            mass=scale*(r[h] if h==b else p[h])
            if mass<=0.:
                continue
            coeff=joint.setdefault(h,{})
            if h==b:
                coeff[h]=coeff.get(h,0.)+mass
            else:
                for j,v in _last(h,min(cap,k)/k,fraction).items():
                    i=max(j,b)
                    coeff[i]=coeff.get(i,0.)+mass*(j*v)
    answer=[]
    for h in range(m,k+1):
        if h not in joint:
            continue
        v=joint[h]
        mass=fsum(v.values())
        if mass>0.:
            terms=tuple((j,c/mass) for j,c in sorted(v.items()) if c!=0.)
            answer.append(Row(h,mass,terms))
    if abs(fsum(r.p for r in answer)-1.)>1.e-9:
        raise ArithmeticError("Unexpected normalization error")
    return tuple(answer)


def select(rows,u):
    if not 0.<=u<1.:
        raise ValueError("Expected a shared uniform draw in [0,1)")
    cumul=0.
    for row in rows:
        cumul+=row.p
        if u<cumul:
            return row
    return rows[-1]


def token_weights(row,lengths):
    """Reference weight at each observed round. A round has one weight per live answer."""
    if not lengths or min(lengths)<0 or max(lengths)<=0:
        raise ValueError("Provide nonnegative lengths with at least one visible position")
    terms=[(j,mass/sum(min(l,j) for l in lengths)) for j,mass in row.terms]
    return [fsum(c for j,c in terms if i<j) for i in range(min(row.cut,max(lengths)))]
