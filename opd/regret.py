"""Four-stop trace regret with unknown future EOS.

The direct check solves a different pointwise quadratic program by active
sets. It does not use the formula for the interval of optimal coefficients.
Only the already observed length filtration is available for online rows.
"""
from dataclasses import dataclass
from itertools import product
from math import sqrt
import numpy as np


@dataclass(frozen=True)
class Law:
    cuts: tuple
    prob: tuple
    cap: float

    def __post_init__(self):
        s,t,h,k=self.cuts
        a,b,p,q=self.prob
        if not (0<s<t<h-1<k and min(self.prob)>0 and abs(sum(self.prob)-1)<1e-12):
            raise ValueError("four strictly positive atoms and an intermediate extension required")
        if not (abs(h-(1.-q)*k)<1.e-10 and min(s/k,p,q)*self.cap>=1-1.e-12
                and s>=(a+b)*k-1e-10 and self.hi*(t-s)<=s+1.e-10
                and (1.+self.hi)*k<=self.cap*t+1.e-10):
            raise ValueError("outside the sufficient four-stop family")

    @property
    def lo(self):
        a,b,p,q=self.prob
        return a/(1.-a)

    @property
    def hi(self):
        a,b,p,q=self.prob
        return a/(p+b)

    @property
    def penalties(self):
        a,b,p,q=self.prob
        return b*(1.+b/(p+q)),b*(1.+b/p)

    @property
    def minimax(self):
        x,y=map(sqrt,self.penalties)
        return (self.lo*x+self.hi*y)/(x+y)

    def value(self,v):
        x,y=self.penalties
        return max(x*(v-self.lo)**2,y*(v-self.hi)**2)


def current():
    b=64.*sum(i**-.5 for i in range(1,5))-178.
    return Law((132,133,192,256),(.5-b,b,.25,.25),4.)


def info(law,lens):
    L=np.asarray(lens,dtype=int)
    s,t,h,k=law.cuts
    assert L.ndim==1 and L.size and L.min()>0 and L.max()<=k
    n=np.minimum(L[:,None],law.cuts).sum(axis=0).astype(float)
    count=np.diff(np.r_[0.,n])
    upper=n[2]+(k-h)*(L>=h).sum()
    delta=1./n[0]-1./n[1]
    return count,n,upper,delta


def point(law,lens,v):
    """Causal rule. Rows 0,1,2 use only counts up to s,t,h respectively."""
    cnt,n,U,delta=info(law,lens)
    a,b,p,q=law.prob
    P=np.tri(4)/n[:,None]
    z=P.copy()
    z[1]=(1.+v)*P[1]-v*P[0]
    A=a*z[0]+b*z[1]
    base=A[:3]/(p+q)
    rhs=(1./U-A[:3])/p
    # Solve the three-group projection by sorted upper caps.
    mass=1./(p+q)
    caps=rhs+base
    free=cnt[:3]>0
    levels=np.zeros(3)
    for j in np.argsort(caps):
        if not free[j]:
            continue
        trial=mass/cnt[:3][free].sum()
        if trial<=caps[j]+1.e-14:
            levels[free]=trial
            break
        levels[j]=caps[j]
        mass-=cnt[j]*levels[j]
        free[j]=False
    z[2,:3]=levels-base
    z[3]=(P[3]-A-p*z[2])/q
    z[:,cnt==0]=0.
    return z


def square(law,cnt,z):
    return float(np.asarray(law.prob)@(z*z)@cnt)


def point_oracle(law,lens):
    """Lower bound for one path, then check that a legal rule attains it.

    Work in per-group weights multiplied by the observed count at the first
    stop. Represent every row affinely in the weights of row 1 and row 2,
    eliminating row 3 by conservation. Relax all constraints except row
    sums and residual nonnegativity at the largest compatible future length.
    The exact solution of this relaxation is the best feasible stationary
    point among all subsets of tight inequalities.
    """
    cnt,n,U,delta=info(law,lens)
    n0=n[0]
    if not delta:
        return square(law,cnt,point(law,lens,law.lo)),None
    a,b,p,q=law.prob
    ids=[(i,j) for i in (1,2) for j in range(i+1) if cnt[j]>0]
    variables=len(ids)
    z0=np.zeros((4,4))
    z0[0,0]=1.
    z0[3]=(n0/n[3]-a*z0[0])/q
    basis=np.zeros((4,4,variables))
    for d,(i,j) in enumerate(ids):
        basis[i,j,d]=1.
        basis[3,j,d]=-law.prob[i]/q
    wt=np.outer(law.prob,cnt/n0)
    H=np.einsum("ij,ijx,ijy->xy",wt,basis,basis)
    f=np.einsum("ij,ij,ijx->x",wt,z0,basis)
    A=np.einsum("ijx,j->ix",basis[1:3],cnt/n0)
    B=np.ones(2)
    mask=cnt[:3]>0
    C=(b*basis[1,:3,:]+p*basis[2,:3,:])[mask]
    D=(n0/U-a*z0[0,:3])[mask]
    best=float("inf")
    arg=None
    for active in product((False,True),repeat=len(D)):
        eq=np.vstack([A,C[list(active)]])
        rhs=np.concatenate([B,D[list(active)]])
        if len(eq)>variables:
            continue
        kkt=np.block([[H,eq.T],[eq,np.zeros((len(eq),len(eq)))]])
        try:
            sol=np.linalg.solve(kkt,np.r_[-f,rhs])
        except np.linalg.LinAlgError:
            continue
        x=sol[:variables]
        if np.max(abs(eq@x-rhs))>1e-8 or (C@x>D+1.e-10).any():
            continue
        if np.max(abs(kkt@sol-np.r_[-f,rhs]))>1e-8:
            continue
        w=(z0+basis@x)/n0
        v=square(law,cnt,w)
        if v<best:
            best=v
            arg=w[1,1]*n[1]-1.
    assert arg is not None
    return best,float(arg)


def check(law,lens):
    cnt,n,U,delta=info(law,lens)
    lower,v=point_oracle(law,lens)
    optimum=law.lo if v is None else v
    assert law.lo-1e-8<=optimum<=law.hi+1.e-8
    rebuilt=point(law,lens,optimum)
    qerr=n[3]*abs(lower-square(law,cnt,rebuilt))
    out={}
    for tag,t in (("left",law.lo),("equalized",law.minimax),("right",law.hi)):
        z=point(law,lens,t)
        risk=square(law,cnt,z)
        j=cnt>0
        err=max(abs(z@cnt-1).max(),abs(law.prob@z[:,j]*n[3]-1.).max(),
                -z[:,j].min()*n[3],z[:,j].max()*n[3]-law.cap)
        value=0. if not delta else (risk-lower)/delta
        out[tag]=dict(replay=float(value),trace_gap=float(n[3]*(risk-lower)),
                      oracle_gap=float(qerr),feasible=float(err),bound=law.value(t),
                      excess=float(max(0.,value-law.value(t),-value)))
    return out
