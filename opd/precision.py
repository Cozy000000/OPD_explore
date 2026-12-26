"""CPU checks of the smooth rank and oscillatory argument on an actual softmax.

The local change of coordinates deliberately produces an exact 2D Fourier
matrix. The checks test the construction and the rectangle accounting only.
No empirical exponent is used as evidence for the asymptotic theorem.
"""
from . import runtime

runtime.configure()
import numpy as np

PATH="next/precision.json"
SEEDS=(6287,6301,6317)
SIDES=(2,4,8,16,32)


def prob(z):
    r=z-z.max(axis=-1,keepdims=True)
    logq=r-np.log(np.exp(r).sum(axis=-1,keepdims=True))
    return np.exp(logq),logq


def run(seed):
    # Widths d=2, t=5 and V=16 satisfy Theorem 1 for n=1. C0=4 and C1=5.
    rng=np.random.default_rng(seed)
    s=rng.normal(size=(16,2))
    t=rng.normal(size=(16,5))
    h=np.array([.31,-.42])
    y0=rng.normal(size=5)*.5
    u=np.array([.7,-.4])

    def blocks(h,y):
        p,lp=prob(s@h)
        q,lq=prob(y@t.T)
        centered=s-p@s
        gradient=(p*(lp-lq))@centered
        loss=(lp-lq)@p
        return gradient,loss,(q-p)@t,-(centered.T*p)@t

    g,l,w,j=blocks(h,y0)
    x=s-prob(s@h)[0]@s
    z=x*(x@u)[:,None]
    p=prob(s@h)[0]
    mixed=np.vstack((j,-((z-p@z).T*p)@t,w))
    from torch import tensor,autograd
    S,T=tensor(s),tensor(t)
    def scalar(xx,yy):
        lp=(S@xx[2:4]).log_softmax(0)
        lq=(T@yy).log_softmax(0)
        p=lp.exp()
        return (p*(lp-lq))@((S-p@S)@xx[:2]+xx[4])
    auto=autograd.functional.hessian(scalar,(tensor(np.r_[u,h,0.]),tensor(y0)))[0][1].numpy()
    worst=float(np.max(np.abs(auto-mixed)))
    # Normalize the rows for one multiplier on g_1 and one on the batch loss.
    a=mixed[[0,4]]
    maps=a.T@np.linalg.inv(a@a.T)
    extent=0.01/(1+np.linalg.norm(maps,ord=2)**2)
    rows=[]
    for side in SIDES:
        grid=np.stack(np.meshgrid(*[np.arange(side)]*2),axis=-1).reshape(-1,2)/side
        grid+=.5/side-.5
        size=side**2
        v=extent*grid
        y=y0+v@maps.T
        # The second column is tangent to a level set of g_1 everywhere.
        for _ in range(6):
            _,cost,w1,_=blocks(h,y)
            slope=w1@maps[:,1]
            if slope.min()<.5:
                raise ArithmeticError("Left the selected invertible chart")
            y-=np.outer((cost-l-v[:,1])/slope,maps[:,1])
        g1,l1,_,_=blocks(h,y)
        actual=np.column_stack((g1[:,0]-g[0],l1-l))
        residue=np.abs(actual-v).max()
        # The known baseline contributes only a unit-modulus factor on each row.
        f=np.exp((2j*np.pi*side/extent)*(grid@actual.T))/size
        gram=f.conj().T@f
        defect=float(np.max(np.abs(size*gram-np.eye(size))))
        # A protocol reveals b high bits of the teacher grid index. On each
        # message the student picks the phase maximizing the absolute correlation.
        checks=[]
        for bits in range(size.bit_length()):
            labels=1<<bits
            aligned=np.abs(f.reshape(size,labels,-1).sum(-1)).sum()/size
            bound=(labels/size)**.5
            checks.append(dict(bits=bits,correlation=float(aligned),ideal_bound=bound))
        rows.append(dict(side=side,points=size,max_error=float(residue),gram=defect,
                    norm=1/side,tests=checks))
    return dict(seed=seed,full=mixed.tolist(),auto_error=worst,
                rank=[int(np.linalg.matrix_rank(mixed[:k])) for k in (4,5)],
                min_singular=float(np.linalg.svd(mixed,compute_uv=False)[-1]),
                chart_extent=float(extent),grids=rows)


def summarize():
    data=[run(k) for k in SEEDS]
    rows=[g for d in data for g in d["grids"]]
    tests=[s for q in rows for s in q["tests"]]
    return dict(records=data,grids=len(rows),tests=len(tests),
                max_auto=max(d["auto_error"] for d in data),
                max_chart=max(d["max_error"] for d in rows),
                max_gram=max(d["gram"] for d in rows),
                max_bound_excess=max(0.,max(d["correlation"]-d["ideal_bound"] for d in tests)))
