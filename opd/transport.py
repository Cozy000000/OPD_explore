"""Causal allocation of a normalized OPD loss with a shared random budget.

Columns are increments of j times the token-mean prefix. On a full-length
batch those increments are the individual block means. For arbitrary EOS
positions they still form probability distributions that average to uniform.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog, minimize, Bounds, LinearConstraint


def power(k=4,alpha=.5):
    survival=np.arange(1,k+1,dtype=float)**(-alpha)
    return -np.diff(np.r_[survival,0.])


def deficit(p,w):
    p=np.asarray(p,dtype=float)
    k=len(p)
    if not (np.all(p>=0) and abs(p.sum()-1)<1.e-9 and w>=1):
        raise ValueError("Invalid horizon law")
    if any(w*h<k-1.e-9 and a>0. for h,a in enumerate(p,1)):
        raise ValueError("A supported horizon cannot carry unit mass")
    h=np.arange(1,k+1)
    return float(max((k-b)/k-p@np.clip(w*(h-b)/k,0.,1.) for b in range(k+1)))


def tv_lp(p,w):
    """Independent LP with an L1 epigraph; no suffix formula in the objective."""
    k=len(p)
    cells=[(i,j) for i in range(k) for j in range(i+1)]
    n=len(cells)
    rows=np.array([[i==r for i,j in cells] for r in range(k)],float)
    cols=np.array([[j==r for i,j in cells] for r in range(k)],float)
    a=np.vstack([np.c_[cols,-np.eye(k)],np.c_[-cols,-np.eye(k)]])
    res=linprog(np.r_[np.zeros(n),np.full(k,.5)],A_ub=a,b_ub=np.repeat([1/k,-1/k],k),
                A_eq=np.c_[rows,np.zeros((k,k))],b_eq=p,
                bounds=[(0,p[i]*w/k) for i,j in cells]+[(0,None)]*k,method="highs")
    if not res.success:
        raise ArithmeticError(res.message)
    out=np.zeros((k,k))
    for (i,j),v in zip(cells,res.x[:n]):
        out[i,j]=v
    return float(res.fun),out


def prefix_kernel(counts):
    """Matrix mapping blocks to per-token multipliers relative to full 1/N."""
    k=len(counts)
    n=np.cumsum(counts)
    if n[0]<=0:
        raise ValueError("Every response must yield at least one token")
    prefixes=np.tril(np.ones((k,k)))*(np.arange(1,k+1)*n[-1]/n)[:,None]
    return np.diff(prefixes,axis=0,prepend=np.zeros((1,k)))


def covariance(rows):
    """Gram of the centered causal probability kernels on the pilot."""
    matrices=[]
    for r in rows:
        a=prefix_kernel(r["counts"])-1.
        g=np.array(r["gram"])
        matrices.append(a@g@a.T/g.sum())
    h=np.mean(matrices,axis=0)
    return (h+h.T)/2


def design_lp(k,w,rounds,/,*,fixed=None):
    """Parameterize only the allowed triangle and impose column mass, cost and cap."""
    cells=[(h-1,j) for h in range(1,k+1) if w*h>=k for j in range(h)]
    row=np.eye(k)[:,[i for i,j in cells]]
    col=np.eye(k)[:,[j for i,j in cells]]
    upper=np.eye(len(cells))-(w/k)*row.T@row
    hcount=np.arange(1,k+1,dtype=float)
    if fixed is None:
        eq=np.vstack([col,hcount@row])
        target=np.r_[np.full(k,1/k),rounds]
    else:
        eq=np.vstack([col,row[1:]])
        target=np.r_[np.full(k,1/k),fixed[1:]]
    return cells,upper,eq,target


def solve(rows,depth,w=4,*,fixed=None):
    """Convex quadratic-over-linear objective, with a first-order global gap check."""
    k=len(rows[0]['counts'])
    stride=rows[0]['stride']
    h=covariance(rows)
    cells,a,eq,target=design_lp(k,w,depth/stride,fixed=fixed)
    ij=tuple(zip(*cells))
    def unpack(x):
        m=np.zeros((k,k))
        m[ij]=x
        return m
    def value(x):
        m=unpack(x)
        p=m.sum(1)
        z=m/np.maximum(p[:,None],1.e-15)
        # At a zero row the all-zero vector is a valid subgradient.
        hz=z@h
        risk=(hz*z).sum(1)
        return float(p@risk),(2.*hz-risk[:,None])[ij]
    def linear(c):
        res=linprog(c,A_ub=a,b_ub=np.zeros(len(a)),A_eq=eq,b_eq=target,
                    bounds=(0,None),method="highs")
        if not res.success:
            raise ValueError("Infeasible horizon budget: "+res.message)
        return res.x
    rng=np.random.default_rng(87)
    x=np.mean([linear(rng.normal(size=len(cells))) for _ in range(12)],0)
    res=minimize(value,x,jac=True,bounds=Bounds(0.,np.inf),method="SLSQP",
                 constraints=[LinearConstraint(a,-np.inf,0.),LinearConstraint(eq,target,target)],
                 options=dict(maxiter=1500,ftol=1.e-12))
    x=res.x
    # Frank-Wolfe lower bound. Tiny inactive rows can make it loose; use a
    # dual continuation from the column prices to certify inactive directions.
    risk,grad=value(x)
    gap=max(0.,float(grad@(x-linear(grad))))
    m=unpack(x)
    m[m.sum(1)<1.e-10]=0.
    p=m.sum(1)
    z=m/np.where(p[:,None]>0,p[:,None],1)
    err=max(float(np.max(abs(eq@x-target))),float(np.max(a@x)),float(np.max(-x)),
            float(np.max(abs(m.sum(0)-1./k))))
    if err>=1.e-8 or z.max()>w/k+1.e-7:
        raise ArithmeticError(f"Invalid transport {err}, {z.max()}")
    return dict(limit=k*stride,stride=stride,leverage=w,rounds=depth,
                prob=p.tolist(),rows=z.tolist(),loss=risk,
                max_residual=err,fw_gap=gap,solver_success=bool(res.success),
                iterations=int(res.nit),solver_message=res.message)


def schedule(p,z,stride):
    return dict(prob=np.asarray(p).tolist(),rows=np.asarray(z).tolist(),
                stride=stride,limit=stride*len(p),
                rounds=float(stride*np.arange(1,len(p)+1)@np.asarray(p)))


def ordinary(p,stride):
    k=len(p)
    return schedule(p,np.tril(np.ones((k,k)))/np.arange(1,k+1)[:,None],stride)


def risk_metrics(data,plan):
    p=np.array(plan["prob"])
    z=np.array(plan["rows"])
    stride=plan["stride"]
    boot=[]
    for r in data:
        # The pilot uses stride 32. Aggregate decision blocks exactly.
        k=len(p)
        d=stride//r['stride']
        counts=np.array(r["counts"]).reshape(k,d).sum(-1)
        matrix=np.array(r["gram"]).reshape(k,d,k,d).sum((1,3))
        weights=z@prefix_kernel(counts)
        diff=weights-1
        loss=p@(diff@matrix@diff.T).diagonal()/matrix.sum()
        delta=p@diff
        bias2=delta@matrix@delta/matrix.sum()
        boot.append([loss,bias2,p@np.cumsum(counts),p@np.minimum(np.arange(1,k+1)*stride,
                     max(r['lengths']))])
    means=np.mean(boot,axis=0)
    return dict(mse=float(means[0]),rms_bias=float(max(0.,means[1])**.5),
                tokens=float(means[2]),rounds=float(means[3]),
                tokens_per_round=float(means[2]/means[3]))


def bounds(rows,plan,*,tol=5.e-8,maxiter=200):
    """Fenchel/column-generation certificate for optimal pilot MSE, without a conic solver.

    Feasible mixtures of row vertices give an upper bound. LP dual prices are
    corrected by the worst reduced cost over *continuous* capped probability
    rows. First-order minorants of each pricing QP make the dual bound valid
    even when the QP optimizer stops early. All bounds are numerical.
    """
    from itertools import combinations
    h=covariance(rows)
    k=len(h)
    w=plan["leverage"]
    if k%w:
        raise ValueError("Use K divisible by W for this pricing implementation")
    d=k//w
    budget=plan["rounds"]/plan["stride"]
    demand=np.r_[np.full(k,1/k),budget]
    # Cap is 1/d so all simplex vertices put equal weight on a size-d subset.
    cols=[]
    for b in range(d,k+1):
        for subset in combinations(range(b),d):
            v=np.zeros(k+1)
            v[list(subset)]=1./d
            v[-1]=b
            cols.append(v)
        if plan["prob"][b-1]>0:
            cols.append(np.r_[plan["rows"][b-1],b])
    best=-np.inf
    low_prices=None
    upper=plan["loss"]
    for it in range(maxiter):
        v=np.array(cols)
        scores=(v[:,:-1]@h*v[:,:-1]).sum(1)
        master=linprog(scores,A_eq=v.T,b_eq=demand,bounds=(0,None),method="highs",
                       options=dict(dual_feasibility_tolerance=1.e-9,
                                    primal_feasibility_tolerance=1.e-9))
        if not master.success:
            raise ArithmeticError(master.message)
        price=master.eqlin.marginals
        lower=0.
        for b in range(d,k+1):
            def objective(x):
                g=h[:b,:b]@x
                return x@(g-price[:b])-b*price[-1],2*g-price[:b]
            if b==d:
                x=np.full(b,1./b)
            else:
                qp=minimize(objective,np.full(b,1./b),jac=True,method="SLSQP",
                    constraints=LinearConstraint(np.ones(b),1.,1.),bounds=Bounds(0.,1/d),
                    options=dict(ftol=1.e-14,maxiter=300))
                x=qp.x
            f,g=objective(x)
            minorant=f+np.sort(g)[:d].mean()-g@x
            lower=min(lower,minorant)
            if f<-1.e-11 and abs(sum(x)-1)<1.e-10 and max(x)<=1/d+1.e-10:
                cols.append(np.r_[x,np.zeros(k-b),b])
        if price@demand+lower>best:
            best=price@demand+lower
            low_prices=dict(price=price.tolist(),correction=float(lower))
        if upper-best<=tol:
            break
    if best>upper+1.e-7:
        raise ArithmeticError("Inconsistent primal and dual costs")
    return dict(primal=upper,lower=float(best),gap=float(max(0.,upper-best)),
                iterations=it+1,columns=len(cols),dual=low_prices)


def experiments(pilot):
    fit=[r for r in pilot if r["seed"] in (19,29)]
    valid=[r for r in pilot if r["seed"]==41]
    assert len(fit)==16 and len(valid)==8
    sh=ordinary(power(),64)
    plans={"power":sh}
    for name,h in [("transport",sh["rounds"]),("lowvar",192.),("quick",168.)]:
        x=solve(fit,h)
        x["certificate"]=bounds(fit,x)
        plans[name]=x
        if name=="transport":
            plans["matched"]=ordinary(x["prob"],x["stride"])
    for x in plans.values():
        x["fit"]=risk_metrics(fit,x)
        x["validation"]=risk_metrics(valid,x)
    return plans
