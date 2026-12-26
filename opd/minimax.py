"""Exact finite characterization of the worst-population-risk frontier.

The policy at the all-long batch yields a lower bound even for adaptive
signal-independent policies. A simple row kernel then covers every EOS
pattern with no greater risk or cost. Solve the resulting small semidefinite
problem with linear outer approximations. Store both sides of the gap.
"""
import numpy as np
from scipy.optimize import linprog

from .transport import design_lp, prefix_kernel, schedule


def spectrum(p,z):
    """Eigenvalues relative to the population variance across K equal-sized blocks."""
    p,z=np.asarray(p),np.asarray(z)
    k=len(p)
    d=z-1./k
    matrix=(d.T*(p*k))@d
    return np.linalg.eigh((matrix+matrix.T)/2.)


def lifted_bound(counts,p,z):
    """Direct Rayleigh quotient on occupied blocks including unequal lengths."""
    p,z=np.asarray(p),np.asarray(z)
    ct=np.asarray(counts,dtype=float)
    scale=np.sqrt(ct/ct.sum())
    residual=(z@prefix_kernel(ct)-1.)*scale[None,:]
    return float(np.linalg.eigvalsh((residual.T*p)@residual)[-1])


def cutoff_lower(k,depth):
    """Ignore the cap. This closed-form bound is sharp when W >= K."""
    r=np.arange(1.,k)
    def expected(x):
        return k-np.sum(x*r/(k-(1-x)*r))
    if not ((k+1)/2-1.e-10<=depth<=k+1.e-10):
        raise ValueError("Infeasible mean number of blocks")
    a,b=0.,1.
    for _ in range(75):
        mid=(a+b)/2
        if expected(mid)>depth:
            a=mid
        else:
            b=mid
    return a


def plan(k,w,depth,*,tol=3.e-6,maxiter=220,stride=1):
    """Optimize all nonnegative causal allocations at the specified block depth.

    The LP sees a subset of linear risk inequalities. Every iterate is a
    candidate upper bound. Price residuals are charged against the unit mass
    of Y and the permitted interval [0,1] for eta.
    """
    cells,cap,eq,b=design_lp(k,w,depth)
    h,j=indices=tuple(map(np.asarray,zip(*cells)))
    dim=len(cells)
    obj=np.r_[np.zeros(dim),1.]
    ae=np.c_[eq,np.zeros(len(eq))]
    base=np.c_[cap,np.zeros(dim)]
    cuts=[]
    details=[]
    lower=cutoff_lower(k,depth)
    upper=np.inf
    best=None
    dual=None
    # The CDF constraints are necessary for each cutoff, even with the cap.
    for s in range(1,k):
        f=float(s)/k
        v=(np.arange(k)<s).astype(float)-f
        v/=np.linalg.norm(v)
        u=np.where(np.arange(k)<s,v[0],0.)
        # A fixed vector and any real supporting t give a valid linear cut.
        cuts.append(np.r_[k*(2*u[h]*v[j]-u[h]**2),-1.])
        details.append((v,u))
    for it in range(maxiter):
        a=np.vstack([base,*cuts])
        r=linprog(obj,A_ub=a,b_ub=np.zeros(len(a)),A_eq=ae,b_eq=b,
                  bounds=[(0,None)]*dim+[(0.,1.)],method="highs-ds",
                  options=dict(primal_feasibility_tolerance=1.e-9,
                               dual_feasibility_tolerance=1.e-9))
        if not r.success:
            raise ArithmeticError(r.message)
        lam=np.minimum(0.,r.ineqlin.marginals)
        y=r.eqlin.marginals
        rem=obj-lam@a-y@ae
        value=float(b@y+rem[:-1].min()+min(0.,rem[-1]))
        if value>lower:
            lower=value
            active=np.where(lam[dim:]<0)[0]
            dual=dict(column=y.tolist(),cap=lam[:dim].tolist(),
                      terms=[dict(price=float(lam[dim+i]),vector=details[i][0].tolist(),
                                  support=details[i][1].tolist()) for i in active],
                      residual=float(lower-b@y))
        m=np.zeros((k,k))
        m[indices]=np.maximum(r.x[:-1],0.)
        m[m.sum(1)<1.e-9]=0.
        p=m.sum(1)
        z=m/np.where(p[:,None]>0,p[:,None],1.)
        values,vectors=spectrum(p,z)
        risk=float(values[-1])
        if risk<upper:
            upper=risk
            best=(p,z)
        if upper-lower<=tol:
            break
        for val,vec in zip(values[::-1],vectors.T[::-1]):
            if val<=r.fun+1.e-10:
                break
            vec=vec-vec.mean()
            vec=vec/np.linalg.norm(vec)
            t=z@vec
            cuts.append(np.r_[k*(2*t[h]*vec[j]-t[h]**2),-1.])
            details.append((vec,t))
    p,z=best
    err=max(float(np.max(abs(p@z-1./k))),float(np.max(z-w/k)),
            abs(float(p@np.arange(1,k+1)-depth)),abs(float(p.sum()-1.)))
    if err>1.e-6 or lower>upper+1.e-6:
        raise ArithmeticError(f"Inconsistent minimax policy or risk interval {err}, {lower}, {upper}")
    result=schedule(p,z,stride)
    result.update(upper=float(upper),lower=float(lower),gap=float(max(0.,upper-lower)),
                  queries=it+1,cuts=len(cuts),residual=err,leverage=w,certificate=dual,
                  depth=depth,unconstrained=cutoff_lower(k,depth))
    return result


def check_lower(record):
    """Reconstruct the dual lower bound from only nonzero prices and supporting vectors."""
    k=len(record["prob"])
    cells,cap,eq,b=design_lp(k,record["leverage"],record["depth"])
    z=record["certificate"]
    lb=cutoff_lower(k,record["depth"])
    if z is None:
        return lb
    y=np.asarray(z["column"])
    lam=np.minimum(0.,z["cap"])
    rem=-lam@cap-y@eq
    residual_eta=1.
    for r in z["terms"]:
        v=np.array(r["vector"])
        v=(v-v.mean())/np.linalg.norm(v-v.mean())
        t=r["support"]
        price=min(0.,r["price"])
        rem-=price*k*np.array([2*t[i]*v[j]-t[i]**2 for i,j in cells])
        residual_eta+=price
    return float(max(lb,b@y+rem.min()+min(0.,residual_eta)))


def robust(rows,baseline,eta,*,tol=1.e-5,maxiter=400):
    """Minimize empirical normalized MSE at capped worst-case risk.

    A linear outer approximation gives a lower bound. Mixing an iterate with
    the minimum-risk plan produces a feasible upper bound by convexity.
    """
    from .transport import covariance
    c=covariance(rows)
    k=len(c)
    c=(c+c.T)/2
    # The raw pilot is a Gram. Remove tiny negative eigenvalues from finite precision.
    e,u=np.linalg.eigh(c)
    if min(e)<-1.e-10:
        raise ArithmeticError("The pilot matrix is not positive semidefinite")
    c=(u*np.maximum(e,0.))@u.T
    w=baseline["leverage"]
    depth=baseline["depth"]
    anchor=baseline["upper"]
    if not anchor<eta<=1.:
        raise ValueError("The guard must lie above the feasible minimum risk")
    m0=np.array(baseline["rows"])*np.array(baseline["prob"])[:,None]
    cells,cap,eq,b=design_lp(k,w,depth)
    h,j=indices=tuple(map(np.asarray,zip(*cells)))
    dim=len(cells)
    obj=np.r_[np.zeros(dim),1.]
    ae=np.c_[eq,np.zeros(len(eq))]
    a=list(np.c_[cap,np.zeros(dim)])
    rhs=list(np.zeros(dim))
    supports=[]
    lower=0.
    upper=np.inf
    best=None
    dual=None

    def supporting_mse(z):
        g=z@c
        t=np.sum(g*z,axis=1)
        minor=2*g[h,j]-t[h]
        a.append(np.r_[minor,-1.])
        supports.append(("loss",z,None))
        rhs.append(0.)

    def unpack(m):
        p=m.sum(1)
        z=m/np.where(p[:,None]>0,p[:,None],1.)
        return p,z

    def assess(m):
        p,z=unpack(m)
        return float(p@np.sum((z@c)*z,axis=1)),float(spectrum(p,z)[0][-1])

    supporting_mse(np.asarray(baseline["rows"]))
    for it in range(maxiter):
        r=linprog(obj,A_ub=a,b_ub=rhs,A_eq=ae,b_eq=b,bounds=(0.,None),method="highs-ds",
                  options=dict(primal_feasibility_tolerance=1.e-9,
                               dual_feasibility_tolerance=1.e-9))
        if not r.success:
            raise ArithmeticError(r.message)
        lam=np.minimum(0.,r.ineqlin.marginals)
        y=r.eqlin.marginals
        total=-lam[dim:][np.array([s[0]=="loss" for s in supports])].sum()
        if total>1.:
            lam/=total
            y/=total
        rem=obj-lam@np.asarray(a)-y@ae
        value=float(b@y+lam@rhs+rem[:-1].min())
        if value>lower:
            lower=value
            terms=[]
            for price,(name,vec,q) in zip(lam[dim:],supports):
                if price<0.:
                    # Save the aggregate gradient rather than any model vectors.
                    terms.append(dict(kind=name,price=float(price),vector=vec.tolist(),
                                      support=q.tolist() if q is not None else None))
            dual=dict(column=y.tolist(),cap=lam[:dim].tolist(),terms=terms,
                      residual=float(rem[:-1].min()))
        m=np.zeros((k,k))
        m[indices]=np.maximum(r.x[:-1],0.)
        m[m.sum(1)<1.e-9]=0.
        p,z=unpack(m)
        eigen,vecs=spectrum(p,z)
        risk=eigen[-1]
        alpha=1. if risk<=eta else (eta-anchor)/(risk-anchor)
        trial=alpha*m+(1.-alpha)*m0
        score,_=assess(trial)
        if score<upper:
            upper=score
            best=trial
        if upper-lower<=tol:
            break
        supporting_mse(z)
        for value,v in zip(eigen[::-1],vecs.T[::-1]):
            if value<=eta+1.e-10:
                break
            v=v-v.mean()
            v/=np.linalg.norm(v)
            t=z@v
            a.append(np.r_[k*(2*t[h]*v[j]-t[h]**2),0.])
            rhs.append(eta)
            supports.append(("risk",v,t))
    p,z=unpack(best)
    err=max(float(np.max(abs(p@z-1./k))),float(np.max(z-w/k)),abs(float(p@np.arange(1,k+1)-depth)),
            abs(float(p.sum()-1.)))
    actual=assess(best)[1]
    if err>=1.e-6 or actual>eta+1.e-7 or upper<lower-1.e-7:
        raise ArithmeticError(f"Robust solution residual {err}, risk {actual}, gap {upper-lower}")
    out=schedule(p,z,baseline["stride"])
    out.update(upper=upper,lower=lower,gap=max(0.,upper-lower),queries=it+1,cuts=len(a),
               risk=actual,cap_risk=eta,leverage=w,residual=err,certificate=dual,depth=depth)
    return out


def verify_guard(record,rows):
    from .transport import covariance
    k=len(record["prob"])
    cells,cap,eq,b=design_lp(k,record["leverage"],record["depth"])
    c=covariance(rows)
    dual=record["certificate"]
    y=np.array(dual["column"])
    lam=np.minimum(0.,dual["cap"])
    rem=-lam@cap-y@eq
    value=b@y
    loss=-sum(t["price"] for t in dual["terms"] if t["kind"]=="loss")
    for term in dual["terms"]:
        price=min(0.,term["price"])
        v=np.array(term["vector"])
        if term["kind"]=="risk":
            t=term["support"]
            v=(v-v.mean())/np.linalg.norm(v-v.mean())
            rem-=k*price*np.array([2*t[i]*v[j]-t[i]**2 for i,j in cells])
            value+=price*record["cap_risk"]
        else:
            g=v@c
            rem-=price*np.array([2*g[i,j]-v[i]@g[i] for i,j in cells])
    return float((value+rem.min())/max(1.,loss))


def experiments(pilot,transport,spectral):
    from .transport import risk_metrics
    fit=[r for r in pilot if r["seed"] in (19,29)]
    valid=[r for r in pilot if r["seed"]==41]
    assert len(fit)==16 and len(valid)==8
    depth=transport["rounds"]/32
    cap=spectral["rho"]
    minimax=plan(8,4,depth,tol=1.e-7,maxiter=400,stride=32)
    guard=robust(fit,minimax,cap,tol=1.e-6,maxiter=500)
    assert abs(check_lower(minimax)-minimax["lower"])<1.e-8
    assert abs(verify_guard(guard,fit)-guard["lower"])<1.e-8
    results=dict(minimax=minimax,robust=guard)
    for row in results.values():
        row["fit"]=risk_metrics(fit,row)
        row["validation"]=risk_metrics(valid,row)
        row["worst"]=float(spectrum(row["prob"],row["rows"])[0][-1])
        row["max_weight"]=float(8*np.max(row["rows"]))
    return results
