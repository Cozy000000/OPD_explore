"""Most concentrated horizon law with an expected depth and a bounded bias budget.

Use integer blocks for the recursion. A feasible envelope maximizes expected
observed positions simultaneously at every EOS length. The closed form needs
only W integer dividing K and zero bias, and needs no pilot gradients.
"""
from math import ceil,floor
import numpy as np

from .transport import deficit,schedule,prefix_kernel,risk_metrics


def envelope(k,w,depth,tv=0.,tol=2.e-10):
    """Return (law, E[(H-r)+] for r=0..k), or None if the budget is infeasible."""
    if not (isinstance(k,int) and k>=1 and w>=1 and 0<=depth<=k and 0<=tv<=1):
        raise ValueError("Invalid grid, leverage, mean or total variation")
    width=min(float(k),w)
    d=k/width
    m=floor(d)
    beta=d-m
    a=ceil(d)
    t=np.zeros(k+1)
    for r in range(k-1,-1,-1):
        tail=(1-beta)*t[min(k,r+m)]+beta*t[min(k,r+m+1)]
        t[r]=max(0.,depth-r,(k-r-k*tv)/width+tail)
    # At least a blocks must be observed, even with a bias allowance.
    if abs(t[0]-depth)>tol or abs(t[a]-(depth-a))>tol:
        return None
    p=np.diff(np.r_[np.diff(t),0.])
    if (p.min() < -tol or np.max(np.abs(p[:a-1]),initial=0)>tol
            or abs(p.sum()-1)>tol):
        raise ArithmeticError("Invalid discrete slopes")
    p[:a-1]=0.
    p=np.maximum(p,0.)
    p/=p.sum()
    if abs(p@np.arange(1,k+1)-depth)>tol*max(k,10) or deficit(p,w)>tv+tol*10:
        raise ArithmeticError("Inconsistent necessary and sufficient conditions")
    return p,t


def pooled(k,w,depth,stride=1):
    """A direct unbiased coupling for integer W dividing K.

    Start at the uniform W-point law. Move only the lowest l atoms to one
    interpolated point and repair the next atom's conditional allocation.
    Merge identical stop times before computing any second moments.
    """
    if not (isinstance(k,int) and isinstance(w,int) and 1<=w<=k and k%w==0):
        raise ValueError("Require a positive integer W dividing K")
    step=k//w
    base=(k+step)/2.
    if not base<=depth<=k:
        raise ValueError("Infeasible depth")
    if w==1 or depth==k:
        p=np.zeros(k)
        p[-1]=1.
        z=np.zeros((k,k))
        z[-1]=1./k
        return schedule(p,z,stride)
    def level(i):
        return base+step*i*(i-1)/(2*w)
    l=max(i for i in range(1,w) if level(i)<=depth)
    center=min((l+1)*step,l*step+(depth-level(l))*w/l)
    left=int(floor(center))
    frac=center-left
    nxt=(l+1)*step
    y=np.zeros((k,k))
    for h,p in ((left,1.-frac),(left+1,frac)):
        if p>0.:
            y[h-1,:h]+=(p*l/w)/h
    # The next atom fills the deficits, with no mass on the unobserved tail.
    y[nxt-1,:nxt]+=1./k-y[:,:nxt].sum(0)
    for i in range(l+2,w+1):
        y[i*step-1,(i-1)*step:i*step]=1./k
    y=np.maximum(y,0.)
    p=y.sum(1)
    z=y/np.where(p[:,None]>0,p[:,None],1.)
    ref=envelope(k,w,depth)
    if (ref is None or abs(p-ref[0]).max()>1.e-9 or
            np.max(abs(p@z-1/k))>1.e-9 or z.max()>w/k+1.e-9):
        raise ArithmeticError("Pooled law fails coupling checks")
    return schedule(p,z,stride)


def profile(plan):
    """Expected observed positions vs every possible single response length."""
    p=np.asarray(plan["prob"])
    stop=np.arange(1,len(p)+1)*plan["stride"]
    return np.minimum(np.arange(plan["limit"]+1)[:,None],stop)@p


def metrics(lengths,plan):
    """Check expected observed counts and the numbers with strictly positive weights."""
    stride=plan["stride"]
    p=np.asarray(plan["prob"])
    z=np.asarray(plan["rows"])
    lengths=np.asarray(lengths)
    n=lengths.sum(1)
    observed=profile(plan)[lengths].sum(1)
    rounds=profile(plan)[lengths.max(axis=1)]
    k=len(p)
    nz=[]
    ess=[]
    for l in lengths:
        count=np.diff(np.r_[0,np.minimum(l[:,None],np.arange(1,k+1)*stride).sum(0)])
        w=z@prefix_kernel(count)
        positive=(w>1.e-10)@count
        nz.append(float(p@positive))
        keep=p>1.e-12
        squared=w[keep]**2@count
        ess.append(float(p[keep]@(count.sum()**2/squared)))
    return dict(mean_seen=float(observed.mean()),seen_fraction=float(observed.sum()/n.sum()),
                positive_fraction=float(sum(nz)/n.sum()),mean_rounds=float(rounds.mean()),
                mean_ess=float(np.mean(ess)),observed_per_round=float(observed.sum()/rounds.sum()))


def evidence(plan,base,groups,pilot):
    from .minimax import spectrum
    v=profile(plan)
    k=len(plan["prob"])
    fit=[r for r in pilot if r["seed"] in (19,29)]
    test=[r for r in pilot if r["seed"]==41]
    out=dict(k=k,leverage=4,depth=plan["rounds"],plans={},groups={})
    laws=dict(coverage=plan,**base)
    for name,x in laws.items():
        assert abs(x["rounds"]-plan["rounds"])<1.e-6
        dif=v-profile(x)
        r=dict(fit=risk_metrics(fit,x),validation=risk_metrics(test,x),
               min_gain=float(dif.min()),max_gain=float(dif.max()),
               gains_32_steps=dif[32::32].tolist())
        p=np.asarray(x["prob"])
        z=np.asarray(x["rows"])
        r["bias_mass"]=float(abs(p@z-1./len(p)).sum()/2)
        if r["bias_mass"]<1.e-8:
            r["worst"]=float(spectrum(p,z)[0][-1])
        out["plans"][name]=r
    for group,rows in groups.items():
        lengths=[]
        for r in rows:
            ref=next(s for s in r["steps"] if s["variant"]=="full")
            lens=sum((g["sequence_lengths"] for g in ref["gpus"]),[])
            assert sum(lens)==ref["tokens"] and len(lens)==32 and max(lens)<=plan["limit"]
            lengths.append(lens)
        out["groups"][group]=dict(batches=len(rows),positions=sum(map(sum,lengths)),
            stats={k:metrics(lengths,v) for k,v in laws.items()})
    return out


def compact_plan(plan):
    """Collapse equal neighboring coefficients by summation by parts."""
    out=[]
    stride=plan["stride"]
    for j,(p,row) in enumerate(zip(plan["prob"],plan["rows"]),1):
        if p<=1.e-13:
            continue
        c=-np.diff(np.r_[row,0.])*np.arange(1,len(row)+1)
        cuts=[[int(k+1)*stride,float(c[k])] for k in np.where(abs(c)>1.e-11)[0]]
        assert abs(sum(x for _,x in cuts)-1.)<1.e-9
        assert cuts[-1][0]<=j*stride
        out.append(dict(p=p,cut=j*stride,terms=cuts))
    return out


def token_plans():
    """No calibration data. The reference budget is the four-block power-law mean."""
    from .transport import power
    mean=64.*float(np.arange(1,5)@power())
    shortest=floor(mean)
    unit=compact_plan(pooled(256,4,mean))
    exact32=compact_plan(pooled(8,4,mean/32.,32))
    same=[dict(cut=r["cut"],p=r["p"],terms=[[r["cut"],1.]]) for r in unit]
    near=[dict(cut=shortest+i,p=abs(1.-i-(mean-shortest)),terms=[[shortest+i,1.]])
          for i in (0,1)]
    plans=dict(unit=unit,unitmean=same,adjacent=near,cover32=exact32)
    for rows in plans.values():
        assert abs(sum(v["p"]*v["cut"] for v in rows)-mean)<1.e-9
    return plans


def coefficients(terms,lengths):
    """Numpy oracle for weights in response-major order."""
    pos=np.concatenate([np.arange(n) for n in lengths])
    result=np.zeros(len(pos))
    for cut,b in terms:
        live=pos<cut
        result[live]+=b/live.sum()
    return result


def compressed_metrics(lengths,plan):
    """Integrate over stopping decisions using only complete lengths, no timed extrapolations."""
    lengths=np.array(lengths)
    n=lengths.sum(1)
    seen=active=effective=rounds=np.zeros(len(n))
    for branch in plan:
        p,h=branch["p"],branch["cut"]
        cuts=branch["terms"]
        count=np.asarray([np.minimum(lengths,s).sum(1) for s,_ in cuts])
        chunks=np.diff(np.vstack([np.zeros(len(n)),count]),axis=0)
        weight=np.flip(np.cumsum(np.flip(np.array([a for _,a in cuts])[:,None]/count,axis=0),axis=0),axis=0)
        assert weight.min()>-1.e-10 and abs((chunks*weight).sum(0)-1.).max()<1.e-9
        seen=seen+p*np.minimum(lengths,h).sum(1)
        active=active+p*(chunks*(weight>1.e-12)).sum(0)
        effective=effective+p/(chunks*weight**2).sum(0)
        rounds=rounds+p*np.minimum(lengths.max(1),h)
    return dict(mean_seen=float(seen.mean()),seen_fraction=float(seen.sum()/n.sum()),
                positive_fraction=float(active.sum()/n.sum()),mean_rounds=float(rounds.mean()),
                mean_ess=float(effective.mean()),observed_per_round=float(seen.sum()/rounds.sum()))
