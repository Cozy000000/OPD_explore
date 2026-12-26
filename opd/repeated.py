"""Return traffic and multiple exact reverse-KL updates with a public initial head."""
from itertools import product

import torch
from torch.nn import functional as F

from . import head_theory as h


def return_count(n,d,t,v,r,mode="both",kl=False):
    m=v-1
    if min(n,d,t,r)<1 or r>d or m<d+r or mode not in h.MODES:
        raise ValueError("Outside the return theorem's sufficient conditions")
    k,b=min(n,d),min(n,r)
    delta=dict(frozen=0,A=r*k,B=b*(m-d),both=b*(m-d)+r*(k-b),dense=k*(m-d))
    return min(n*min(t,m),n*d+delta[mode]+int(kl))


def verify_returns():
    rows=[]
    for idx,(d,r) in enumerate(((1,1),(2,1),(2,2),(3,1),(3,2),(4,4))):
        for n,m in product(sorted({1,r,d,3*r-1,3*d+1}),sorted({d+r,2*d+r,5*d+1})):
            for width in sorted({1,d,min(m,d+1),min(m,2*d),m}):
                x=h.draw(n,d,m,width,r,709031+idx*1000+n*100+m*5+width)
                for mode in h.MODES:
                    z=h.derivative(x,mode)[0]
                    # Omit h multiplier rows. What remains is the Jacobian of the
                    # requested vector against teacher inputs at fixed H.
                    z=torch.cat((z[:-1-n*d],z[-1:]))
                    rank=[int(torch.linalg.matrix_rank(val)) for val in (z[:-1],z)]
                    values=[return_count(n,d,width,m+1,r,mode,q) for q in (False,True)]
                    assert rank==values,(idx,n,m,width,mode,rank,values)
                    rows.append(dict(n=n,d=d,r=r,m=m,t=width,mode=mode,rank=rank))
    return rows


def calls(draw,mode,eta,steps=3):
    """Three successive optimizer updates, differentiating their entire state history.

    Here the inputs to distinct calls are treated as independent real arrays.
    We use a smooth RMS update to keep a nonconstant second-moment state.
    """
    n,d=draw.h.shape
    m,t=draw.t.shape
    r=len(draw.a)
    a0,b0=draw.a,draw.b
    if mode=="dense":
        a0,b0=torch.eye(d,dtype=draw.s.dtype),draw.s
    base=draw.s-b0@a0
    def objective(z,y,a,b):
        logp=F.pad(z@(base+b@a).T,(0,1)).log_softmax(1)
        logq=F.pad(y@draw.t.T,(0,1)).log_softmax(1)
        return (logp.exp()*(logp-logq)).sum()
    vg=torch.func.grad_and_value(objective,argnums=(0,2,3))
    train_a=mode in ("A","both")
    train_b=mode in ("B","dense","both")
    def update(x,g,p):
        p=.9*p+.1*g.square()
        return x-.002*g/torch.sqrt(.01+p),p
    def output(z,y):
        a,b=a0,b0
        pa,pb=torch.zeros_like(a),torch.zeros_like(b)
        results=[]
        for i in range(steps):
            (gh,ga,gb),value=vg(z[i],y[i],a,b)
            row=[gh.flatten()]
            if train_a:
                row.append(ga.flatten())
                a,pa=update(a,ga,pa)
            if train_b:
                row.append(gb.flatten())
                b,pb=update(b,gb,pb)
            if eta:
                row.append(value.view(1))
            results.append(torch.cat(row))
        return torch.stack(results)
    draws=[draw]+[h.draw(n,d,m,t,r,240901+i) for i in range(1,steps)]
    z,y,u=[torch.stack([getattr(k,f) for k in draws]) for f in ("h","y","u")]
    result=output(z,y)
    coeff=torch.linspace(.6,1.4,steps,dtype=z.dtype)
    nh=n*d
    inputs=torch.cat((z.flatten(1),u.flatten(1),torch.zeros_like(result[:,nh:])),dim=1)
    def scalar(xx,yy):
        vectors=output(xx[:,:nh].reshape_as(z),yy)
        return ((vectors*xx[:,nh:]).sum(1)*coeff).sum()
    mixed=torch.func.jacfwd(torch.func.grad(scalar),argnums=1)(inputs,y)
    ret=torch.func.jacfwd(output,argnums=1)(z,y)
    def flatten(x):
        return x.reshape(steps*x.shape[1],steps*n*t)
    def diagonal(x):
        return [int(torch.linalg.matrix_rank(x[i,:,i].flatten(1))) for i in range(steps)]
    total=int(torch.linalg.matrix_rank(flatten(mixed)))
    down=int(torch.linalg.matrix_rank(flatten(ret)))
    c=h.cost(n,d,t,m+1,r,mode,eta)
    q=return_count(n,d,t,m+1,r,mode,eta)
    # These diagonal blocks include derivatives from later uses of the same state.
    # The triangular Jacobian of replies gives the conditional return ranks.
    assert [total,down]==[steps*c,steps*q],(mode,n,d,m,t,eta,total,down,c,q)
    rdiag=diagonal(ret)
    assert rdiag==[q]*steps
    upper=max(float(ret[i,:,j].abs().max()) for i in range(steps) for j in range(i+1,steps))
    lower=max(float(ret[j,:,i].abs().max()) for i in range(steps) for j in range(i+1,steps))
    assert upper==0 and (lower>0)==(mode!="frozen")
    return dict(n=n,d=d,m=m,t=t,r=r,mode=mode,eta=int(eta),stages=steps,rank=total,
                returned=down,return_diagonal=rdiag,upper=upper,lower=lower,
                expected=[c,q],mixed_diagonal=diagonal(mixed))


def real():
    rows=[]
    for r in (1,8,64,128):
        def count(n):
            return (n*4096,return_count(n,1024,4096,151936,r),
                    h.cost(n,1024,4096,151936,r))
        a=next(n for n in range(1,20000) if count(n)[1]<count(n)[0])
        b=next(n for n in range(1,20000) if count(n)[2]<count(n)[0])
        rows.append(dict(rank=r,first_return=a,first_total=b,
                         cases={str(n):list(count(n)) for n in (a-1,a,b-1,b,512,8192)}))
    return rows


def run():
    torch.set_num_threads(1)
    rows=verify_returns()
    seq=[]
    for idx,shape in enumerate([(1,2,11,3,1),(3,2,11,9,1),(7,2,11,10,1),(6,2,11,11,2)]):
        x=h.draw(*shape,22131+idx)
        for mode,eta in product(h.MODES,(False,True)):
            try:
                h.cost(shape[0],shape[1],shape[3],shape[2]+1,shape[4],mode,eta)
            except ValueError:
                continue
            seq.append(calls(x,mode,eta))
    return dict(rows=rows,sequence=seq,thresholds=real())
