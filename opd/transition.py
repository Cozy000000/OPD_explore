"""Single-transition correction for AdamW with a lower bound on the saved second moment.

The proof is conditional on the current optimizer state and the entire potential
trajectory. The mean *next* parameter vector is preserved, not its distribution.
"""
import torch
import torch.distributed as dist


def propose(theta,m,v,g,step,*,beta1=.9,beta2=.999,lr=1.e-5,eps=1.e-8,decay=.01):
    """Return the displacement, first moment and second moment of ordinary AdamW."""
    mt=torch.lerp(m,g,1.-beta1)
    vt=beta2*v+(1.-beta2)*g.square()
    direction=(mt/(1.-beta1**step))/((vt/(1.-beta2**step)).sqrt()+eps)
    return -lr*(decay*theta+direction),mt,vt


def reachable(step,beta1=.9,beta2=.999):
    """Largest coefficient satisfying v_t >= kappa m_t^2 for all gradient sequences."""
    if step<=0 or not (0<beta1**2<beta2<1):
        raise ValueError("AdamW geometry requires 0 < beta1^2 < beta2 < 1 and a positive step")
    ratio=beta1**2/beta2
    threshold=(1.-ratio)/(1.-ratio**step)
    return threshold*(1.-beta2)/(1.-beta1)**2,threshold


def feasible_moments(m,v,p,g,step,f,short,beta1=.9,beta2=.999):
    """Clip the prefix state into the exact robust feasible region for all full gradients."""
    k,threshold=reachable(step,beta1,beta2)
    q=1.-f
    if q<threshold-1.e-14:
        raise ValueError("Continuation probability is below the AdamW moment threshold")
    # FP64 prevents cancellation at the boundary. The saved states use FP32.
    dtype=m.dtype
    a,b=v.double()*beta2,m.double()*beta1
    c,d=1.-beta1,1.-beta2
    p=p.double()
    gap=q-threshold
    if gap>1.e-14:
        center=b/(1.-threshold)
        slack=torch.clamp_min(a-k*b.square()/(1.-threshold),0.)
        radius=torch.sqrt(slack*(gap/(k*f*(1.-threshold))))
        ms=torch.clamp(b+c*p,center-radius,center+radius)
        ceiling=(a-k/gap*(b-f*ms).square())/f
    else:
        ms=b/f
        ceiling=a/f
    vs=torch.maximum(k*ms.square(),torch.minimum(a+d*p.square(),ceiling))
    if not short:
        g=g.double()
        ms=(b+c*g-f*ms)/q
        vs=(a+d*g.square()-f*vs)/q
    ms,vs=ms.to(dtype),vs.to(dtype)
    # Keep the inferred moment domain after storage rounding at an active face.
    vs=torch.maximum(vs,ms.square()*(k*(1.+4*torch.finfo(dtype).eps)))
    return ms,vs


def split(theta,m,v,observed,prefix,step,f,short,*,reserve=.5,beta1=.9,beta2=.999,cone=False,
          lr=1.e-5,eps=1.e-8,decay=.01):
    """Given the current branch, construct only its next state and gradient."""
    if not (0<=reserve<=1. and 0<=f<=1. and step>=1):
        raise ValueError("Invalid history, reserve or stop probability")
    cfg=dict(beta1=beta1,beta2=beta2,lr=lr,eps=eps,decay=decay)
    if f in (0.,1.):
        return *propose(theta,m,v,observed,step,**cfg),observed
    q=1.-f
    p=observed if short else prefix
    if p is None:
        raise ValueError("The long branch must also have the prefix gradient")
    d0,m0,_=propose(theta,m,v,p,step,**cfg)
    if cone:
        mu,nu=feasible_moments(m,v,p,observed,step,f,short,beta1,beta2)
    else:
        old=beta2*v
        add=torch.minimum((1-beta2)*p.square(),(1-reserve)*(q/f)*old)
        mu,nu=m0,old+add
    if short:
        return d0,mu,nu,p
    d1,_,_=propose(theta,m,v,observed,step,**cfg)
    weighted=observed+(f/q)*(observed-p)
    disp=d1+(f/q)*(d1-d0)
    if not cone:
        mu=torch.lerp(m,weighted,1.-beta1)
        nu=old+((1.-beta2)*observed.square()-f*add)/q
    return disp,mu,nu,weighted


def prefix_grad(xs,dx,params,pos,visit):
    weight=(pos<visit["cut"]).float()/visit["seen"]
    gradient=(dx*weight[:,None]).to(xs.dtype)
    parts=torch.autograd.grad(xs,params,gradient,retain_graph=True)
    flat=torch.cat([x.flatten() for x in parts])
    dist.all_reduce(flat)
    return flat


def state(params,optimizer):
    if len(optimizer.param_groups)!=1:
        raise ValueError("Expected a single AdamW group")
    group=optimizer.param_groups[0]
    if group["amsgrad"] or group.get("maximize",False):
        raise ValueError("Only standard AdamW is supported")
    buffers=[optimizer.state[p] for p in params]
    if any("step" not in s for s in buffers):
        raise RuntimeError("Warm up AdamW with a complete step before correcting the state")
    step=int(buffers[0]["step"])+1
    m=[s["exp_avg"] for s in buffers]
    v=[s["exp_avg_sq"] for s in buffers]
    flat=[torch.cat([x.detach().flatten() for x in items]) for items in (params,m,v)]
    cfg=dict(beta1=group["betas"][0],beta2=group["betas"][1],lr=group["lr"],
             eps=group["eps"],decay=group["weight_decay"])
    return flat,step,cfg,m,v,buffers


@torch.no_grad()
def correct(params,optimizer,prefix,f,short,reserve=.5,cone=False):
    (theta,m,v),step,cfg,ms,vs,buffers=state(params,optimizer)
    g=torch.cat([p.grad.flatten() for p in params])
    d,mu,nu,wg=split(theta,m,v,g,prefix,step,f,short,reserve=reserve,cone=cone,**cfg)
    sizes=[p.numel() for p in params]
    def shaped(a):
        return [x.view_as(p) for p,x in zip(params,a.split(sizes))]
    torch._foreach_add_(params,shaped(d))
    torch._foreach_copy_(ms+vs,shaped(mu)+shaped(nu))
    torch._foreach_add_([s["step"] for s in buffers],1.)
    for p,gr in zip(params,shaped(wg)):
        p.grad=gr
    return nu.amin()
