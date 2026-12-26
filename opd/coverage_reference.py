"""Minimal standalone reference for the 256-token, fourfold, shared-budget rule.

This file needs only PyTorch. The optimized Qwen3 runner implements the same
formula on packed live tokens. Here a mask is explicit for integration with
other trainers. Use a separate random stream for selecting the cutoff.
"""
import math

import torch
import torch.distributed as dist


MEAN = 64. * sum(1. / math.sqrt(j) for j in range(1, 5))
A1 = MEAN - 178.
A0 = .5 - A1
LAW = ((132, A0), (133, A1), (192, .25), (256, .25))


def sample_stop(u):
    """Pass one uniform [0,1) value shared by the global synchronous batch."""
    if not 0. <= u < 1.:
        raise ValueError("A uniform variate in [0,1) is required")
    cumulative = 0.
    for h, probability in LAW:
        cumulative += probability
        if u < cumulative:
            return h
    return 256


def _terms(h):
    if h in (132, 133):
        return [(h, 1.)]
    if h == 192:
        return [(132, -4.*A0), (133, -4.*A1), (192, 3.)]
    if h == 256:
        return [(192, -3.), (256, 4.)]
    raise ValueError("Expected a shared cutoff of 132, 133, 192, or 256")


@torch.no_grad()
def balanced_positions(pos, total, stop, *, process_group=None):
    """Four-stop weights with a minimum-square completion at the last two stops.

    pos contains only valid response positions, counted from zero. total is
    the global observed count on this branch. All counters through 192 are
    reconstructible on the 256 branch, even when EOS was generated at 192.
    """
    if stop not in (132,133,192,256):
        raise ValueError("Unknown stop")
    one=torch.ones_like(pos,dtype=torch.float64)
    if stop==132:
        return one/total
    ends=[132] if stop==133 else [132,133,191,192]
    cuts=torch.tensor(ends,device=pos.device)
    count=(pos[:,None]<cuts).sum(0)
    if process_group is not None:
        dist.all_reduce(count,group=process_group)
    n0=count[0].double()
    if stop==133:
        return (one/total-A0*(pos<132).double()/n0)/(1.-A0)

    n1,prev,n=count[1:].double().unbind()
    upper=n+64.*(n-prev)
    # Each coordinate in A is the sum of prior probability times weight.
    a1=A1/((1.-A0)*n1)
    a0=a1+(.5*A0/(1.-A0))/n0
    # Project 2/n - 2 A onto the capped simplex. The first group has
    # the least slack. Redistribute any excess uniformly to later groups.
    cap=4./upper
    e0=(2./n+2.*a0-cap).clamp_min(0.)
    shift=e0*n0/(n-n0).clamp_min(1.)
    e1=(2./n+2.*a1+shift-cap).clamp_min(0.)
    z0=2./n-2.*a0-e0
    z1=2./n-2.*a1+shift-e1
    z2=2./n+shift+e1*(n1-n0)/(n-n1).clamp_min(1.)
    group=(pos>=132).long()+(pos>=133).long()+(pos>=192).long()
    zero=torch.zeros_like(z0)
    z=torch.stack((z0,z1,z2,zero))
    if stop==256:
        z=4./total.double()-4.*torch.stack((a0,a1,zero,zero))-z
    return z[group].clamp_min(0.)


@torch.no_grad()
def weights(valid, stop, *, process_group=None, balanced=False):
    """Return globally normalized FP64 weights over [batch, response time].

    valid is a boolean prefix mask. Count the sampled EOS when it occurs.
    Exclude prompt tokens, and pad up to the selected stop or beyond.
    Use process_group=dist.group.WORLD to aggregate counts across data ranks.
    With None this function treats the input as a complete batch.
    """
    terms = _terms(stop)
    if valid.dtype != torch.bool or valid.ndim != 2 or valid.shape[1] < stop:
        raise ValueError("Expected a 2D boolean mask padded to at least the selected horizon")
    if torch.any(valid[:, stop:]) or torch.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError("The mask may contain only contiguous prefixes through the selected stop")
    if balanced:
        total=valid.sum()
        if process_group is not None:
            dist.all_reduce(total,group=process_group)
        if not total:
            raise ValueError("The global batch must contain at least one valid token")
        pos=torch.arange(valid.shape[1],device=valid.device).expand_as(valid)[valid]
        result=torch.zeros_like(valid,dtype=torch.float64)
        result[valid]=balanced_positions(pos,total,stop,process_group=process_group)
        return result
    counts = torch.stack([valid[:, :k].sum() for k, _ in terms])
    if process_group is not None:
        dist.all_reduce(counts, group=process_group)
    if not counts[0]:
        raise ValueError("The global batch must contain at least one valid token")
    result = torch.zeros_like(valid, dtype=torch.float64)
    for i, (end, multiplier) in enumerate(terms):
        result[:, :end].add_(multiplier / counts[i].double())
    return result.masked_fill_(~valid, 0.).clamp_min_(0.)


def loss(per_token, valid, stop, *, process_group=None, average_gradients=False, balanced=False):
    """Weight unreduced per-position student losses, e.g. full reverse KL.

    The training loop must sum gradients over the process group. If the
    wrapper averages gradients, pass average_gradients=True to compensate.
    Use the same stop on every rank. Return a scalar local contribution.
    """
    if per_token.shape != valid.shape or per_token.device != valid.device or not per_token.is_floating_point():
        raise ValueError("Expected a floating loss matrix on the same device and shape as valid")
    w = weights(valid, stop, process_group=process_group,balanced=balanced)
    if average_gradients:
        if process_group is None:
            raise ValueError("Gradient averaging needs the explicit process group")
        w = w * dist.get_world_size(group=process_group)
    dtype = torch.float64 if per_token.dtype == torch.float64 else torch.float32
    return (per_token.masked_fill(~valid, 0.).to(dtype) * w.to(dtype)).sum()
