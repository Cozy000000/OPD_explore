"""Exact reverse KL and its first-order pullback through a frozen linear head.

The internal interface always returns (sum of losses, unnormalised dH).
Normalise once at the boundary, including for uneven distributed batches.
"""
import math
from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable

from .gemm import product


class Stats(NamedTuple):
    log_s: torch.Tensor
    log_t: torch.Tensor
    mu: torch.Tensor
    mean_w: torch.Tensor
    cov: torch.Tensor


def merge(a, b):
    """Parallel weighted covariance. log_t uses teacher masses independently."""
    ls = torch.logaddexp(a.log_s, b.log_s)
    lt = torch.logaddexp(a.log_t, b.log_t)
    mx = torch.maximum(a.log_s, b.log_s)
    u, v = (a.log_s - mx).exp(), (b.log_s - mx).exp()
    alpha, beta = u / (u + v), v / (u + v)
    shift = (alpha * beta * (a.mu - b.mu)) * (a.mean_w - b.mean_w)
    return Stats(ls, lt, alpha * a.mu + beta * b.mu,
                 alpha * a.mean_w + beta * b.mean_w,
                 alpha * a.cov + beta * b.cov + shift)


def project(x, w, temperature):
    out = product(x, w, transpose=True)
    if temperature != 1.:
        out.mul_(1. / temperature)
    return out


def local_stats(s, t, ws):
    ls, lt = s.logsumexp(-1, keepdim=True), t.logsumexp(-1, keepdim=True)
    p = s.softmax(-1)
    d = s - t
    mu = (p * d).sum(-1, keepdim=True)
    weights = torch.cat((p, p * (d - mu)), 0)
    mean_w, cov = product(weights.to(ws.dtype), ws).chunk(2, dim=0)
    return Stats(ls, lt, mu, mean_w, cov)


def covariance(xs, xt, ws, wt, temperature, chunk):
    acc = None
    for i in range(0, len(ws), chunk):
        a = slice(i, i + chunk)
        block = local_stats(project(xs, ws[a], temperature),
                            project(xt, wt[a], temperature), ws[a])
        acc = block if acc is None else merge(acc, block)
    return (acc.mu + (acc.log_t - acc.log_s)).sum(), acc.cov / temperature


def tokens(xs, xt, ws, wt, temperature, chunk):
    loss = xs.new_zeros((), dtype=torch.float64 if xs.dtype == torch.float64 else torch.float32)
    grad = torch.empty_like(xs, dtype=loss.dtype)
    for i in range(0, len(xs), chunk):
        a = slice(i, i + chunk)
        s = project(xs[a], ws, temperature)
        t = project(xt[a], wt, temperature)
        p = s.softmax(-1)
        d = s - t
        mu = (p * d).sum(-1, keepdim=True)
        loss += (mu.flatten() + (t.logsumexp(-1) - s.logsumexp(-1))).sum()
        grad[a] = product((p * (d - mu)).to(ws.dtype), ws)
    return loss, grad / temperature


def recompute(xs, xt, ws, wt, temperature, chunk):
    """Frozen-head two-pass comparator. No teacher gradient and no dW."""
    ls = lt = mu = None
    for i in range(0, len(ws), chunk):
        a = slice(i, i + chunk)
        s, t = project(xs, ws[a], temperature), project(xt, wt[a], temperature)
        block_s, block_t = s.logsumexp(-1, True), t.logsumexp(-1, True)
        block_mu = (s.softmax(-1) * (s - t)).sum(-1, True)
        if ls is None:
            ls, lt, mu = block_s, block_t, block_mu
        else:
            new_s = torch.logaddexp(ls, block_s)
            mu = (ls - new_s).exp() * mu + (block_s - new_s).exp() * block_mu
            ls, lt = new_s, torch.logaddexp(lt, block_t)
    grad = torch.zeros_like(xs, dtype=mu.dtype)
    for i in range(0, len(ws), chunk):
        a = slice(i, i + chunk)
        s, t = project(xs, ws[a], temperature), project(xt, wt[a], temperature)
        grad.add_(product(((s - ls).exp() * (s - t - mu)).to(ws.dtype), ws[a]))
    return (mu + (lt - ls)).sum(), grad / temperature


def dense(xs, xt, ws, wt, temperature):
    """Autograd oracle. Upcast the operands, not just the rounded logits."""
    dtype = torch.float64 if xs.dtype == torch.float64 else torch.float32
    with torch.enable_grad():
        x = xs.detach().to(dtype).requires_grad_(True)
        logp = (x @ ws.detach().to(dtype).T / temperature).log_softmax(-1)
        logq = (xt.detach().to(dtype) @ wt.detach().to(dtype).T / temperature).log_softmax(-1)
        loss = (logp.exp() * (logp - logq)).sum()
        dx, = torch.autograd.grad(loss, x)
    return loss.detach(), dx


@torch.no_grad()
def evaluate(xs, xt, ws, wt, temperature=1., method="cov", chunk=4096):
    if xs.ndim != 2 or xt.ndim != 2 or len(xs) != len(xt):
        raise ValueError("Pass aligned, compact 2D hidden states")
    if (ws.ndim != 2 or wt.ndim != 2 or ws.shape != (len(wt), xs.shape[1])
            or wt.shape[1] != xt.shape[1] or len(ws) == 0):
        raise ValueError("Incompatible or empty output heads")
    if any(x.device != xs.device or x.dtype != xs.dtype for x in (xt, ws, wt)):
        raise ValueError("All inputs must have the same device and dtype")
    if chunk <= 0 or temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("Require a positive chunk size and finite positive temperature")
    if not len(xs):
        dtype = torch.float64 if xs.dtype == torch.float64 else torch.float32
        return xs.new_zeros((), dtype=dtype), torch.zeros_like(xs, dtype=dtype)
    if method == "dense":
        return dense(xs, xt, ws, wt, temperature)
    native = {"tokens": tokens, "cov": covariance, "recompute": recompute}
    if method in native:
        return native[method](xs, xt, ws, wt, temperature, chunk)
    from .kernels import dispatch
    return dispatch(xs, xt, ws, wt, temperature, method, chunk)


class _Exact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xs, xt, ws, wt, temperature, method, chunk):
        loss, grad = evaluate(xs, xt, ws, wt, temperature, method, chunk)
        ctx.save_for_backward(grad)
        ctx.dtype = xs.dtype
        ctx.n = max(1, len(xs))
        return loss / ctx.n

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        grad, = ctx.saved_tensors
        return (grad * (upstream / ctx.n)).to(ctx.dtype), None, None, None, None, None, None


def reverse_kl(hs, ht, ws, wt, mask=None, temperature=1., *, method="cov", chunk=4096):
    """Mean KL(student || teacher), with derivatives only for hs.

    mask is boolean and aligned with prediction positions, not target tokens.
    Empty selections have a differentiable zero loss. No second derivatives.
    """
    if ws.requires_grad:
        raise ValueError("Student head must be frozen, including any tied embedding")
    if hs.shape[:-1] != ht.shape[:-1] or hs.ndim < 2:
        raise ValueError("Mismatched prediction positions")
    if mask is not None:
        if mask.shape != hs.shape[:-1] or mask.dtype != torch.bool:
            raise ValueError("Mask must be boolean and aligned with prediction positions")
        hs, ht = hs[mask], ht[mask]
    return _Exact.apply(hs.reshape(-1, hs.shape[-1]), ht.detach().reshape(-1, ht.shape[-1]),
                        ws, wt.detach(), temperature, method, chunk)
