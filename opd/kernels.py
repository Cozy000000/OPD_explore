"""CUDA paths with FP32 logit buffers bounded by a token or vocabulary tile."""
import torch
import triton
import triton.language as tl

from .gemm import product
from .loss import project


@triton.jit
def _row_stats(Z, T, STATS, WEIGHTS, rows, vocab, SCALE: tl.constexpr,
               MODE: tl.constexpr, BLOCK: tl.constexpr):
    # MODE 0: per-token instantaneous pullback. MODE 1: local covariance.
    # MODE 2: keep only three row scalars for two-pass projection.
    r = tl.program_id(0).to(tl.int64)
    zptr = Z + r * vocab
    tptr = T + r * vocab
    idx = tl.arange(0, BLOCK)
    ms = -float("inf")
    mt = -float("inf")
    zs = 0.0
    zt = 0.0
    first = 0.0
    for start in range(0, vocab, BLOCK):
        j = start + idx
        live = j < vocab
        z = tl.load(zptr + j, mask=live, other=-float("inf"))
        t = tl.load(tptr + j, mask=live, other=-float("inf"))
        ns = tl.maximum(tl.max(z, 0), ms)
        nt = tl.maximum(tl.max(t, 0), mt)
        recenter = tl.exp(ms - ns)
        exp_s = tl.exp(z - ns)
        zs = zs * recenter + tl.sum(exp_s, 0)
        zt = zt * tl.exp(mt - nt) + tl.sum(tl.exp(t - nt), 0)
        first = first * recenter + tl.sum(exp_s * tl.where(live, z - t, 0.), 0)
        ms = ns
        mt = nt
    mu = first / zs
    if MODE == 0:
        tl.store(STATS + r, mu + ((mt - ms) + (tl.log(zt) - tl.log(zs))))
    else:
        tl.store(STATS + r, ms + tl.log(zs))
        tl.store(STATS + rows + r, mt + tl.log(zt))
        tl.store(STATS + rows * 2 + r, mu)
    if MODE != 2:
        for start in range(0, vocab, BLOCK):
            j = start + idx
            live = j < vocab
            z = tl.load(zptr + j, mask=live, other=0.)
            t = tl.load(tptr + j, mask=live, other=0.)
            p = tl.exp(z - ms) / zs
            g = p * ((z - t) - mu)
            if MODE == 1:
                tl.store(WEIGHTS + r * vocab + j, p, mask=live)
                tl.store(WEIGHTS + (r + rows) * vocab + j, g, mask=live)
            else:
                tl.store(WEIGHTS + r * vocab + j, g * SCALE, mask=live)


@triton.jit
def _pullback(Z, T, LS, MU, GRAD, vocab, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    idx = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = idx < vocab
    offsets = r * vocab + idx
    z = tl.load(Z + offsets, live, other=0.)
    t = tl.load(T + offsets, live, other=0.)
    g = tl.exp(z - tl.load(LS + r)) * ((z - t) - tl.load(MU + r))
    tl.store(GRAD + offsets, g * SCALE, mask=live)


@triton.jit
def _merge_cov(LEFT, RIGHT, ACC, LOCAL, rows, dim, BLOCK: tl.constexpr):
    # Scalar state must remain immutable until every CTA has read it.
    i = tl.program_id(0)
    row = i // tl.cdiv(dim, BLOCK)
    j = i % tl.cdiv(dim, BLOCK) * BLOCK + tl.arange(0, BLOCK)
    valid = j < dim
    offset = row * dim + j
    stride = rows * dim
    la = tl.load(LEFT + row)
    lb = tl.load(RIGHT + row)
    da = tl.load(LEFT + 2 * rows + row)
    db = tl.load(RIGHT + 2 * rows + row)
    s = tl.maximum(la, lb)
    u, v = tl.exp(la - s), tl.exp(lb - s)
    a, b = u / (u + v), v / (u + v)
    ma = tl.load(ACC + offset, valid, other=0.)
    mb = tl.load(LOCAL + offset, valid, other=0.)
    ca = tl.load(ACC + stride + offset, valid, other=0.)
    cb = tl.load(LOCAL + stride + offset, valid, other=0.)
    cross = a * b * (da - db) * (ma - mb)
    tl.store(ACC + offset, a * ma + b * mb, valid)
    tl.store(ACC + stride + offset, a * ca + b * cb + cross, valid)


@triton.jit
def _merge_rows(A, B, n, BLOCK: tl.constexpr):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = j < n
    ls, rs = tl.load(A + j, valid, other=0.), tl.load(B + j, valid, other=0.)
    lt, rt = tl.load(A + n + j, valid, other=0.), tl.load(B + n + j, valid, other=0.)
    x = tl.load(A + 2 * n + j, valid, other=0.)
    y = tl.load(B + 2 * n + j, valid, other=0.)
    m, t = tl.maximum(ls, rs), tl.maximum(lt, rt)
    a, b = tl.exp(ls - m), tl.exp(rs - m)
    tl.store(A + j, m + tl.log(a + b), valid)
    tl.store(A + n + j, t + tl.log(tl.exp(lt - t) + tl.exp(rt - t)), valid)
    tl.store(A + 2 * n + j, (a * x + b * y) / (a + b), valid)


@triton.jit
def _split(VALUES, HI, LO, n, BLOCK: tl.constexpr):
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(VALUES + j, j < n, other=0.)
    hi = x.to(tl.bfloat16)
    tl.store(HI + j, hi, j < n)
    tl.store(LO + j, x - hi.to(tl.float32), j < n)


def _contract(weights, head, compensate):
    if not compensate:
        return product(weights, head)
    # Splitting only the incoming probabilities/adjoints is enough: the head
    # itself is already BF16. Count both GEMMs in timings and FLOP accounting.
    hi = torch.empty_like(weights, dtype=torch.bfloat16)
    lo = torch.empty_like(hi)
    _split[(triton.cdiv(weights.numel(), 1024),)](weights, hi, lo, weights.numel(), 1024)
    return product(hi, head).add_(product(lo, head))


def _tile(xs, xt, ws, wt, tau, mode, compensate=False):
    n, v = len(xs), len(ws)
    s, t = project(xs, ws, tau), project(xt, wt, tau)
    stats = xs.new_empty((3 if mode else 1, n), dtype=torch.float32)
    dtype = torch.float32 if compensate else xs.dtype
    weights = xs.new_empty(((2 if mode == 1 else 1) * n, v), dtype=dtype) if mode != 2 else stats
    block = min(4096, triton.next_power_of_2(v))
    _row_stats[(n,)](s, t, stats, weights, n, v, 1. / tau, mode, block,
                     num_warps=8 if block >= 2048 else 4)
    return stats, _contract(weights, ws, compensate) if mode != 2 else None


def _fused_tokens(xs, xt, ws, wt, tau, chunk, compensate):
    grad = torch.empty_like(xs, dtype=torch.float32)
    losses = xs.new_empty((len(xs),), dtype=torch.float32)
    for lo in range(0, len(xs), chunk):
        a = slice(lo, lo + chunk)
        local, dx = _tile(xs[a], xt[a], ws, wt, tau, 0, compensate)
        losses[a] = local[0]
        grad[a] = dx
    return losses.sum(), grad


def _vocab(xs, xt, ws, wt, tau, chunk, cov, compensate):
    rows, dim = xs.shape
    totals, moments = None, None
    for i in range(0, len(ws), chunk):
        a = slice(i, i + chunk)
        stats, local = _tile(xs, xt, ws[a], wt[a], tau, 1 if cov else 2, compensate)
        if totals is None:
            totals, moments = stats, local
        else:
            if cov:
                _merge_cov[(rows * triton.cdiv(dim, 256),)](
                    totals, stats, moments, local, rows, dim, 256)
            _merge_rows[(triton.cdiv(rows, 256),)](totals, stats, rows, 256)
    ls, lt, mu = totals
    loss = (mu + (lt - ls)).sum()
    if cov:
        return loss, moments[rows:] / tau
    grad = torch.zeros_like(xs, dtype=torch.float32)
    for i in range(0, len(ws), chunk):
        a = slice(i, i + chunk)
        z, t = project(xs, ws[a], tau), project(xt, wt[a], tau)
        g = torch.empty_like(z, dtype=torch.float32 if compensate else xs.dtype)
        _pullback[(rows, triton.cdiv(len(ws[a]), 1024))](
            z, t, ls, mu, g, len(ws[a]), 1. / tau, 1024)
        grad.add_(_contract(g, ws[a], compensate))
    return loss, grad


def _liger(xs, xt, ws, wt, tau, fp32):
    from liger_kernel.ops import fused_linear_jsd as impl
    # Keep vendored code immutable. PyTorch 2.7 lacks out_dtype; provide
    # a matched FP32-output GEMM in the separately labelled comparison.
    if fp32:
        from types import FunctionType
        fn = impl.fused_linear_jsd_forward
        namespace = dict(fn.__globals__, _project_to_float32=lambda x, w: product(x, w, transpose=True))
        run = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__)
    else:
        run = impl.fused_linear_jsd_forward
    loss, grad, _ = run(xs, ws, xt, wt, None, 1., -100, False, tau, None)
    return loss * len(xs), grad.float() * len(xs)


def dispatch(xs, xt, ws, wt, tau, method, chunk):
    if not xs.is_cuda or xs.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Triton requires BF16/FP32 inputs on CUDA")
    if method in ("liger", "liger_fp32"):
        return _liger(xs, xt, ws, wt, tau, method == "liger_fp32")
    compensate = method.endswith("_comp")
    method = method.removesuffix("_comp")
    if compensate and xs.dtype != torch.bfloat16:
        raise ValueError("Compensation requires BF16 operands")
    if method == "fused_tokens":
        return _fused_tokens(xs, xt, ws, wt, tau, chunk, compensate)
    if method in ("fused_cov", "fused_recompute"):
        return _vocab(xs, xt, ws, wt, tau, chunk, method == "fused_cov", compensate)
    if method == "nitro_frozen":
        from .nitro import frozen
        return frozen(xs, xt, ws, wt, tau, chunk)
    raise ValueError(f"Unknown loss method {method}")
