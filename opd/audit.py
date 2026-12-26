"""Independent checks for the two candidate mathematical statements."""
import itertools
import torch

from .loss import dense, evaluate, local_stats, merge, reverse_kl


def kl_grad_suite():
    torch.manual_seed(271828)
    errors = {m: {"max_kl": 0., "max_grad": 0.} for m in ("cov", "recompute", "tokens")}
    count = 0
    for vocab, chunk, temp, amp, same in itertools.product(
            (2, 13, 47, 127), (1, 7, 32, 143), (.3, 1., 2.), (.1, 12.), (False, True)):
        ws = torch.randn(vocab, 5, dtype=torch.double)
        x = torch.randn(5, 5, dtype=torch.double) * amp
        if same:
            y, wt = x.clone(), ws + torch.randn_like(ws) * 1e-7
        else:
            y = torch.randn(5, 9, dtype=torch.double) * amp
            wt = torch.randn(vocab, 9, dtype=torch.double)
        loss, grad = dense(x, y, ws, wt, temp)
        for m, err in errors.items():
            obj, dx = evaluate(x, y, ws, wt, temp, m, chunk)
            err["max_kl"] = max(err["max_kl"], abs((obj - loss).item()))
            err["max_grad"] = max(err["max_grad"], (dx - grad).abs().max().item())
        count += 1
    return dict(cases=count, errors=errors)


def loss_and_mixed(left, teacher, ws, wt, n, joint):
    d = ws.shape[1]
    u, h = left[:n*d].view(n, d), left[n*d:2*n*d].view(n, d)
    s = (h @ ws.T).log_softmax(-1)
    t = (teacher.view(n, -1) @ wt.T).log_softmax(-1)
    loss = (s.exp() * (s - t)).sum()
    grad, = torch.autograd.grad(loss, h, create_graph=True)
    return (u * grad).sum() + (left[-1] * loss if joint else 0.)


def mixed_matrix(h, y, ws, wt, u, joint):
    """Rows are all u coordinates, then h coordinates, then optional lambda."""
    p = (h @ ws.T).softmax(-1)
    x = ws.unsqueeze(0) - (p @ ws).unsqueeze(1)
    q = (x * u[:, None, :]).sum(-1, True) * x
    q = q - (q * p.unsqueeze(-1)).sum(1, True)
    a, b = [torch.block_diag(*(-(z * p.unsqueeze(-1)).transpose(1, 2) @ wt))
            for z in (x, q)]
    rows = [a, b]
    if joint:
        qt = (y @ wt.T).softmax(-1)
        rows.append(((qt - p) @ wt).reshape(1, -1))
    return torch.cat(rows)


def witness(ds, dt, v):
    # 1, w_j, w_1 w_j interpolate on 0, +/-e1, e_j and e1+e_j.
    eye = torch.eye(ds, dtype=torch.float64)
    points = [torch.zeros(ds, dtype=torch.float64), eye[0], -eye[0]]
    for j in range(1, ds):
        points.extend((eye[j], eye[0] + eye[j]))
    points += [points[0]] * max(0, v - len(points))
    ws = torch.stack(points[:v])
    x = ws - ws.mean(0)
    features = torch.cat([x, x[:, :1] * x], 1)
    features -= features.mean(0)
    basis = torch.linalg.svd(features, full_matrices=True).U
    r = min(v - 1, 2 * ds)
    wt = torch.zeros(v, dt, dtype=torch.float64)
    wt[:, :min(dt, r)] = basis[:, :min(dt, r)]
    y = torch.zeros(dt, dtype=torch.float64)
    if dt > r and v - 1 > r:
        wt[0, r], wt[-1, r] = 1., -1.
        y[r] = .5
    return ws, wt, y


def rank_suite():
    torch.manual_seed(314159)
    results = []
    for ds, dt, v in itertools.product((1, 2, 3, 5), (1, 2, 4, 7, 12), (2, 4, 6, 9, 13)):
        for use_witness in (True, False):
            n = 2 if use_witness else 1
            if use_witness:
                ws, wt, y1 = witness(ds, dt, v)
                h = torch.zeros(n, ds, dtype=torch.float64)
                y = y1.expand(n, -1).clone()
            else:
                ws, wt, h, y = [torch.randn(*shape, dtype=torch.float64) * .5
                                 for shape in ((v, ds), (v, dt), (n, ds), (n, dt))]
            u = torch.zeros_like(h)
            u[:, 0] = 1.
            for joint in (False, True):
                z = torch.cat((u.flatten(), h.flatten(), h.new_zeros(int(joint))))
                fn = lambda a, b: loss_and_mixed(a, b, ws, wt, n, joint)
                actual = torch.autograd.functional.hessian(fn, (z, y.flatten()))[0][1]
                formula = mixed_matrix(h, y, ws, wt, u, joint)
                rank = int(torch.linalg.matrix_rank(actual, atol=1e-11, rtol=0.))
                expected = min(n * (v - 1), n * dt, n * 2 * ds + int(joint))
                results.append(dict(ds=ds, dt=dt, v=v, n=n, joint=joint,
                                    rank=rank, expected=expected,
                                    err=(formula - actual).abs().max().item()))
    failures = [r for r in results if r["expected"] != r["rank"]]
    return dict(cases=len(results), max_err=max(r["err"] for r in results), failures=failures,
                joint_increases_rank=sum(r["joint"] and r["rank"] == 2*r["ds"]*r["n"]+1
                                         for r in results))


def lora_suite():
    torch.manual_seed(13)
    rand = lambda *shape: torch.randn(*shape, dtype=torch.double)
    ws, wt = rand(57, 9), rand(57, 13)
    x, teacher, frozen = rand(3, 7, 6), rand(3, 7, 13), rand(6, 9)
    a, b = rand(6, 3).requires_grad_(), rand(3, 9).requires_grad_()
    mask = torch.rand(3, 7) > .4
    records = []
    for method in ("dense", "cov", "tokens", "recompute"):
        h = x @ frozen + x @ a @ b
        loss = reverse_kl(h, teacher, ws, wt, mask, temperature=.87, method=method, chunk=8)
        grads = torch.autograd.grad(-1.3 * loss, (a, b))
        records.append(torch.cat([g.flatten() for g in grads]))
    return max((g - records[0]).abs().max().item() for g in records[1:])


def merge_suite():
    torch.manual_seed(37)
    maxerr = 0.
    for scale in (1., 1e-4, 100.):
        w, s, t = [torch.randn(*shape, dtype=torch.double)
                   for shape in ((39, 6), (3, 39), (3, 39))]
        s, t = scale * s, scale * t
        ref = local_stats(s, t, w)
        slices = (slice(0, 1), slice(1, 8), slice(8, 36), slice(36, 39))
        parts = [local_stats(s[:, k], t[:, k], w[k]) for k in slices]
        for a, b, c, d in itertools.permutations(parts):
            for merged in (merge(merge(a, b), merge(c, d)), merge(merge(merge(a, b), c), d)):
                maxerr = max(maxerr, *((x - y).abs().max().item() for x, y in zip(ref, merged)))
    return maxerr
