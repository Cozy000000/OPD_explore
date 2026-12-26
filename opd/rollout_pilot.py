"""Conditional LoRA gradient geometry on real full, uncensored batches."""
import json
from pathlib import Path

import torch
import torch.distributed as dist

from . import runtime
from .distributed import gather_records
from .kernels import _tile
from .training import Training, Stopwatch


@torch.no_grad()
def per_token(xs, xt, ws, wt, chunk=2048):
    """Same FP32 logits + BF16 dH contraction as the fastest baseline."""
    out = torch.empty(len(xs), device=xs.device, dtype=torch.float32)
    dx = torch.empty_like(xs, dtype=torch.float32)
    for i in range(0, len(xs), chunk):
        sl = slice(i,i+chunk)
        stats, dx[sl] = _tile(xs[sl], xt[sl], ws, wt, 1., 0)
        out[sl] = stats[0]
    return out, dx


def position(traj):
    ids, live = traj.inputs()
    j = torch.arange(1, ids.shape[1]+1, device=ids.device)
    return (j[None,:] - traj.prompt[:,None])[live]


def pilot_row(t, seed, it, indices, stride=32):
    draw_seed = 10000*seed+it
    payload = t._rollout(indices, draw_seed, None)
    traj, xs, xt = t._forward(payload, Stopwatch())
    losses, dx = per_token(xs, xt, t.ws, t.wt)
    block = position(traj)//stride
    counts = torch.bincount(block, minlength=256//stride)
    dist.all_reduce(counts)
    n = counts.sum()
    def vjp(d):
        gg = torch.autograd.grad(xs, t.params, d.to(xs.dtype), retain_graph=True)
        out = torch.cat([x.flatten() for x in gg])
        dist.all_reduce(out)
        return out
    grad = vjp(dx/n)
    blocks = torch.stack([vjp((dx/n)*(block[:,None]==k)) for k in range(256//stride)])
    approx_error = (blocks.sum(0)-grad).norm()/grad.norm()
    gram = blocks.double() @ blocks.double().T
    # The Gram matrix suffices for comparing any block-constant weighting rule.
    totals = torch.stack([losses[block==k].sum() for k in range(256//stride)])
    dist.all_reduce(totals)
    t.optimizer.zero_grad(set_to_none=True)
    for p, g in zip(t.params, grad.split([p.numel() for p in t.params])):
        p.grad = g.view_as(p)
    t.optimizer.step()
    pieces = gather_records(dict(lengths=traj.response.tolist(), ended=traj.ended.tolist(),
                                 prompts=traj.prompt.tolist()))
    return dict(seed=seed, group=it, lengths=pieces[0]["lengths"]+pieces[1]["lengths"],
                ended=pieces[0]["ended"]+pieces[1]["ended"], per_rank=pieces,
                stride=stride, counts=counts.tolist(), gram=gram.tolist(), kl_sum=totals.tolist(),
                tokens=int(n), grad_norm=float(grad.norm()), additivity_error=float(approx_error))


def run_pilot(rank, seeds, steps, file):
    torch.use_deterministic_algorithms(True)
    trainer = Training(rank, True)
    path = runtime.ROOT/file
    saved = json.loads(path.read_text()) if path.exists() else []
    rows = []
    for seed in seeds:
        prior = [r for r in saved if r['seed']==seed]
        if [r['group'] for r in prior]==list(range(steps)):
            rows.extend(prior)
            continue
        trainer.reset(seed)
        indices = trainer.data.order(seed, steps*32)
        for i in range(steps):
            row = pilot_row(trainer, seed, i, indices[i*32:i*32+32])
            if rank==1:
                print(seed, i, row['counts'], round(row['additivity_error'],5), flush=True)
                rows.append(row)
                runtime.save(file, rows)
        trainer.check_replica()
    if rank==1:
        runtime.save(file.replace(".json","_environment.json"),runtime.manifest())
