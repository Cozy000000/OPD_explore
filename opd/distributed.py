"""Two-rank NCCL placement for frozen, replicated output heads."""
from datetime import timedelta
import json
import os
import uuid

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors import safe_open

from . import runtime
from .loss import evaluate


def _worker(rank, init, fn, args):
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if torch.cuda.mem_get_info()[0] < 70 * 2**30:
        raise RuntimeError(f"Device {rank} is occupied, refusing to oversubscribe")
    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=2,
                            timeout=timedelta(minutes=5), device_id=torch.device("cuda", rank))
    try:
        dist.barrier()
        fn(rank, *args)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def launch(fn, *args):
    runtime.check_space()
    pair=os.environ.get("OPD_PAIR","0,1")
    if pair not in runtime.PAIRS or os.environ.get("CUDA_VISIBLE_DEVICES") != pair or torch.cuda.device_count()!=2:
        raise RuntimeError("Each distributed job requires precisely its two selected GPUs")
    if pair=="2,3" and fn.__module__ not in ("opd.deployment","opd.long_run","opd.math_run"):
        raise ValueError("GPUs 2 and 3 are assigned to the independent decoder trials")
    if pair=="4,5" and fn.__module__!="opd.long_math":
        raise ValueError("GPUs 4 and 5 are assigned to the extended MATH trials")
    store = runtime.ROOT / f"store-{uuid.uuid4().hex}"
    try:
        mp.spawn(_worker, args=(store.as_uri(), fn, args), nprocs=2, join=True)
    finally:
        store.unlink(missing_ok=True)


def barrier():
    dist.barrier()
    torch.cuda.synchronize()


def load_head(path, key):
    index = path / "model.safetensors.index.json"
    shard = json.loads(index.read_text())["weight_map"][key] if index.exists() else "model.safetensors"
    with safe_open(path / shard, framework="pt", device="cpu") as f:
        return f.get_tensor(key).to("cuda", torch.bfloat16)


def gather_records(value):
    combined = [None, None]
    dist.all_gather_object(combined, value)
    return combined


def average_gradients(params):
    """Sum local contributions already divided by the global token count."""
    flat = torch.cat([p.grad.flatten() for p in params])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    for p, grad in zip(params, flat.split([p.numel() for p in params])):
        p.grad = grad.view_as(p)


@torch.no_grad()
def placed(local, ws, wt, method, chunk, placement, tile=0, *, return_fp32=False,
           on_ready=None):
    """One local hidden input per rank: teacher=0 and student=1.

    Returns mean KL and dH on rank 1 only. tile=0 is the synchronous baseline.
    NCCL transfers run on its own streams. Work.wait orders the consuming stream
    against that tile without synchronizing the CPU or later transfers.
    """
    if placement not in ("student", "teacher"):
        raise ValueError(placement)
    rank = dist.get_rank()
    computing = int(placement == "student")
    n = len(local)
    if n == 0:
        raise ValueError("Cannot exchange an empty supervised batch")
    tile = tile or n
    other_dim = ws.shape[1] if rank == 0 else wt.shape[1]
    opposite = 1 - rank
    transfer = (torch.empty((n, other_dim), dtype=local.dtype, device=local.device)
                if rank == computing else local.detach().contiguous())
    wire_type = torch.float32 if return_fp32 else local.dtype
    grad = torch.empty((n, ws.shape[1]), dtype=wire_type, device=local.device) if (
        rank == 1 or placement == "teacher") else None
    loss = torch.zeros((), device=local.device, dtype=torch.float32)
    sections = [slice(i, min(n, i + tile)) for i in range(0, n, tile)]
    send_or_recv = dist.irecv if rank == computing else dist.isend
    requests = [send_or_recv(transfer[a], opposite) for a in sections]
    responses = []
    for a, req in zip(sections, requests):
        req.wait()
        if rank == computing:
            if on_ready is not None and a.start == 0:
                on_ready()
            xs, xt = (local[a], transfer[a]) if rank else (transfer[a], local[a])
            obj, g = evaluate(xs, xt, ws, wt, method=method, chunk=chunk)
            loss.add_(obj)
            grad[a].copy_(g / n)
        if placement == "teacher":
            responses.append((dist.isend if rank == 0 else dist.irecv)(grad[a], opposite))
    if rank == computing:
        loss.div_(n)
    if placement == "teacher":
        for work in responses:
            work.wait()
        (dist.isend if rank == 0 else dist.irecv)(loss, opposite).wait()
    if rank == 1:
        return loss, grad.to(local.dtype)
    return None, None
