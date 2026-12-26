"""Three isolated NCCL groups, two devices per frozen-head worker."""
from datetime import timedelta
import os
import uuid
from . import runtime


def worker(i, task, urls, inventory, gate):
    k,rank = divmod(i,2)
    runtime.select_pair(runtime.PAIRS[k])
    import torch
    import torch.distributed as dist
    from . import width_engine
    pair = runtime.PAIRS[k].replace(",","")
    assert os.environ["CUDA_VISIBLE_DEVICES"]==runtime.PAIRS[k]
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    assert torch.cuda.device_count()==2 and str(torch.cuda.get_device_properties(rank).uuid)==inventory[pair][rank]
    if torch.cuda.mem_get_info()[0] < 70*2**30:
        raise RuntimeError(f"GPU {pair[rank]} occupied")
    dist.init_process_group("nccl", init_method=urls[k], rank=rank, world_size=2,
                            timeout=timedelta(minutes=10), device_id=torch.device("cuda",rank))
    try:
        width_engine.execute(rank,k,task,gate)
    finally:
        dist.destroy_process_group()


def launch(task):
    import torch.multiprocessing as mp
    from . import width_plan as p
    from .analysis import read
    assert task in p.SEEDS and p.protocol()==read(p.PROTO)
    runtime.check_space()
    refs = [runtime.ROOT/f"width-{uuid.uuid4().hex}" for _ in runtime.PAIRS]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    gate = mp.get_context("spawn").Barrier(6, timeout=2400.)
    try:
        mp.spawn(worker,args=(task,[x.as_uri() for x in refs],p.protocol()["physical"],gate),
                 nprocs=6,join=True)
    finally:
        for f in refs:
            f.unlink(missing_ok=True)
