"""Six devices, three distinct two-rank process groups."""
from datetime import timedelta
import os
import uuid
from . import runtime


def worker(i,task,phase,urls,inventory,gate):
    k,rank=divmod(i,2)
    runtime.select_pair(runtime.PAIRS[k])
    import torch
    import torch.distributed as dist
    from . import target_trial
    pair=runtime.PAIRS[k].replace(",","")
    assert os.environ["CUDA_VISIBLE_DEVICES"]==runtime.PAIRS[k]
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    assert torch.cuda.device_count()==2 and str(torch.cuda.get_device_properties(rank).uuid)==inventory[pair][rank]
    if torch.cuda.mem_get_info()[0]<70*2**30:
        raise RuntimeError(f"GPU {pair[rank]} occupied")
    dist.init_process_group("nccl",init_method=urls[k],rank=rank,world_size=2,
                            timeout=timedelta(minutes=10),device_id=torch.device("cuda",rank))
    try:
        target_trial.execute(rank,k,task,phase,gate)
    finally:
        dist.destroy_process_group()


def launch(task,phase):
    import torch.multiprocessing as mp
    from . import target_plan as p
    from .analysis import read
    assert 0<=phase<4 and task in p.SEEDS
    assert p.protocol()==read(p.PROTO)
    assert (runtime.ROOT/"next/stream/summary.json").is_file()
    runtime.check_space()
    refs=[runtime.ROOT/f"targets-{uuid.uuid4().hex}" for _ in runtime.PAIRS]
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    gate=mp.get_context("spawn").Barrier(6,timeout=1200.)
    try:
        mp.spawn(worker,args=(task,phase,[x.as_uri() for x in refs],p.protocol()["physical"],gate),
                 nprocs=6,join=True)
    finally:
        for f in refs:
            f.unlink(missing_ok=True)
