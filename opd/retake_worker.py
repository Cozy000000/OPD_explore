"""Isolated A800 pairs for accumulation replication, with fixed pre-training checks."""
from datetime import timedelta
import os
import uuid
from . import runtime


def worker(idx,task,part,urls,devices,gate):
    k,rank=divmod(idx,2)
    runtime.select_pair(runtime.PAIRS[k])
    import torch
    import torch.distributed as dist
    from . import retake_trial
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    pair=runtime.PAIRS[k].replace(",","")
    assert os.environ["CUDA_VISIBLE_DEVICES"]==runtime.PAIRS[k]
    assert torch.cuda.device_count()==2 and str(torch.cuda.get_device_properties(rank).uuid)==devices[pair][rank]
    if torch.cuda.mem_get_info()[0]<70*2**30:
        raise RuntimeError(f"GPU {pair[rank]} occupied")
    dist.init_process_group("nccl",init_method=urls[k],rank=rank,world_size=2,
                            timeout=timedelta(minutes=12),device_id=torch.device("cuda",rank))
    try:
        if part==4:
            retake_trial.examine(rank,k,task,gate)
        else:
            retake_trial.train(rank,k,task,part,gate)
    finally:
        dist.destroy_process_group()


def launch(task,part):
    import torch.multiprocessing as mp
    from . import retake_plan as p
    from .analysis import read
    assert 0<=part<=4 and task in p.SEEDS and read(p.PROTO)==p.protocol()
    runtime.check_space()
    refs=[runtime.ROOT/f"retake-{uuid.uuid4().hex}" for _ in p.PAIRS]
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    gate=mp.get_context("spawn").Barrier(6,timeout=3700.)
    try:
        mp.spawn(worker,args=(task,part,[x.as_uri() for x in refs],p.protocol()["physical"],gate),
                 nprocs=6,join=True)
    finally:
        for f in refs:
            f.unlink(missing_ok=True)
