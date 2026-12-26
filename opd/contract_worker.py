"""Three isolated NCCL groups, two devices per contraction worker."""
from datetime import timedelta
import os
import uuid
from . import runtime


def worker(i, task, phase, urls, inventory, gate):
    k,rank = divmod(i,2)
    runtime.select_pair(runtime.PAIRS[k])
    import torch
    import torch.distributed as dist
    from . import contract_engine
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
        contract_engine.execute(rank,k,task,phase,gate)
    finally:
        dist.destroy_process_group()


def launch(task,phase):
    import torch.multiprocessing as mp
    from . import contract_plan as p
    from .analysis import read
    assert phase in (0,1,2,3,"score") and task in p.SEEDS and p.protocol()==read(p.PROTO)
    runtime.check_space()
    refs = [runtime.ROOT/f"contract-{uuid.uuid4().hex}" for _ in runtime.PAIRS]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    gate = mp.get_context("spawn").Barrier(6, timeout=2400.)
    try:
        mp.spawn(worker,args=(task,phase,[x.as_uri() for x in refs],p.protocol()["physical"],gate),
                 nprocs=6,join=True)
    finally:
        for f in refs:
            f.unlink(missing_ok=True)
