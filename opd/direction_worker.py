"""Six local devices, three separate DDP pairs and rank-local caches."""
from datetime import timedelta
import os
import uuid
from . import runtime


def worker(idx,task,part,urls,devices,gate):
    k,rank=divmod(idx,2)
    runtime.select_pair(runtime.PAIRS[k])
    import torch
    import torch.distributed as dist
    from . import direction_trial,direction_link
    pair=runtime.PAIRS[k].replace(",","")
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==runtime.PAIRS[k]
    assert torch.cuda.device_count()==2 and str(torch.cuda.get_device_properties(rank).uuid)==devices[pair][rank]
    if torch.cuda.mem_get_info()[0]<70*2**30:
        raise RuntimeError(f"GPU {pair[rank]} occupied")
    dist.init_process_group("nccl",init_method=urls[k],rank=rank,world_size=2,
                            timeout=timedelta(minutes=12),device_id=torch.device("cuda",rank))
    try:
        if part==-1:
            direction_link.run(rank,k,task,gate)
        elif part==4:
            direction_trial.examine(rank,k,task,gate)
        else:
            direction_trial.train(rank,k,task,part,gate)
    finally:
        dist.destroy_process_group()


def launch(task,part):
    import torch.multiprocessing as mp
    from . import direction_plan as p
    from .analysis import read
    assert -1<=part<=4 and task in p.SEEDS
    assert read(p.PROTO)==p.protocol()
    assert (runtime.ROOT/"next/stream/summary.json").is_file()
    if part>=0:
        for key in p.SEEDS:
            for pair in p.PAIRS:
                result=read(p.ROOT/("link_"+key+"_"+pair+".json"))
                assert result["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
                for case in result["cases"]:
                    for d in case["directions"].values():
                        if d["loss_max"]>=1.e-3 or d["rel_l2"]>=.02:
                            raise ValueError("Unexpected numerical error before training")
    runtime.check_space()
    refs=[runtime.ROOT/f"direction-{uuid.uuid4().hex}" for _ in p.PAIRS]
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    gate=mp.get_context("spawn").Barrier(6,timeout=2700.)
    try:
        mp.spawn(worker,args=(task,part,[x.as_uri() for x in refs],p.protocol()["physical"],gate),
                 nprocs=6,join=True)
    finally:
        for f in refs:
            f.unlink(missing_ok=True)
