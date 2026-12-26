"""Single local vLLM instance in its installed environment. IPC carries only token IDs."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from multiprocessing.connection import Connection


def packages():
    return {n:importlib.metadata.version(n) for n in ("vllm","torch","transformers","triton")}


def run(conn):
    from vllm import LLM,SamplingParams
    from vllm.lora.request import LoRARequest
    import torch
    profile=os.environ.get("OPD_SHRINK_PROFILE")
    visible=tuple(str(i) for i in range(6)) if profile else ("0","1")
    assert torch.cuda.device_count()==1 and os.environ["CUDA_VISIBLE_DEVICES"] in visible
    def receive():
        return json.loads(conn.recv_bytes(2097152))
    def send(x):
        conn.send_bytes(json.dumps(x,allow_nan=False).encode())
    settings=receive()
    gpu=str(torch.cuda.get_device_properties(0).uuid)
    if gpu!=settings["device"]:
        raise RuntimeError(f"Unexpected GPU {gpu}")
    llm=LLM(**settings["options"])
    tdir=Path(settings["path"])
    assert tdir.is_dir() and tdir.is_relative_to(Path(os.environ["HOME"]))
    stop=settings["stop"]
    ready=dict(ready=True,gpu=gpu,versions=packages(),memory=int(torch.cuda.max_memory_allocated()))
    if profile:
        from shrink_probe import kernel_probe
        ready.update(profile=profile,probe=kernel_probe())
    send(ready)
    last=0
    while True:
        msg=receive()
        if msg.get("done"):
            break
        i=msg["adapter"]
        assert i==last+1 and len(msg["prompts"])==16
        last=i
        obj=LoRARequest(f"student-{i}",i,str(tdir))
        prompts=[{"prompt_token_ids":p} for p in msg["prompts"]]
        params=[SamplingParams(temperature=1.,top_p=1.,top_k=0,min_p=0.,n=1,seed=seed,
                 max_tokens=msg["limit"],stop_token_ids=list(stop),ignore_eos=False,
                 detokenize=False) for seed in msg["seeds"]]
        assert all(x.temperature==1. and x.top_p==1. and x.top_k in (0,-1) for x in params)
        t0=time.perf_counter()
        answers=llm.generate(prompts,sampling_params=params,lora_request=obj,use_tqdm=False)
        torch.cuda.synchronize()
        duration=time.perf_counter()-t0
        responses=[]
        for j,y in enumerate(answers):
            assert list(y.prompt_token_ids)==msg["prompts"][j] and len(y.outputs)==1
            z=y.outputs[0]
            a=list(z.token_ids)
            assert 0<len(a)<=msg["limit"] and z.finish_reason in ("length","stop")
            assert all(v not in stop for v in a[:-1])
            if len(a)<msg["limit"] or z.finish_reason=="stop":
                assert a[-1] in stop
            responses.append(a)
        assert len(responses)==16
        send(dict(rows=responses,seconds=duration,index=i))
    send(dict(closed=True))
    del llm
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    if sys.argv[1]=="--packages":
        print(json.dumps(packages()))
    else:
        with Connection(int(sys.argv[1])) as link:
            run(link)
