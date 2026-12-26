"""One local, unmodified vLLM engine per training rank, with live PEFT refresh."""
import json
import os
from pathlib import Path
import subprocess
import time
from multiprocessing import Pipe

import torch
from safetensors.torch import save_file
from . import runtime
from .models import Trajectory


PY=Path("/home/czy/miniconda3/envs/vllm-20/bin/python")
WORKER=Path(__file__).resolve().with_name("vllm_worker.py")
ROOT=runtime.ROOT/"cache/service"
OPTIONS=dict(model=str(runtime.STUDENT),skip_tokenizer_init=True,dtype="bfloat16",
     enable_prefix_caching=False,generation_config="vllm",tensor_parallel_size=1,
     gpu_memory_utilization=.21,kv_cache_memory_bytes=3*2**30,max_model_len=1536,
     max_num_seqs=16,max_num_batched_tokens=8192,enable_lora=True,max_lora_rank=8,
     max_cpu_loras=1,max_loras=1,disable_log_stats=True,seed=512)
PEFT=dict(peft_type="LORA",task_type="CAUSAL_LM",r=8,lora_alpha=16,bias="none",
          target_modules=["q_proj","v_proj"],lora_dropout=0.,inference_mode=True,
          base_model_name_or_path=str(runtime.STUDENT))
EOS=[151645,151643]


def environment(rank,profile=None):
    if rank not in (0,1):
        raise ValueError("This bridge only runs on ranks 0 and 1")
    device=rank
    if profile is None:
        home=ROOT/str(rank)
    else:
        pair=os.environ.get("OPD_PAIR","0,1")
        if pair not in runtime.PAIRS or profile not in ("standard","shrink","invariant"):
            raise ValueError("Unknown device or LoRA configuration")
        device=int(pair.split(",")[rank])
        home=ROOT/"precision"/profile/str(device)
    home.mkdir(parents=True,exist_ok=True)
    if not home.resolve().is_relative_to(runtime.ROOT):
        raise RuntimeError("Invalid scratch path")
    env=os.environ.copy()
    for key in ("PYTHONPATH","PYTHONHOME","RANK","LOCAL_RANK","WORLD_SIZE","MASTER_ADDR","MASTER_PORT",
                "VIRTUAL_ENV","VLLM_PORT","VLLM_INSTANCE_ID","CUBLAS_WORKSPACE_CONFIG"):
        env.pop(key,None)
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(device),
               CONDA_PREFIX=str(PY.parents[1]),PATH=str(PY.parent)+os.pathsep+env["PATH"],
               HOME=str(home),PWD=str(home),VLLM_NO_USAGE_STATS="1",DO_NOT_TRACK="1",
               VLLM_DO_NOT_TRACK="1",VLLM_WORKER_MULTIPROC_METHOD="spawn",
               VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_LOOPBACK_IP="127.0.0.1",VLLM_HOST_IP="127.0.0.1",
               HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",PYTHONDONTWRITEBYTECODE="1",
               VLLM_USE_FLASHINFER_SAMPLER="0",OMP_NUM_THREADS="4",TORCHINDUCTOR_COMPILE_THREADS="2",
               VLLM_LOGGING_LEVEL="WARNING",VLLM_PLUGINS="")
    for key,name in {"XDG_CONFIG_HOME":"config","XDG_CACHE_HOME":"cache","TORCH_HOME":"torch",
             "TORCHINDUCTOR_CACHE_DIR":"inductor","VLLM_CACHE_ROOT":"vllm","VLLM_CONFIG_ROOT":"settings",
             "TRITON_HOME":"triton","TRITON_CACHE_DIR":"triton/cache","PYTHONPYCACHEPREFIX":"pycache",
             "TORCH_EXTENSIONS_DIR":"extensions","NUMBA_CACHE_DIR":"numba","TMPDIR":"tmp",
             "HF_HOME":"hf","CUDA_CACHE_PATH":"cuda","FLASHINFER_WORKSPACE_BASE":"flashinfer"}.items():
        env[key]=str(home/name)
    (home/"tmp").mkdir(exist_ok=True)
    if profile:
        env["OPD_SHRINK_PROFILE"]=profile
        env["VLLM_BATCH_INVARIANT"]="1" if profile=="invariant" else "0"
        env.pop("VLLM_TUNED_CONFIG_FOLDER",None)
        if profile=="shrink":
            env["VLLM_TUNED_CONFIG_FOLDER"]=str(runtime.ROOT/"next"/"lora_config")
    return env


def packages():
    env=environment(0)
    env["CUDA_VISIBLE_DEVICES"]=""
    data=subprocess.check_output([str(PY),"-B",str(WORKER),"--packages"],env=env,cwd=env["HOME"],timeout=30)
    return json.loads(data)


def adapter(model):
    tensors={}
    for j,b in enumerate(model.model.layers):
        for k in PEFT["target_modules"]:
            w=getattr(b.self_attn,k)
            assert w.scale==2. and w.a.shape[0]==w.b.shape[1]==8
            for tag,t in (("A",w.a),("B",w.b)):
                tensors[f"base_model.model.model.layers.{j}.self_attn.{k}.lora_{tag}.weight"]=t.detach()
    assert len(tensors)==112
    flat=torch.cat([q.reshape(-1) for q in tensors.values()]).bfloat16().cpu()
    arrays=flat.split([q.numel() for q in tensors.values()])
    return {k:a.reshape(t.shape).clone() for (k,t),a in zip(tensors.items(),arrays)}


class Service:
    limit=256
    def __init__(self,t,profile=None):
        self.t=t
        self.rank=t.rank
        self.index=0
        self.maximum=t.sampler.max_len
        assert t.local_batch==16 and t.data.max_prompt+self.limit<=OPTIONS["max_model_len"]
        assert t.sampler.eos==EOS
        assert str(self.rank)==str(torch.cuda.current_device())
        runtime.check_space()
        env=environment(self.rank,profile)
        self.dir=Path(env["HOME"])/"live"
        self.dir.mkdir(exist_ok=True)
        (self.dir/"adapter_config.json").write_text(json.dumps(PEFT))
        self.file=self.dir/"adapter_model.safetensors"
        self.log=Path(env["HOME"])/"last.log"
        self.conn,child=Pipe(duplex=True)
        with self.log.open("wb") as f:
            self.worker=subprocess.Popen([str(PY),"-B",str(WORKER),str(child.fileno())],
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,pass_fds=(child.fileno(),),
                env=env,cwd=env["HOME"])
        child.close()
        try:
            msg=dict(device=str(torch.cuda.get_device_properties(self.rank).uuid),options=OPTIONS,
                     path=str(self.dir),stop=EOS)
            self.info=self.request(msg,900)
            assert self.info["ready"] and self.info["gpu"]==msg["device"]
        except Exception:
            self.close(False)
            raise

    def request(self,r,timeout):
        try:
            self.conn.send_bytes(json.dumps(r).encode())
            start=time.monotonic()
            while not self.conn.poll(3.):
                if self.worker.poll() is not None:
                    raise ChildProcessError("vLLM subprocess exited")
                if time.monotonic()-start>timeout:
                    raise TimeoutError("vLLM local request")
                if runtime.bytes_used()>8_000_000_000:
                    raise RuntimeError("Compilation approaching disk budget")
            return json.loads(self.conn.recv_bytes(2097152))
        except (BrokenPipeError,ConnectionError,EOFError,ChildProcessError) as err:
            raise RuntimeError(self.log.read_text(errors="replace")[-2500:]) from err

    def close(self,normal=True):
        try:
            if normal and self.worker.poll() is None:
                assert self.request(dict(done=True),60)["closed"]
        finally:
            self.conn.close()
            if not normal and self.worker.poll() is None:
                self.worker.terminate()
            try:
                self.worker.wait(timeout=40)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
            self.file.unlink(missing_ok=True)
        if normal and self.worker.returncode!=0:
            raise ChildProcessError(self.log.read_text(errors="replace")[-1800:])

    @torch.no_grad()
    def generate(self,prompts,lengths,seed,*,frontier=None):
        if frontier is not None:
            assert len(frontier.cuts)==1 and frontier.cuts[0]==frontier.target
        h=frontier.target if frontier is not None else self.limit
        started=time.perf_counter()
        save_file(adapter(self.t.student),str(self.file))
        sync=time.perf_counter()-started
        self.index+=1
        ps=[p[-n:] for p,n in zip(prompts.tolist(),lengths.tolist())]
        seeds=[(16*seed+j)%2147483647 for j in range(16)]
        out=self.request(dict(prompts=ps,adapter=self.index,seeds=seeds,limit=h),180)
        assert out["index"]==self.index
        self.last=dict(load_s=sync,engine_s=out["seconds"],adapter=self.index)
        counts=[];ended=[];sequences=[]
        for prompt,answer in zip(ps,out["rows"],strict=True):
            n=len(answer)
            ended.append(answer[-1] in EOS)
            assert 1<=n<=h and (ended[-1] or n==h)
            assert 0<=min(answer) and max(answer)<151936
            counts.append(n)
            x=prompt+answer
            assert len(x)<=self.maximum
            sequences.append(x+[self.t.data.pad]*(self.maximum-len(x)))
        return Trajectory(torch.tensor(sequences,dtype=torch.long,device="cuda"),lengths,
                  torch.tensor(counts,dtype=torch.long,device="cuda"),torch.tensor(ended,device="cuda"))
