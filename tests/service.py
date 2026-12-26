"""An independent serving backend with the same training objective and live adapters."""
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import unittest

import torch
from safetensors.torch import load_file,save_file

from opd import service,service_trial as s,runtime
from opd.analysis import read
from opd.distributed import launch


class Engine(unittest.TestCase):
    def setUp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

    def test_0protocol(self):
        for rank in (0,1):
            env=service.environment(rank)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"],str(rank))
            for key in ("HOME","VLLM_CACHE_ROOT","TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR","TMPDIR"):
                self.assertTrue(Path(env[key]).resolve().is_relative_to(runtime.ROOT))
        for x in zip(*(s.order(i) for i in range(6))):
            self.assertEqual(Counter(x),{k:1 for k in s.LABELS})
        for seed in s.SEEDS:
            self.assertEqual(sorted(int(v*6) for v in s.coins(seed)),list(range(6)))
        self.assertEqual(json.loads((runtime.STUDENT/"generation_config.json").read_text())["eos_token_id"],service.EOS)
        spec=s.protocol()
        print(spec["vllm"],flush=True)
        path="next/service_protocol.json"
        if (runtime.ROOT/path).is_file():
            self.assertEqual(read(path),spec)
        else:
            self.assertFalse(any((s.ROOT/f"service_{k}.json").exists() for k in s.TASKS))
            runtime.save(path,spec)

    def test_1peft(self):
        service.environment(0)
        def delta(c):
            return SimpleNamespace(a=torch.full((8,1024),c/100.),b=torch.full((1024,8),c/30.),scale=2.)
        layers=[SimpleNamespace(self_attn=SimpleNamespace(q_proj=delta(i),v_proj=delta(-i)))
                for i in range(28)]
        params=service.adapter(SimpleNamespace(model=SimpleNamespace(layers=layers)))
        self.assertEqual(len(params),112)
        runtime.check_space()
        data=service.ROOT/"test_peft.safetensors"
        try:
            save_file(params,str(data))
            saved=load_file(str(data))
            self.assertEqual(set(params),set(saved))
            for i in range(28):
                for k in ("q_proj","v_proj"):
                    for q in ("A","B"):
                        actual=saved[f"base_model.model.model.layers.{i}.self_attn.{k}.lora_{q}.weight"]
                        self.assertTrue(torch.equal(actual,getattr(getattr(layers[i].self_attn,k),q.lower()).bfloat16()))
        finally:
            data.unlink(missing_ok=True)

    def test_1interface(self):
        env=service.environment(0)
        env["CUDA_VISIBLE_DEVICES"]=""
        probe="""
import inspect,json,sys
from vllm.engine.arg_utils import EngineArgs
from vllm import SamplingParams
from vllm.lora.request import LoRARequest
from vllm.lora.peft_helper import PEFTHelper
options,peft=json.loads(sys.argv[1])
assert not set(options).difference(inspect.signature(EngineArgs).parameters)
r=PEFTHelper.from_dict(peft)
assert r.r==8 and r.vllm_lora_scaling_factor==2.
req=LoRARequest("initial",1,"/local")
sp=SamplingParams(temperature=1.,top_p=1.,top_k=0,min_p=0.,n=1,seed=5212,max_tokens=256,
        stop_token_ids=[151645,151643],ignore_eos=False,detokenize=False)
assert sp.seed==5212 and req.lora_int_id==1
"""
        subprocess.run([str(service.PY),"-B","-c",probe,json.dumps([service.OPTIONS,service.PEFT])],
            env=env,cwd=env["HOME"],check=True,timeout=90)

    def test_1reporting(self):
        from opd.models import Trajectory
        x=Trajectory(torch.tensor([[1,2,3,4,5]]),torch.tensor([1]),torch.tensor([4]),torch.tensor([True]))
        y=Trajectory(torch.tensor([[1,2,3,0,0]]),torch.tensor([1]),torch.tensor([2]),torch.tensor([False]))
        self.assertFalse(s.compare_prefix(y.pack(),x.pack(),2))
        y.ids[0,2]=17
        self.assertEqual(s.compare_prefix(y.pack(),x.pack(),2)[0]["first"],2)
        y.ids[0,2]=3
        y.ended.fill_(True)
        self.assertIsNone(s.compare_prefix(y.pack(),x.pack(),2)[0]["first"])
        out="next/service_followup.json"
        if (runtime.ROOT/out).exists():
            self.assertEqual(read(out),s.followup())
        else:
            runtime.save(out,s.followup())

    def test_2gsm(self):
        self.test_0protocol()
        self.test_1reporting()
        from opd.service_report import task
        launch(s.run,"gsm")
        print(task("gsm")["arms"]["vllm-l2"],flush=True)

    def test_3math(self):
        self.test_0protocol()
        self.test_1reporting()
        from opd.service_report import snapshot
        launch(s.run,"math")
        d=snapshot()
        self.assertTrue(d["complete"])
        print({k:v["sign"] for k,v in d["tasks"].items()},flush=True)
        runtime.save("next/service_summary.json",d)
