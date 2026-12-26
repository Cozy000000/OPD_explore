"""Synthetic calibration run by the installed engine interpreter, outside training."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def measure(spec,uuid):
    import torch
    from vllm.lora.ops.triton_ops import LoRAKernelMeta,lora_shrink,utils

    device=spec["device"]
    assert 0<=device<6 and os.environ["CUDA_VISIBLE_DEVICES"]==str(device)
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid)==uuid
    if torch.cuda.mem_get_info()[0]<70*2**30:
        raise RuntimeError(f"GPU {device} occupied")
    module=importlib.import_module("vllm.lora.ops.triton_ops.lora_shrink_op")
    paths=[Path(utils.__file__).parent/f for f in
           ("utils.py","kernel_utils.py","lora_shrink_op.py","lora_kernel_metadata.py")]
    out=dict(gpu=uuid,device=device,files={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                                       for f in paths},shapes=[])
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for shape in spec["cases"]:
            m=shape["m"]
            rng=torch.Generator(device="cuda").manual_seed(shape["seed"])
            def sample(size):
                return torch.randn(size,device="cuda",generator=rng).bfloat16()
            x=sample((m,1024))
            weights=[sample((1,8,1024))/32 for _ in range(3)]
            meta=LoRAKernelMeta.make(1,m,"cuda")
            meta.prepare_tensors(torch.zeros(m,dtype=torch.int32,device="cuda"))
            args=meta.meta_args(m,False)
            dst=torch.empty((3,m,8),dtype=torch.float32,device="cuda")
            ref=torch.stack([x.cpu().double()@w[0].cpu().double().T for w in weights])
            assert utils.get_lora_op_configs("shrink",max_loras=2,batch=m,hidden_size=1024,
                   rank=8,num_slices=3)==shape["default"]
            def call():
                lora_shrink(x,weights,dst,*args,1.)
            def fit(index):
                tile=shape["default"] if index<0 else spec["grid"][index]
                # Only supply kernel launch parameters within this measurement.
                requests=[]
                def resolver(op,*args,**kwargs):
                    assert op=="shrink"
                    requests.append(1)
                    return tile
                with patch.object(module,"get_lora_op_configs",resolver):
                    for _ in range(8):
                        call()
                    values=torch.empty((spec["n"],*dst.shape),dtype=dst.dtype,device="cuda")
                    for row in values:
                        call()
                        row.copy_(dst)
                    torch.cuda.synchronize()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                        for _ in range(spec["group"]):
                            call()
                    assert len(requests)>=spec["group"]+spec["n"]+8
                # No Python calls inside a replay.
                ev=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                    for _ in range(spec["rounds"])]
                for _ in range(16):
                    graph.replay()
                for t0,t1 in ev:
                    t0.record()
                    for _ in range(spec["repeats"]):
                        graph.replay()
                    t1.record()
                torch.cuda.synchronize()
                den=spec["repeats"]*spec["group"]
                times=[1000.*t0.elapsed_time(t1)/den for t0,t1 in ev]
                val=values.cpu()
                assert val.isfinite().all()
                err=(val.double()-ref).abs().max().item()
                changed=(val[1:].view(torch.int32)!=val[0].view(torch.int32)).flatten(1).any(1)
                return dict(index=index,config=tile,error=err,changes=int(changed.sum().item()),us=times)
            out["shapes"].append(dict(m=m,seed=shape["seed"],order=shape["order"],
                        results=[fit(j) for j in shape["order"]]))
            print("completed",device,m,flush=True)
    return out


if __name__=="__main__":
    data=json.loads(Path(sys.argv[1]).read_text())
    d=int(os.environ["CUDA_VISIBLE_DEVICES"])
    uid=data["mapping"][("01","23","45")[d//2]][d%2]
    result=measure(data["calibration"][d],uid)
    print("OPD_RESULT="+json.dumps(result,allow_nan=False),flush=True)
