"""Run inside the unmodified installed vLLM environment. No model output is saved."""
import hashlib
from pathlib import Path


def kernel_probe():
    import torch
    from vllm.lora.ops.triton_ops import LoRAKernelMeta,lora_shrink
    from vllm.lora.ops.triton_ops import utils
    from vllm import envs
    source=Path(utils.__file__).parent
    paths=[source/x for x in ("utils.py","kernel_utils.py","lora_shrink_op.py","lora_kernel_metadata.py")]
    out=dict(files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
             invariant=bool(envs.VLLM_BATCH_INVARIANT),measurements={})
    with torch.inference_mode():
        # Structured like rank-eight Q, K, V projections. Use a private generator.
        for m in (16,512):
            rng=torch.Generator(device="cuda").manual_seed(6780+m)
            def sample(shape):
                return torch.randn(shape,dtype=torch.float32,device="cuda",generator=rng).bfloat16()
            x=sample((m,1024))
            weights=[sample((1,8,1024))/32 for _ in range(3)]
            cfg=utils.get_lora_op_configs("shrink",max_loras=2,batch=m,hidden_size=1024,rank=8,num_slices=3)
            meta=LoRAKernelMeta.make(1,m,"cuda")
            meta.prepare_tensors(torch.zeros(m,dtype=torch.int32,device="cuda"))
            args=meta.meta_args(m,False)
            dst=torch.empty((3,m,8),dtype=torch.float32,device="cuda")
            def run():
                lora_shrink(x,weights,dst,*args,1.)
            for _ in range(8):
                run()
            torch.cuda.synchronize()
            snapshots=torch.empty((64,*dst.shape),dtype=dst.dtype,device="cuda")
            for i in range(64):
                run()
                snapshots[i].copy_(dst)
            torch.cuda.synchronize()
            data=snapshots.cpu()
            ref=torch.stack([x.cpu().double()@w[0].cpu().double().T for w in weights])
            variation=(data[1:]-data[:1]).abs()
            assert torch.isfinite(data).all()
            err=(data.double()-ref).abs().max().item()
            assert err<.005
            out["measurements"][str(m)]=dict(config=cfg,repeat=64,positions=variation.numel(),
               changed=int((variation>0).sum()),varying_calls=int(variation.flatten(1).amax(1).gt(0).sum()),
               changed_bf16=int((data[1:].bfloat16()!=data[:1].bfloat16()).sum()),
               max_repeat=variation.max().item(),max_error=err)
    return out
