"""Zero word-difference gate before trying any new routine in the full decoder."""
import gc
import itertools
import os
import unittest
import torch
from torch.nn.functional import embedding

from opd import order_attn as att, order_gemm as gemm, order_sample as draw, runtime
from opd.analysis import read
from opd.ordered_decode import design, ROOT
from opd.window_attention import ActiveOffsets,attention
from .decode_probe import init_gpu


def hardware():
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    init_gpu()
    torch.use_deterministic_algorithms(True)
    torch.cuda.manual_seed(2026122507)


def speed(fn):
    return gemm.graph_times(fn,copies=8,samples=19)["us"]


def pick(ref,candidates):
    passing=[r for r in candidates if r["words"] and not r["mismatch"] and r["us"]<.97*ref]
    return dict(ref_us=ref,attempts=candidates,choice=min(passing,key=lambda r:r["us"])["option"] if passing else None)


@torch.no_grad()
def sample():
    v=151936
    dev="cuda"
    def normal(*shape):
        return torch.randn(shape,device=dev,dtype=torch.bfloat16)
    w=normal(v,1024)
    ids=torch.randint(0,v,(16,1),device=dev)
    ids[4]=0
    ids[5]=-1+v
    expected=embedding(ids,w).reshape(16,1024)
    baseline=speed(lambda:embedding(ids,w).reshape(16,1024))
    trials=[]
    for n in (64,128,256,512,1024):
        diff=int((draw.lookup(ids,w,n).view(torch.int16)!=expected.view(torch.int16)).sum())
        trials.append(dict(option=n,mismatch=diff,words=expected.numel(),us=speed(lambda:draw.lookup(ids,w,n))))
    gather=pick(baseline,trials)
    # Include exact ties within/across tiles, the final partial tile and the first position.
    examples=[]
    for j in range(36):
        x=normal(16,v)
        y=torch.empty_like(x,dtype=torch.float32).exponential_().log_()
        if j<6:
            y.zero_()
            x[j].zero_()
            x[6,-1]=120
            x[7,:2]=120
            x[8:,4095:4097]=120
            x[9:,511]=120
            x[10:,-1]=120
        examples.append((x,y,(x-y).argmax(1)))
    ref=speed(lambda:(x-y).argmax(1))
    trials=[]
    for n,wps in ((256,2),(512,2),(512,4),(1024,4),(1024,8),(2048,4),(2048,8),(4096,8)):
        bad=int(torch.stack([(draw.sample(a,b,n,wps)!=truth).sum() for a,b,truth in examples]).sum())
        trials.append(dict(option=[n,wps],mismatch=bad,words=len(examples)*16,
                           us=speed(lambda:draw.sample(x,y,n,wps))))
    return dict(gather=gather,argmax=pick(ref,trials),v=v)


def synthetic(seed,t=464,last=372,ended=False,amp=1.):
    b=16
    torch.cuda.manual_seed(seed)
    q=torch.randn(b,8,2,128,device="cuda").mul_(amp).bfloat16()
    k,v=(torch.randn((b,8,t,128),dtype=torch.bfloat16,device="cuda") for _ in range(2))
    lengths=torch.randint(max(1,last+1-162),last+2,(b,1),device="cuda")
    small=[l for l in (last+1,1,2,63,64,65,128,129,192,255,256) if l<=last+1]
    if seed%3==1:
        small=[last+1]*16
    if seed%3!=2:
        lengths[:len(small),0]=lengths.new_tensor(small)
    pos=lengths-1
    col=pos.new_tensor([last])
    live=torch.ones((b,),dtype=torch.bool,device="cuda")
    if ended:
        live[2::3]=False
    off=ActiveOffsets(b,t,q.device,True)(pos,col,live)
    def gold():
        return attention("flash",q,k,v,pos,col,off)
    expected=gold()
    args=(q,k,v,pos,col,live)
    return args,att.scratch(q,k),expected,gold


def compare(ref,out,mask):
    return ((ref.view(torch.int16)!=out.view(torch.int16))&mask[:,None,None,None]).sum()


@torch.no_grad()
def calibrate_attention():
    cases=[synthetic(5000+i,464,last,False,amp) for i,(last,amp) in
            enumerate(((63,1.),(64,1.),(127,2.5),(312,1.),(402,4.),(463,.5),(271,1.)))]
    for args,buf,_,__ in cases:
        q,k,v,pos,col,live=args
        att.qk(q,k,pos,col,live,buf,att.DEFAULT)
    variations=[]
    accepted=[]
    for mode,order,fma,inv in itertools.product(range(4),range(3),(False,True),range(3)):
        cfg=dict(att.BASE,fused=mode,order=order,sum_fma=fma,inverse=inv)
        errors=[]
        for args,buf,truth,_ in cases:
            _,_,v,pos,col,live=args
            att.soft(pos,live,buf,cfg)
            out=att.pv(v,pos,col,live,buf,att.DEFAULT)
            errors.append(compare(truth,out,live))
        diff=torch.stack(errors).tolist()
        variations.append(dict(config=cfg,differences=diff,total=sum(diff)))
        if not sum(diff):
            accepted.append(cfg)
    best=min(variations,key=lambda t:t["total"])
    print("attention arithmetic",best,len(accepted),flush=True)
    # A failing routine is measured only for diagnosis. No approximation is dispatched.
    cfg=best["config"]
    cases=[synthetic(6101+i,464,last,dead) for i,(last,dead) in
               enumerate(((112,False),(225,False),(328,True),(463,False)))]
    targets=[speed(z[3]) for z in cases]
    table=[]
    for f,qw in ((64,2),(64,4),(128,4)):
        for d,vw,stages in ((16,1,3),(32,1,3),(32,2,3),(64,2,3),(64,4,3)):
            layout=dict(f=f,qw=qw,d=d,vw=vw,stages=stages)
            values=[]
            bad=0
            for args,buf,truth,_ in cases:
                def execute():
                    return att.compute(*args,cfg,layout,buf)
                bad+=int(compare(truth,execute(),args[-1]))
                values.append(speed(execute))
            table.append(dict(layout=layout,times=values,mismatch=bad,ratio=sum(values)/sum(targets)))
    fastest=min(table,key=lambda d:(d["mismatch"]!=0,d["ratio"]))
    layout=fastest["layout"]
    validation=[]
    for j in range(43):
        t=(464,720,960)[j%3]
        last=(0,1,31,62,63,64,127,128,129,192,193,255,256,257,t-2,t-1)[j%16]
        args,buf,truth,_=synthetic(8001+j,t,last,j%2==0,(.25,.65,1.,2.,4.)[j%5])
        out=att.compute(*args,cfg,layout,buf)
        live=args[-1]
        validation.append(dict(t=t,last=last,words=int(live.sum())*8*2*128,
                      mismatch=int(compare(truth,out,live))))
    print("attention held cases",sum(x["mismatch"] for x in validation),fastest,flush=True)
    ok=accepted and not fastest["mismatch"] and not sum(x["mismatch"] for x in validation)
    choice=dict(variant=cfg,layout=layout) if ok and fastest["ratio"]<.97 else None
    return dict(variants=variations,accepted=accepted,best=best,ref_us=targets,layouts=table,
        validation=validation,winner=fastest,choice=choice,
        order_reference="https://github.com/Dao-AILab/flash-attention/blob/v2.7.4.post1/csrc/flash_attn/src/softmax.h")


class Calibration(unittest.TestCase):
    def test_0design(self):
        spec=design()
        if (ROOT/"order_protocol.json").exists():
            self.assertEqual(read("next/order_protocol.json"),spec)
        else:
            self.assertFalse(any((ROOT/("order_"+s+".json")).exists()
                                 for s in ("gemm","sampling","attention","selected")))
            runtime.save("next/order_protocol.json",spec)

    def test_1matrix(self):
        self.test_0design()
        hardware()
        path="next/order_gemm.json"
        reports=read(path) if (runtime.ROOT/path).exists() else {}
        for name in gemm.SHAPES:
            if name not in reports:
                torch.cuda.manual_seed(42200+list(gemm.SHAPES).index(name))
                reports[name]=gemm.calibrate(name)
                runtime.save(path,reports)
            t=reports[name]
            print(name,t["baseline_us"],t["choice"],(t["best"] or {}).get("us"),flush=True)
            self.assertGreater(t["weights_bytes"],40*1024**2)
            gc.collect()
            torch.cuda.empty_cache()

    def test_2sample(self):
        self.test_0design()
        hardware()
        r=sample()
        runtime.save("next/order_sampling.json",r)
        for op in ("gather","argmax"):
            print(op,r[op]["ref_us"],r[op]["choice"],flush=True)
            self.assertFalse(any(x["mismatch"] for x in r[op]["attempts"]))

    def test_3attention(self):
        self.test_0design()
        hardware()
        r=calibrate_attention()
        runtime.save("next/order_attention.json",r)
        self.assertLess(runtime.bytes_used(),runtime.LIMIT)
