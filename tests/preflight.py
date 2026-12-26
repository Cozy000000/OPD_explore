"""Optional throwaway correctness checks before allocating the six-GPU benchmarks.

No tuning, speed records, schedule selection or updates to benchmark artifacts.
Uses different initialization and rollout RNGs from every measured trajectory.
"""
import os
import unittest
import uuid
from opd import runtime


def _start(idx,uri,pair,devices,kind):
    runtime.select_pair(pair)
    import torch
    from opd.distributed import _worker
    assert torch.cuda.device_count()==2
    assert str(torch.cuda.get_device_properties(idx).uuid)==devices[idx]
    _worker(idx,uri,_check,(kind,))


def _check(rank,kind):
    import torch
    torch.use_deterministic_algorithms(True)
    from opd.distributed import gather_records,barrier
    result={}
    if kind=="head":
        from opd import head_probe as h
        from opd import head_codec as c
        from opd.distributed import load_head
        # Exercise both recovery formulas on synthetic activations and an
        # unmeasured rank. Check full numerical paths without timing them.
        w=load_head(runtime.STUDENT,"model.embed_tokens.weight")
        wt=load_head(runtime.TEACHER,"lm_head.weight")
        wf=w.float()
        gen=torch.Generator(device="cuda").manual_seed(9151)
        def sample(rows,cols):
            return torch.randn((rows,cols),generator=gen,device="cuda")
        a=sample(16,h.D)/h.D**.5
        b=sample(h.V,16)*(.005/4.)
        frame=c.base_frame(wf)
        for n in (256,1280):
            xs=sample(n,h.D).bfloat16()
            xt=sample(n,h.T).bfloat16()
            ex=h.Exchange(rank,xs if rank else xt,w,wf,wt,a,b,c.Codec(frame,a,b,n<h.D))
            ref=h.reference(xs,xt,wf,wt,a,b) if rank else None
            for arm in h.ARMS:
                z=ex.run(arm,False)
                if rank:
                    err=h.error(z,ref)
                    assert all(torch.isfinite(getattr(z,k)).all() for k in ("h","a","b"))
                    if arm=="coded32":
                        result[n]=max(err[k]["rel_l2"] for k in ("h","a","b"))
                        assert result[n]<.02
    elif kind=="stream":
        from opd import stream_trial as t
        e=t.Engine(rank,"gsm")
        e.reset(9171)
        x=t.full_input(e,e.data.heldout[:16])
        rows,diffs=t.replay(e,x,917100,0,0,[0,32,192,256])
        assert len(rows)==6
        keys=[k for k in ("packet","student","state","head","backbone","teacher") if k in rows[0]]
        result=dict(arms=len(rows),distinct={k:len({str(row[k]) for row in rows}) for k in keys})
    elif kind=="gradient":
        from opd import deployment,accum_trial,direction_link,cap_trial,moment_coupling
        t,_=deployment.prepare(rank,"gsm","ordered")
        c=accum_trial.control(t,9173)
        t.reset(9175)
        start=t.snapshot()
        init=cap_trial.state_hash(t)
        trial=None
        for _ in range(2):
            t.restore(start)
            assert cap_trial.state_hash(t)==init
            record=accum_trial.update(t,[t.data.heldout[j:j+32] for j in range(0,128,32)],
                    9175,0,"cap836",moment_coupling.draw(9175,0,836))
            if trial is not None:
                assert trial["micro"]==record["micro"] and trial["state"]==record["state"]
            trial=record
        t.reset(9179)
        side=t.sampler if rank else t.teacher
        z,_=direction_link.activations(side,rank,t.data,9179,64)
        ref=direction_link.reference(t,z)
        for name in ("hidden","roundtrip","moment16","moment32"):
            v=direction_link.invoke(t,z,name)
            if rank:
                assert torch.isfinite(v[1]).all()
        result=dict(relative=c["relative"],matched=True)
        if rank:
            result["directional"]=max(x["rel_l2"] for x in ref[-1].values())
            assert result["directional"]<.02
    else:
        from opd import shrink_trial as s
        assert kind in s.MODES
        t=s.Online(rank,"original","packed")
        width=max(t.data.max_prompt,s.IntegerQuestions(t.data.tokenizer).max_prompt)
        t.sampler=s.FastSampler(t.student,16,width,engine="flash")
        t.max_len=t.sampler.max_len
        t.engine="flash"
        v=s.service.Service(t,profile=kind)
        try:
            s.check_probe(v.info,kind)
            s.control(t,v)
            result=dict(ok=True,split=[g["config"]["split_k"] for g in v.info["probe"]["measurements"].values()])
        except BaseException:
            v.close(False)
            raise
        v.close()
    data=gather_records(result)
    if rank:
        print(kind,data,flush=True)
    barrier()


def probe(pair,kind):
    import torch.multiprocessing as mp
    from opd import gpu_pairs
    assert pair in runtime.PAIRS[:2]
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    key=pair.replace(",","")
    path=runtime.ROOT/("throwaway-"+uuid.uuid4().hex)
    runtime.check_space()
    try:
        mp.spawn(_start,args=(path.as_uri(),pair,gpu_pairs.mapping()[key],kind),nprocs=2,join=True)
    finally:
        path.unlink(missing_ok=True)


class Check(unittest.TestCase):
    def test_f_codec(self):
        probe("0,1","head")

    def test_a_stream(self):
        probe("0,1","stream")

    def test_b_gradient(self):
        probe("0,1","gradient")

    def test_c_invariant(self):
        probe("2,3","invariant")

    def test_d_shrink(self):
        probe("2,3","shrink")

    def test_e_standard(self):
        probe("2,3","standard")
