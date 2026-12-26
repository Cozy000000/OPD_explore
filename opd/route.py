"""Make a task-level deployment choice from separate full steps only, before paid comparisons."""
from . import runtime
from .analysis import read
from .online_run import draw_id
from .balance import TIMED,CUTS,PROB
from .cross_speed import LABELS,filename

SEEDS=(3527,3541,3559)
STEPS=4
ROOT=runtime.ROOT/"next"


def protocol():
    return dict(tasks=list(LABELS),seeds=list(SEEDS),steps=STEPS,holdout=list(TIMED),
        input="only full paired precursor steps on three separate seeds; never read timed candidate outcomes",
        design="exploratory after 150 second GSM8K/MATH training results, before baseline and l2 transfer trials",
        estimator="assume rollout cost proportional to critical decode rounds, all other measured costs fixed",
        rounds="min(planned horizon,8*ceil(max length/8)), accounting for local termination polling",
        switch="choose projected weights iff predicted throughput gain >=5%; else full",
        scoring="later 48 matched blocks per task; report candidate regardless of decision, no pooling",
        reminder="backtest on full-advanced states, not the performance of an independently evolving router",
        law=[dict(cut=int(h),probability=float(p)) for h,p in zip(CUTS,PROB)],
        inheritance={k:runtime.digest(ROOT/(k+"_protocol.json")) for k in ("balance","cross")})


def predict(rows):
    full_seconds=full_tokens=new_seconds=new_tokens=0.
    for z in rows:
        assert z["variant"]=="full" and z["limit"]==256
        lengths=sum((x["sequence_lengths"] for x in z["gpus"]),[])
        n=sum(lengths)
        assert n==z["tokens"] and len(lengths)==32
        a=z["seconds"]
        decode=max(g["ms"]["rollout"] for g in z["gpus"])/1000.
        assert 0.<decode<=a+.001
        r=8*((max(lengths)+7)//8)
        full_seconds+=a
        full_tokens+=n
        for h,p in zip(CUTS.tolist(),PROB.tolist()):
            new_seconds+=p*(a-decode*(1.-min(h,r)/r))
            new_tokens+=p*sum(min(h,l) for l in lengths)
    gain=100.*((new_tokens/full_tokens)*(full_seconds/new_seconds)-1.)
    return dict(gain=gain,candidate=gain>=5.,pilot_tokens=full_tokens,
                pilot_seconds=full_seconds,expected_tokens=new_tokens,expected_seconds=new_seconds)


def calibrate(t,key,measurement_file):
    path=f"next/pilot_route_{key}.json"
    assert read("next/route_protocol.json")==protocol()
    if (runtime.ROOT/path).is_file():
        prior=read(path)
        assert prior["protocol"]==protocol() and prior["decision"]==predict(prior["full"])
        return
    if (runtime.ROOT/measurement_file).exists():
        raise RuntimeError("The deployment rule must be fixed before any measurements of the new candidate")
    rows=[]
    for s in SEEDS:
        t.reset(s)
        order=t.data.order(s,32*STEPS)
        for j in range(STEPS):
            record,_=t.update("full",order[j*32:j*32+32],draw_id(s,j))
            rows.append(record)
    if t.rank==1:
        from datetime import datetime,timezone
        decision=predict(rows)
        runtime.save(path,dict(protocol=protocol(),task=key,full=rows,decision=decision,
                               utc=datetime.now(timezone.utc).isoformat(timespec="seconds")))
        print("full-only deployment pilot",key,decision,flush=True)
    from .distributed import barrier
    barrier()


def snapshot(cross):
    if not cross:
        return {}
    results={}
    for k,study in cross.items():
        pilot=read(f"next/pilot_route_{k}.json")
        assert pilot["protocol"]==protocol() and pilot["task"]==k
        assert [v["seed"] for v in pilot["full"]]==[draw_id(s,j) for s in SEEDS for j in range(STEPS)]
        d=predict(pilot["full"])
        assert d==pilot["decision"]
        after=read(f"next/{filename(k)}.json")
        assert {x["seed"] for x in after}==set(TIMED) and set(SEEDS).isdisjoint(TIMED)
        x=study["all"]["l2"]
        f=study["all"]["full"]
        v=x if d["candidate"] else f
        def both(z):
            return (d["pilot_tokens"]+z["tokens"])/(d["pilot_seconds"]+z["time_s"])
        results[k]=dict(**d,observed=x["gain_pct"],observed_ci=x["ci95_pct"],
                passes_gate=study["speed_gate"],selected_gain=v["gain_pct"],
                selected_with_pilot=100.*(both(v)/both(f)-1.))
    return results


def section(d,table,ci):
    if not d:
        return []
    rows=[]
    for k,r in d.items():
        rows.append([LABELS[k],f"{r['gain']:+.2f}","投影权重" if r["candidate"] else "完整",
            f"{r['observed']:+.2f}",ci(r["observed_ci"]),"通过" if r["passes_gate"] else "未过",
            f"{r['selected_gain']:+.2f}",f"{r['selected_with_pilot']:+.2f}"])
    return ["## 用完整更新判断是否值得缩短生成",
      "观察到两类任务在 150 秒训练中的速度差异后，另做一次选择实验。每个工作负载先用三个独立种子各运行四步完整更新。在测试任何新权重之前，只看这 12 步的回答长度、总耗时和两卡中较长的生成耗时。对四个预算按概率积分，预测吞吐改善至少 5% 时使用投影权重，否则保留完整生成。选择发生在后续批次产生之前，因而不依赖当前批未观察到的长度。",
      "预测时，设完整生成的每步用时为 A，生成耗时为 D。按照每八轮轮询一次结束状态的实现，完整解码轮数 R 是批内最长回答向上取整到八的倍数。预算 h 下用时近似为 A−D×(1−min(h,R)/R)。可见位置数从自然长度逐条精确计算。分别汇总预计位置和时间后相除。该近似忽略固定预填充、动态活跃率和投影量变化，不提供速度保证。",
      table(["任务","预测 Δ%","选择","候选实测 Δ%","候选 95%","实测门槛","所选 Δ%","含先导 Δ%"],rows),
      "每行后续 48 组配对来自八个与先导分开的新种子。候选列始终列出缩短生成方案实测值。所选列仅取已选方案，末列向两侧都并入同样 12 个先导完整步骤的实际位置与时间。这是相同起点下的回放评估，各步只提交完整更新。它没有测量独立训练策略长期演化后的墙钟速度。见 [选择实验方案](route_protocol.json)。"]
