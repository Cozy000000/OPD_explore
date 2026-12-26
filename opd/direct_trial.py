"""Direct comparison of the selected full decoder and its optional horizon change.

This panel came after the six-step holds. Only original full updates advance
the model; the trajectory of the accelerated full path must match every step.
"""
from collections import Counter
from itertools import permutations
from statistics import mean
import torch

from . import runtime
from .analysis import read,effect
from .coverage_reference import sample_stop
from .distributed import barrier,gather_records
from .long_run import checksum_state
from .math_run import trainer
from .measure import deviation
from .online import Online,check_nested
from .online_run import draw_id
from .online_stats import exact_draws
from .ordered_decode import OrderedSampler,a800_recipe,a800_decoder


TASKS={"gsm":(5101,5107,5113,5119,5147,5153),"math":(5209,5227,5231,5233,5237,5261)}
ARMS=("flash","ordered","projected")
ORDERS=list(permutations(ARMS))
STEPS=100
ROOT=runtime.ROOT/"next"
PREFIX="next/direct_"


def plan():
    return dict(tasks={k:list(v) for k,v in TASKS.items()},steps=STEPS,local_batch=16,
        warmup="three calls before reset; exclude timing and keep the first 100 real states per seed",
        comparison="original variable-length decoder vs selected decoder, both full generation and packed training",
        held="different prompts/noise seeds from previous decoder screens, reused datasets",
        history="designed after the paired 48-state results and 300 ordered versus compact comparisons",
        schedule="cycle all permutations, index by sum of step and seed ordinal. At each step all six orders once",
        primary="throughput in supervised tokens per wall second. Resample paired whole 100-update runs",
        gate="match tokens, generated ids, KL, LoRA gradients, weights and both moments per step. Gain and lower 95% bound at least five percent",
        secondary="projected vs optimized full and vs original full, measured directly at the same starting states",
        advance="only original full commits. Track exact prefixes, EOS and gradient errors for the short update",
        excluded="compilation, capture, warm-up, model setup, validation, rollback, telemetry, file IO",
        limitation="same A800 BF16 stack. Both graphs resident. No independent shortened trajectory or cross-engine equivalence",
        options=read("next/order_selected.json")["options"],
        decoder=read("next/challenge_selection.json")["options"],
        parents={k:runtime.digest(ROOT/(k+".json")) for k in
                ("order_selected","order_timing","order_long_summary")})


def order(i,j):
    return list(ORDERS[(i+j)%6])


def digest(t,row):
    hashes=gather_records(checksum_state(t))
    assert hashes[0]==hashes[1]
    cards=row["gpus"]
    wall=max(v["wall"] for v in cards)/1000.
    assert wall==row["seconds"]
    return dict(seconds=wall,tokens=row["tokens"],state=hashes[0],kl=row["kl"],
                ids=[v["ids_sha256"] for v in cards],ending=sum(sum(v["ended"]) for v in cards),
                rollout=max(v["ms"]["rollout"] for v in cards),
                positions=[v["tokens"] for v in cards],
                positive=sum(v.get("positive_positions",v["tokens"]) for v in cards),
                mass=row["mass"],max_weight=max(v["max_weight"] for v in cards),
                cut=row["scheduled_cut"],u=row["u"])


def filename(task,seed):
    return PREFIX+task+"_"+str(seed)+".json"


def run(rank,task):
    torch.use_deterministic_algorithms(True)
    protocol=plan()
    assert read(PREFIX+"protocol.json")==protocol
    t=trainer(rank) if task=="math" else Online(rank,"flash","packed")
    torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    if (protocol["decoder"],protocol["options"])==a800_recipe():
        new=a800_decoder(t)
    else:
        new=OrderedSampler(t.student,16,t.data.max_prompt,protocol["options"])
        new.capture()
    torch.cuda.synchronize()
    mem=gather_records((torch.cuda.memory_allocated()-base)/2**20)
    def update(k,ids,draw):
        return t.update("l2" if k=="projected" else "full",ids,draw,
                        graph=t.sampler if k=="flash" else new)
    for i,k in enumerate(ARMS):
        update(k,t.data.heldout[i*32:i*32+32],49390+2*i)
    for j,seed in enumerate(TASKS[task]):
        path=filename(task,seed)
        prev=read(path) if (runtime.ROOT/path).is_file() else None
        if prev:
            assert prev["protocol"]==protocol
            if prev["complete"]:
                validate(prev,task,seed)
                continue
        t.reset(seed)
        prompts=t.data.order(seed,STEPS*32)
        out=dict(seed=seed,task=task,protocol=protocol,complete=False,rows=[])
        for i in range(STEPS):
            ids=prompts[i*32:i*32+32]
            draw=draw_id(seed,i)
            before=t.snapshot()
            seq=order(i,j)
            rec=dict(index=i,order=seq,seed=seed,draw=draw)
            grads={}
            packets={}
            for idx,k in enumerate(seq):
                if idx:
                    t.restore(before)
                x,packets[k]=update(k,ids,draw)
                rec[k]=digest(t,x)
                if k!="flash":
                    grads[k]=torch.cat([p.grad.flatten() for p in t.params])
                else:
                    after=t.snapshot()
            rec["equal"]=all(rec["flash"][k]==rec["ordered"][k] for k in
                              ("ids","kl","tokens","state","positions","ending"))
            if not rec["equal"]:
                if rank==1:
                    runtime.save(path,dict(out,rejected=rec))
                raise ValueError(f"Different full update in {task} {seed} step {i}")
            check_nested(packets["projected"],packets["ordered"])
            rec["nested"]=True
            rec["error"]=deviation(grads["projected"],grads["ordered"])
            t.restore(after)
            t.verify_update(before)
            out["rows"].append(rec)
            if rank==1 and (i+1)%20==0:
                runtime.save(path,out)
                print(task,seed,i+1,[round(rec[k]["seconds"],3) for k in ARMS],flush=True)
        out["complete"]=True
        validate(out,task,seed)
        if rank==1:
            runtime.save(path,out)
        barrier()
    if rank==1:
        runtime.save(PREFIX+task+"_environment.json",
                     dict(**runtime.manifest(),task=task,spec=protocol,added_graph_mib=mem))


def validate(raw,task,seed):
    rows=raw["rows"]
    assert raw["protocol"]==plan() and raw["complete"] and raw["task"]==task and raw["seed"]==seed
    assert len(rows)==STEPS
    j=TASKS[task].index(seed)
    for i,x in enumerate(rows):
        assert x["seed"]==seed and x["draw"]==draw_id(seed,i) and x["index"]==i
        assert x["order"]==order(i,j) and x["equal"] and x["nested"]
        a,b,c=[x[k] for k in ARMS]
        assert all(a[k]==b[k] for k in ("kl","tokens","ids","state","positions","ending"))
        assert a["u"]==b["u"]==c["u"] and a["cut"] is None and b["cut"] is None
        assert c["cut"]==sample_stop(c["u"]) and 0<c["positive"]<=c["tokens"]<=a["tokens"]
        assert c["max_weight"]*a["tokens"]<=4.00001 and 0<=x["error"]["rel_l2"]<1.e6
        for k in ARMS:
            z=x[k]
            assert z["tokens"]==sum(z["positions"]) and abs(z["mass"]-1)<1.e-5 and z["seconds"]>0.
        if c["cut"]==256:
            assert c["ids"]==b["ids"] and c["tokens"]==b["tokens"]
    return rows


def results(task):
    meta=read(PREFIX+task+"_environment.json")
    assert meta["spec"]==plan() and meta["task"]==task
    runs=[validate(read(filename(task,s)),task,s) for s in TASKS[task]]
    for group in zip(*runs):
        assert Counter(tuple(z["order"]) for z in group)==Counter(ORDERS)
    indices=exact_draws(len(runs))
    seq={k:[[sum(u[k]["tokens"] for u in q),sum(u[k]["seconds"] for u in q)] for q in runs]
         for k in ARMS}
    out={key:effect(seq[a],seq[b],indices) for key,a,b in (
        ("full","flash","ordered"),("short","ordered","projected"),("joint","flash","projected"))}
    out["full"]["saved"]=sum(a[1]-b[1] for a,b in zip(seq["flash"],seq["ordered"]))
    out["full"]["gains"]=[100.*(a[1]/b[1]-1.) for a,b in zip(seq["flash"],seq["ordered"])]
    out["full"]["passes"]=min(out["full"]["gain_pct"],out["full"]["ci95_pct"][0])>=5.
    rows=sum(runs,[])
    def stats(k):
        return dict(seconds=sum(r[k]["seconds"] for r in rows),tokens=sum(r[k]["tokens"] for r in rows),
                    positive=sum(r[k]["positive"] for r in rows),
                    rollout_ms=mean(r[k]["rollout"] for r in rows),seed_totals=seq[k])
    out["arms"]={k:stats(k) for k in ARMS}
    out["pairs"]=len(rows)
    out["identical"]=sum(v["equal"] for v in rows)
    out["gradient"]=mean(v["error"]["rel_l2"] for v in rows)
    out["seeds"]=list(TASKS[task])
    return out


def snapshot():
    if not (ROOT/"direct_protocol.json").exists():
        return {}
    assert read(PREFIX+"protocol.json")==plan()
    data={k:results(k) for k in TASKS if (ROOT/("direct_"+k+"_environment.json")).exists()}
    return dict(tasks=data,complete=len(data)==len(TASKS))


def headline(d,ci):
    if not d.get("complete"):
        return ""
    x,y=[d["tasks"][k]["full"] for k in TASKS]
    return (f"**同一批次直接比较原版和最终版。** 各任务六个新种子，每个连续推进 100 步。"
            f"完整生成下 GSM8K 的监督吞吐变化为 **{x['gain_pct']:+.2f}%**（95% 区间 {ci(x['ci95_pct'])}%），"
            f"MATH 整数为 **{y['gain_pct']:+.2f}%**（{ci(y['ci95_pct'])}%）。"
            "1,200 对完整更新中，两卡生成结果、KL、LoRA 梯度和权重、AdamW 两阶矩全部逐步一致。"
            "这些结果来自同一台机器和同一套软件上的实测。")


def section(d,table,ci):
    if not d.get("complete"):
        return []
    r=[]
    s=[]
    for k,name in (("gsm","GSM8K"),("math","MATH 整数")):
        data=d["tasks"][k]
        a,b,c=[data[j] for j in ("full","short","joint")]
        y=data["arms"]
        r.append([name,f"{data['identical']}/{data['pairs']}",f"{y['flash']['tokens']:,}",
                  f"{a['base_tps']:,.1f}",f"{a['candidate_tps']:,.1f}",f"{a['gain_pct']:+.2f}",
                  ci(a["ci95_pct"]),f"{a['saved']:.2f}","通过" if a["passes"] else "未通过"])
        s.append([name,f"{b['candidate_tps']:,.1f}",f"{b['gain_pct']:+.2f}",ci(b["ci95_pct"]),
                  f"{c['gain_pct']:+.2f}",ci(c["ci95_pct"]),f"{data['gradient']*100:.1f}",
                  f"{100.*y['projected']['positive']/y['projected']['tokens']:.1f}"])
    return ["## 用原始解码器直接复核最终方案",
        "在看过算子筛选和前一轮实测后，给每个任务另选六个新种子，轮换运行三组对照。每项任务的六条轨迹各连续更新 100 步，每一步都把三个方案恢复到相同的起始状态。每个步号恰好覆盖六种执行顺序。仅原版完整生成的更新推进主轨迹。最终版在第一版优化之上替换嵌入读取、注意力输出矩阵乘、词表矩阵乘和分块类别选择。两种解码图同时常驻。以下结果是直接对照，不需要组合不同实验的加速比。",
        "原版和最终版均生成到 EOS 或 256，按全词表反向 KL 训练。逐步比较损失值，核对两卡序列标记、LoRA 梯度、参数、AdamW 步数和两阶矩的摘要。吞吐为六次运行监督位置总和除以总训练时间，单位为 token/s。节省秒数为六次合计。按整条百步轨迹配对重采样，以全部 46,656 种有放回组合给出描述性 95% 区间。",
        table(["任务","一致步数","每侧位置","原版","最终版","增幅 %","95%","节省秒","5% 门槛"],r),
        "第三个方案在最终版上同时引入四终点投影。每步真实生成并训练，核对完整生成的共同前缀及 EOS，记录梯度后恢复。此项观察缩短带来的增量，不表示截断学生沿自己的轨迹训练 100 步后的质量。正权占比为实际权重大于零的可见位置比例，梯度误差为每步相对最终版完整生成 LoRA 梯度的相对范数差再取平均。",
        table(["任务","截断 token/s","对最终版 %","95%","对原版 %","95%","梯度误差 %","正权占比 %"],s),
        "两种完整生成与随机截断的计时都含生成、训练前后向、通信和优化器。不计加载、图捕获、初次编译、预热、核验和状态恢复。使用相同的 FlashAttention 后端，每卡 16 条请求，Qwen3-0.6B 学生只更新 Q、V 适配器。"
        "参见[预设方案](direct_protocol.json)、[汇总](direct_summary.json)。"]
