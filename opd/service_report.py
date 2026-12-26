"""Aggregate the local vLLM transfer without equating samples across different engines."""
from statistics import mean
import numpy as np

from . import service_trial as s
from .analysis import read,interval,effect
from .online_stats import serialize_records
from .tail_effect import signs,holm


def task(k):
    data=read(f"next/service_{k}.json")
    meta=read(f"next/service_{k}_environment.json")
    spec=read("next/service_protocol.json")
    assert meta["spec"]==spec and meta["task"]==k and meta["followup"]==s.followup()
    assert [(r["seed"],r["group"]) for r in data]==[(i,j) for i in s.SEEDS for j in range(6)]
    assert len(meta["control"])==2
    for j,x in enumerate(meta["control"]):
        assert x["nested"] and x["response_change"]
        assert x["engine"]["gpu"]==meta["gpus"][j]["uuid"]
        assert x["engine"]["versions"]==spec["vllm"]
    ordered={m:[] for m in s.LABELS}
    hashes=set()
    for r in data:
        assert r["nested"]==(not any(any(v.values()) for v in r["comparison"]))
        assert list(r["steps"])==r["order"]==s.order(s.SEEDS.index(r["seed"])+r["group"])
        assert len(r["comparison"])==2
        assert r["u"]==s.coins(r["seed"])[r["group"]]
        rec=r["steps"]
        files=set()
        for label,b in rec.items():
            engine,method=label.split("-")
            assert b["engine"]==engine and b["variant"]==method
            assert b["seed"]==s.draw_id(r["seed"],r["group"]+1) and b["u"]==r["u"]
            assert abs(b["mass"]-1.)<1.e-5
            assert b["seconds"]==max(g["wall"] for g in b["gpus"])/1000.
            assert b["tokens"]==sum(sum(g["sequence_lengths"]) for g in b["gpus"])
            ref=rec[engine+"-full"]
            active=0
            for rank,(a,g) in enumerate(zip(b["gpus"],ref["gpus"])):
                h=b["scheduled_cut"] or 256
                failures=r["comparison"][rank].get(label,[])
                assert engine=="vllm" or not failures
                indices={u["index"] for u in failures}
                assert all(0<=i<16 for i in indices) and len(indices)==len(failures)
                for u in failures:
                    i=u["index"]
                    assert u["received"]==a["sequence_lengths"][i]
                    assert u["expected"]==min(h,g["sequence_lengths"][i])
                    assert (u["token_mismatches"] or u["received"]!=u["expected"] or
                            u["ended"]!=u["expected_eos"])
                for i,n in enumerate(g["sequence_lengths"]):
                    if i not in indices:
                        assert a["sequence_lengths"][i]==min(n,h)
                        assert a["ended"][i]==(n<=h and g["ended"][i])
                if not any(v.get(label) for v in r["comparison"]):
                    assert a["max_weight"]*ref["tokens"]<4.00001
                active+=a.get("positive_positions",a["tokens"])
            if engine=="vllm":
                assert len(b["serving"])==2
                for z in b["serving"]:
                    assert 0.<z["load_s"]<b["seconds"] and 0.<z["engine_s"]<b["seconds"]
                    assert z["nbytes"]>2_000_000
                    files.add(z["sha256"])
            other="compact" if engine=="vllm" else "vllm"
            assert b["scheduled_cut"]==rec[other+"-"+method]["scheduled_cut"]
            ordered[label].append([b["tokens"],active,b["seconds"]])
        assert len(files)==1
        hashes.update(files)
    assert len(hashes)==len(data)
    n=len(s.SEEDS)
    draws=np.random.default_rng(2604327).integers(n,size=(20000,n))
    v={label:np.asarray(rows).reshape(n,6,3).sum(1) for label,rows in ordered.items()}
    out={}
    for label,m in v.items():
        engine,method=label.split("-")
        full=v[engine+"-full"]
        rate=effect(full[:,[0,2]],m[:,[0,2]],draws)
        pos=effect(full[:,[0,2]],m[:,[1,2]],draws)
        rows=[r["steps"][label] for r in data]
        repeats=100.*(m[:,0]*full[:,2]/(m[:,2]*full[:,0])-1.)
        g=0. if method=="full" else mean(r["grad"][label]["rel_l2"] for r in data)
        out[label]=dict(rate=rate,positive=pos,by_seed=repeats.tolist(),mean_error=g,
                 step_ms=1000.*m[:,2].sum()/len(data),
                 mean_rollout=max(0.,mean(max(a["ms"]["rollout"] for a in r["gpus"]) for r in rows)),
                 time_saved=100.*(1.-m[:,2].sum()/full[:,2].sum()),
                 count_reduction=100.*(1.-m[:,0].sum()/full[:,0].sum()),
                 gate=rate["gain_pct"]>=5. and rate["ci95_pct"][0]>=5.)
        if engine=="vllm":
            out[label].update(export_ms=1000*mean(max(q["load_s"] for q in r["serving"]) for r in rows),
                generate_ms=1000*mean(max(q["engine_s"] for q in r["serving"]) for r in rows))
        if method!="full":
            diffs=[f for r in data for z in r["comparison"] for f in z[label]]
            out[label].update(divergences=len(diffs),compared=len(data)*32,
                earliest=min((x["first"] for x in diffs if x["first"] is not None),default=None),
                changed_length=sum(x["received"]!=x["expected"] for x in diffs),
                nested_blocks=sum(not any(v[label] for v in r["comparison"]) for r in data))
    return serialize_records(dict(arms=out,seeds=n,blocks=len(data),unique_adapters=len(hashes),
            sign=signs(out["vllm-l2"]["by_seed"]),control=meta["control"],
            strict_pass=all(v["nested"] for v in data),nested_blocks=sum(v["nested"] for v in data)))


def snapshot():
    if not (s.ROOT/"service_protocol.json").is_file():
        return {}
    res={k:task(k) for k in s.TASKS if (s.ROOT/("service_"+k+"_environment.json")).is_file()}
    if len(res)==len(s.TASKS):
        adj=holm({k:x["sign"]["p"] for k,x in res.items()})
        for k,x in res.items():
            x["sign"]["holm"]=adj[k]
    return dict(tasks=res,complete=len(res)==len(s.TASKS),spec=read("next/service_protocol.json"))


def section(d,table,ci):
    if not d.get("complete"):
        return []
    cfg=d["spec"]
    lines=[]
    detail=[]
    errors=[]
    for k,x in d["tasks"].items():
        name="GSM8K" if k=="gsm" else "MATH 整数"
        for engine,label in (("vllm","vLLM"),("compact","本地优化解码")):
            for method,lab in (("full","完整"),("l2","四终点投影"),("positive","六终点保底")):
                r=x["arms"][engine+"-"+method]
                a=r["rate"]
                if method!="full":
                    errors.append([name,label,lab,r["nested_blocks"],r["compared"],r["divergences"],
                                   r["changed_length"],r["earliest"] or "—"])
                lines.append([name,label,lab,f"{a['candidate_tps']:,.0f}",f"{a['gain_pct']:+.2f}",
                    "—" if method=="full" else ci(a["ci95_pct"]),f"{r['positive']['gain_pct']:+.2f}",
                    f"{r['step_ms']:.1f}",f"{r['mean_error']*100:.1f}"])
        z=x["arms"]["vllm-full"]
        q=x["sign"]
        detail.append([name,x["unique_adapters"],f"{z['export_ms']:.2f}",f"{z['generate_ms']:.1f}",
                      f"{q['higher']}/12",f"{q['holm']:.5f}"])
    return ["## 更换外部生成引擎，逐步刷新 LoRA",
        f"用现有 vLLM {cfg['vllm']['vllm']} 和 PyTorch {cfg['vllm']['torch']} 各卡运行一个本地离线推理进程。"
        "每次生成前将当前学生 Q、V 的秩 8 适配器以 BF16 通过本地 safetensors 交给引擎，分配新请求编号。"
        "计时含每步适配器导出、进程通信、加载、生成及全部训练更新。两卡各 16 条请求，禁用跨批前缀缓存。温度为 1，显式关闭词表截断，保留 EOS。教师和训练学生仍用同一打包训练代码和冻结主干。",
        "每项任务 12 个新种子、每种子 6 个状态、每状态 6 个轮换顺序的方法。同一状态内的起始适配器和提示编号一致。两种引擎使用各自的随机数与计算精度，分别对照各自的完整生成，分别核对截断前缀和 EOS。仅 vLLM 的完整更新推进参数。"
        "每种子将六个等长区间各抽一个均匀数，随机排列，共享给所有方法。区间以整个种子配对重采样。",
        table(["任务","引擎","方案","token/s","增幅 %","95%","正权增幅 %","步时 ms","梯度误差 %"],lines),
        "原始严格前缀检验失败后，固定其余条件，从每项任务的第一个种子开始复跑。统计全部分叉，不删除任何观测。每个短方案与同引擎的完整生成逐行比较共同 token、实际长度和 EOS。每项任务 72 个状态，每个状态 32 个回答。只要出现一处分叉，该组严格门槛即失败。速度行保留所有分叉样本，不能据此主张逐步等价。分叉后的梯度差还包含不同的生成历史。",
        table(["任务","引擎","方案","通过状态 / 72","回答对","不一致","长度变化","最早分叉"],errors),
        table(["任务","起始适配器数","导出 ms","完整生成调用 ms","投影更快","校正 p"],detail),
        "表中的导出和生成调用取逐步较慢的进程再平均。启动时主动改变 LoRA 要求输出改变，恢复后要求生成前缀一致。每个起点都核对六次文件摘要，两卡各三种 vLLM 方法。主检验是 vLLM 内四终点投影相对完整生成的吞吐变化，按种子做双侧符号检验并对两任务做 Holm 校正。其余为描述性对照。"
        "不同引擎各自生成的长度会变，不能做逐位一致的跨引擎快慢归因。该配置没有测连续补入请求、跨节点服务、零拷贝权重同步或收敛质量。见[方案](service_protocol.json)与[实测记录](service_summary.json)。"]
