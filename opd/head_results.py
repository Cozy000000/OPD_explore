"""Aggregate the three pairs without treating repeated timings as independent fits."""
from statistics import median
import csv
import io

from . import runtime,head_probe as p,head_theory as h
from .analysis import read


LABELS=dict(teacher_hidden="教师隐状态",plain32="直接 FP32",coded32="压缩 FP32",
            plain16="直接 BF16",coded16="压缩 BF16")


def raw():
    cfg=read(p.PROTO)
    assert cfg==p.protocol()
    out={}
    for j,pair in enumerate(p.PAIRS):
        key=f"next/headprobe_{pair}"
        env=read(key+"_environment.json")
        assert env["spec"]==runtime.digest(runtime.ROOT/p.PROTO)
        assert [z["uuid"] for z in env["gpus"]]==cfg["physical"][pair]
        data=read(key+".json")
        assert data["complete"] and data["pair"]==pair and data["seed"]==p.SEEDS[j]
        assert len(data["trials"])==3 and min(data["setup_ms"])>0.
        for i,q in enumerate(data["trials"]):
            r=q["adapter_rank"]
            assert r==p.rounds(i)[j] and q["phase"]==i
            assert len(q["inputs"])==len(q["adapter"])==2
            assert all(len(z)==64 for z in q["inputs"]+q["adapter"])
            assert sum(z["tokens"] for z in q["rollouts"])>=max(p.SIZES)
            assert [z["n"] for z in q["cases"]]==list(p.SIZES)
            for k,x in enumerate(q["cases"]):
                n=x["n"]
                assert x["theory"]==h.cost(n,p.D,p.T,p.V,r,kl=True)
                assert x["theory"]==min(n*p.T,sum(p.sizes(n,r,"coded32")[:2]))
                assert x["bytes"]=={m:p.sizes(n,r,m)[2] for m in p.ARMS}
                assert set(x["errors"])==set(p.ARMS)
                for arm,e in x["errors"].items():
                    assert abs(e["kl"]-x["oracle"])==e["loss"] and x["oracle"]>=0
                    assert all(e[v]["rel_l2"]>=0. and e[v]["ref_norm"]>0 for v in ("h","a","b"))
                    assert e["vs_direct"]["loss"]==abs(e["kl"]-x["errors"]["teacher_hidden"]["kl"])
                for kind,repeats in (("link",p.LINK_REPEATS),("head",p.FULL_REPEATS)):
                    assert [(q["repeat"],q["arm"]) for q in x[kind]]==[
                        (t,arm) for t in range(repeats) for arm in p.order((t+k+i)%10)]
                    assert all(len(q["ms"])==2 and min(q["ms"])>0 for q in x[kind])
        out[pair]=data
    return out


def summary():
    data=raw()
    base=read(h.OUT)
    assert not base["failures"] and base["cases"]==len(base["details"])
    trace=[]
    for pair,d in data.items():
        for q in d["trials"]:
            r=q["adapter_rank"]
            for x in q["cases"]:
                n=x["n"]
                def cost(stage,arm):
                    return median(max(t["ms"]) for t in x[stage] if t["arm"]==arm)
                refresh=median(max(z) for z in q["refresh"]["short" if n<p.D else "long"])
                for m,e in x["errors"].items():
                    a=cost("link",m)
                    b=cost("head",m)
                    extra=refresh if m.startswith("coded") else 0.
                    trace.append(dict(n=n,r=r,pair=pair,arm=m,bytes=x["bytes"][m],
                        link_ms=a,head_ms=b,refresh_ms=extra,
                        link_change=100*(a/cost("link","teacher_hidden")-1.),
                        head_change=100*(b/cost("head","teacher_hidden")-1.),
                        fresh_change=100*((b+extra)/cost("head","teacher_hidden")-1.),
                        loss=e["loss"],h_error=e["h"]["rel_l2"],a_error=e["a"]["rel_l2"],
                        b_error=e["b"]["rel_l2"],
                        direct_error=max(e["vs_direct"][v]["rel_l2"] for v in ("h","a","b"))))
    def worst(rows):
        return dict(max_kl=max(u["loss"] for u in rows),
                    max_g=max(u["h_error"] for u in rows),
                    max_a=max(u["a_error"] for u in rows),
                    max_b=max(u["b_error"] for u in rows),
                    max_vs_direct=max(u["direct_error"] for u in rows))
    rows=[]
    for r in p.RANKS:
        for n in p.SIZES:
            for m in p.ARMS:
                v=[u for u in trace if (u["r"],u["n"],u["arm"])==(r,n,m)]
                assert len(v)==3 and len({x["bytes"] for x in v})==1
                row=dict(r=r,n=n,arm=m,bytes=v[0]["bytes"],
                    bound=h.cost(n,p.D,p.T,p.V,r,kl=True),**worst(v))
                for k in ("link_ms","head_ms","refresh_ms","link_change","head_change","fresh_change"):
                    vals=[a[k] for a in v]
                    row.update({k:median(vals),k+"_min":min(vals),k+"_max":max(vals)})
                row.update(link_faster=sum(a["link_change"]<0 for a in v),
                       faster=sum(a["head_change"]<0 for a in v),
                       fresh_faster=sum(a["fresh_change"]<0 for a in v))
                rows.append(row)
    cases=sum(len(q["cases"]) for d in data.values() for q in d["trials"])
    counts={m:sum(len(u[m]) for d in data.values() for q in d["trials"] for u in q["cases"])
            for m in ("link","head")}
    setup=[max(d["setup_ms"]) for d in data.values()]
    assert len({v["frame_bytes"] for v in data.values()})==1
    return dict(cases=cases,**counts,rows=rows,trace=trace,
                setup=setup,frame_bytes=data["01"]["frame_bytes"],
                norms=read("next/head_codec.json")["maxima"],
                worst={m:worst([u for u in trace if u["arm"]==m]) for m in p.ARMS},
                costs=[z for z in base["qwen"] if z["n"]==8192],
                theory={k:base[k] for k in ("cases","head_only","strata","extra_loss","max_auto","max_reconstruction")})


def get(d,r,n,m):
    return next(q for q in d["rows"] if (q["r"],q["n"],q["arm"])==(r,n,m))


def section(d,table,brief=False):
    if not d:
        return []
    out=["## 另一个方向，解冻学生输出头后的通信下界",
         "上述收敛实验的输出头全部冻结。以下单独研究在输出头训练两个低秩因子时的损失和梯度通信。协议要求学生收到每个隐状态的梯度与本批两个因子梯度，还可取得全批 KL 标量。教师和学生事先都知道当前参数。输入域含联合开集，按固定轮数连续消息的实数坐标总数计费。"]
    t=[]
    for row in d["costs"]:
        t.append([row["r"],f"{row['first_saving']:,}",f"{row['both']:,}",
                  f"{row['both']/524288:.3f}",f"{row['uncompressed']/524288:.3f}"])
    out.extend(["一般位置和大词表条件下，令 M 为词表大小减一、d 为学生宽度、t 为教师有效宽度、n 为位置数、r 为输出头秩。若 n ≥ d，两个因子梯度和隐层梯度的精确实数代价为 min(nt, 2nd + r(M−r))。另需全批 KL 时，只在第二项加 1。较短输入的修正、完整头、单因子和高精度比特结论见[独立证明](head_communication.md)。允许随机协议时，[逐输入均方根误差的期望通信下界](precision.md)也能恢复相同主项。另有[冻结头下 KL 方向与精度的联合公式](kl_orientation.md)，包含正向、反向和固定混合系数。",
        "以 8B 教师和 0.6B 学生为例，表中阈值是首次严格节省坐标的位置数。后三列固定 8,192 个位置且不传 KL。实数换算按每个坐标 2 字节示意。若训练完整头，则单靠完整头的梯度已经需要 33,554,432 个坐标，相当于 64 MiB。冻结头只需 32 MiB。",
        table(["秩","阈值","最少坐标","示意 MiB","双向无压缩 MiB"],t)])
    a=[]
    for r in p.RANKS:
        for m in p.ARMS:
            x=get(d,r,8192,m)
            a.append([r,LABELS[m],f"{x['bytes']/2**20:.3f}",f"{x['link_ms']:.3f}",
                      f"{x['head_ms']:.2f}",f"{x['head_change']:+.2f}",
                      f"{x['fresh_change']:+.2f}",f"{x['faster']}/3" if m!="teacher_hidden" else "—"])
    out.extend(["### 真实生成隐状态上的实测",
        "三组 A800 各用一个种子，轮换三种秩。固定基础权重，在学生输出头另加随机初始化的非零 LoRA，生成 GSM8K 验证回答。每种秩取同一组真实位置的八个嵌套子集。单向方案传教师隐状态，在学生侧计算。双向方案传学生隐状态，在教师侧计算，回传梯度和 FP32 KL。直接回传保留全部梯度坐标，压缩回传只传约束以外的坐标。输入隐状态均为 BF16，表中精度指回传梯度。",
        table(["秩","路线","总 MiB","链路 ms","含头 ms","耗时变化 %","加刷新 %","更快"],a),
        "上表固定 8,192 个位置。每次取双卡较慢的同步墙钟时间。先在卡组内取中位数，再跨三组取中位数。变化是相对同组教师隐状态路线的时间差百分比，负数表示用时更少。更快列按含头耗时比较。加刷新列另计依赖当前因子的编码准备，等于分别测得的两个中位数之和。未计模型启动、生成、主干计算、优化器或两端下一步的权重同步。"])
    if brief:
        out.append("这项验证只测固定隐状态和导数。最少实数坐标、最低实现延迟、最低有限精度误差各有不同的衡量方法。见[完整链路报告](head_experiments.md)与[原始对照表](headprobe.csv)。")
        return out
    e=d["theory"]
    errs=[]
    for m,z in d["worst"].items():
        errs.append([LABELS[m]]+[f"{z[k]:.4g}" for k in ("max_kl","max_g","max_a","max_b","max_vs_direct")])
    out.extend(["### 计算和精度检查",
        f"共 {d['cases']} 种卡组、秩和长度组合，每种有 5 条路线。每种组合和路线的链路测 30 次，含头测 10 次，各预热两次，轮换顺序。合计 {d['link']:,} 次只测传输，{d['head']:,} 次包括首程、双侧投影、反向 KL、梯度、打包、传输与复原。不同卡组按阶段对齐，保持各自的双卡通信组。基础正交变换在各端各常驻 {d['frame_bytes']/2**20:.1f} MiB，三组一次性准备各耗时 {', '.join(f'{x:.1f}' for x in d['setup'])} ms。",
        "计算使用 BF16 冻结矩阵和输入，FP32 logits、因子和梯度收缩。关闭 TF32。每个组合与单独的 FP32 log_softmax 和 Autograd 计算比较，下表给出全部组合中的最大值。KL 是均值的绝对差，G、A、B 为相对 L2，最后一列改用未回传梯度的单向方案为参考，三种梯度取最大。",
        table(["路线","KL 差","G 误差","A 误差","B 误差","相对单向"],errs),
        f"在 CPU 上的 {e['cases']:,} 组小矩阵均得到预计的混合秩，{e['extra_loss']} 组因附加 KL 增加一个坐标。20 组自动微分的最大差为 {e['max_auto']:.3g}，正交协议的 FP64 复原最大相对误差为 {e['max_reconstruction']:.3g}。另有 110 组实际压缩代码测试，FP64 误差至多 {d['norms']['geometry']:.3g}，使用 BF16 回传后最差为 {100*d['norms']['bf16_compact']:.2f}%。",
        "### 从单向切换到双向的条件"])
    crossing=[]
    for x in d["rows"]:
        if x["arm"]!="coded16":
            continue
        n=x["n"]
        crossing.append([x["r"],f"{n:,}",f"{x['bound']:,}",
              f"{100*(x['bytes']/(8192*n)-1):+.2f}",f"{x['link_change']:+.2f}",f"{x['head_change']:+.2f}",
              f"[{x['head_change_min']:+.2f}, {x['head_change_max']:+.2f}]"])
    out.extend(["下面固定梯度以 BF16 压缩回传。坐标下界含一个 KL 标量，实际标量固定用 FP32。符号均为双向减单向。末列是三个卡组的最小至最大变化，没有将单机重复测量当作独立机器进行推断。",
       table(["秩","位置","最少坐标","字节 Δ%","链路 Δ%","含头 Δ%","含头范围 %"],crossing),
       "因子 A 和 B 分别从标准差 1/√d 与 0.005/√r 的正态分布抽取。学生主干的 Q、V 低秩增量初始为零，输入嵌入仍为原冻结矩阵。只测前向后的一次导数，没有做输出头训练或质量评估。没有用 GPU 实验验证通信下界本身。它依赖模型假设和证明。",
       "见[方案](headprobe_protocol.json)、[三组汇总](headprobe.csv)、[逐组明细](headprobe_pairs.csv)、[全部数值](headprobe_summary.json)、[小矩阵证明核对](head_theory.json)、[压缩实现复核](head_codec.json)和[独立证明](head_communication.md)。"])
    return out


def export(d):
    from .next_report import mdtable
    for name,rows in (("headprobe",d["rows"]),("headprobe_pairs",d["trace"])):
        stream=io.StringIO()
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        runtime.save_text("next/"+name+".csv",stream.getvalue())
    runtime.save("next/headprobe_summary.json",d)
    text=section(d,mdtable)
    text[0]="# 可训练输出头的通信下界与三组 A800 实测"
    text[1]=text[1].replace("上述收敛实验的输出头全部冻结。","此前的学生主干训练均冻结输出头。")
    runtime.save_text("next/head_experiments.md","\n\n".join(text)+"\n")


def snapshot():
    if not (p.ROOT/"headprobe_summary.json").is_file():
        return {}
    z=read("next/headprobe_summary.json")
    assert z==summary()
    return z
