"""Attach calibration failures as well as successful decoder replacements."""
from . import runtime
from .analysis import read
from .ordered_decode import ROOT,design,chosen_ops,alternatives,wall_stats


def snapshot():
    if not (ROOT/"order_selected.json").is_file():
        return {}
    assert read("next/order_protocol.json")==design()
    probe=read("next/order_selected.json")
    assert probe["alternatives"]==alternatives(chosen_ops())
    name=probe["name"]
    data=dict(name=name,probes={},matrix={},sample={})
    for k in ("compact",*probe["alternatives"]):
        rows=[r["cases"][k] for r in probe["records"]]
        data["probes"][k]=dict(matched=sum(x["match"] for x in rows),words=sum(x["words"] for x in rows),
             mismatch=sum(x["mismatch"] for x in rows),ratio=probe["ratios"].get(k))
    if name:
        r=data["probes"][name]
        assert r["matched"]==4 and r["mismatch"]==0
        assert name==min(probe["ratios"],key=probe["ratios"].get)
        assert probe["options"]==probe["alternatives"][name]
    for k,x in read("next/order_gemm.json").items():
        n=sum(r["mismatch"]==0 for r in x["timings"])
        data["matrix"][k]=dict(shape=x["shape"],elements=x["elements"],matched=n,
            variants=len(x["timings"]),orders=len(x["arithmetic"]),baseline=x["baseline_us"],
            best=(x["best"] or {}).get("us"),selected=bool(x["choice"]))
    for k,x in read("next/order_sampling.json").items():
        if k=="v":
            continue
        assert max(y["mismatch"] for y in x["attempts"])==0
        data["sample"][k]=dict(baseline=x["ref_us"],best=min(y["us"] for y in x["attempts"]),
                selected=bool(x["choice"]),trials=len(x["attempts"]))
    a=read("next/order_attention.json")
    data["attention"]=dict(variants=len(a["variants"]),matched=len(a["accepted"]),
                 errors=a["best"]["total"],ratio=a["winner"]["ratio"],selected=bool(a["choice"]),
                 extra=sum(y["mismatch"] for y in a["validation"]),
                 words=sum(y["words"] for y in a["validation"]))
    if (ROOT/"order_timing.json").is_file():
        data["timing"]=read("next/order_timing.json")
        data["memory"]={}
        assert set(data["timing"])=={"gsm","math"}
        for task,r in data["timing"].items():
            assert r==wall_stats(read("next/order_"+task+".json"))
            info=read("next/order_"+task+"_environment.json")
            assert info["selection"]==probe["options"] and info["spec"]==probe["protocol"]
            data["memory"][task]={k:max(x["new_mib"] for x in v) for k,v in info["setup"].items()}
    if (ROOT/"order_long_summary.json").is_file():
        from tests.order_decoder import long_stats
        result=read("next/order_long_summary.json")
        assert result==long_stats(read("next/order_long.json"))
        data["long"]=result
    return data


def section(data,table,ci):
    if not data:
        return []
    rows=[]
    label={"qkv":"QKV 基座","gate":"MLP 门和上投影","out":"注意力输出","down":"MLP 下投影","head":"词表投影"}
    for k,t in data["matrix"].items():
        n,m=t["shape"]
        rows.append([label[k],f"{m}→{n}",t["orders"],f"{t['matched']}/{t['variants']}",
                     f"{t['baseline']:.2f}",f"{t['best']:.2f}" if t["best"] else "—",
                     "是" if t["selected"] else "否"])
    a=data["attention"]
    msg=["## 在完整生成优化上进一步替换算子",
         "在组合解码器 tinygroup 上继续测试冻结矩阵乘法、词表采样、嵌入读取和注意力。先用独立的随机张量识别累加次序，再改变分块与权重物理布局。对每个形状逐个比较 BF16 位模式。计时轮换多份矩阵，工作集超过单卡 L2 容量。只让通过数值检验且单算子时间减少超过 3% 的选项进入组合。时间为 CUDA Graph 中每次调用的微秒中位数，未含加载或首次编译。",
         table(["算子","输入→输出","次序试验","匹配/测速候选","原 μs","匹配最短 μs","入选"],rows),
         f"注意力实验参考 [FlashAttention 的在线归一化次序](https://github.com/Dao-AILab/flash-attention/blob/v2.7.4.post1/csrc/flash_attn/src/softmax.h) 构造候选，在本机 PyTorch 二进制上验证。"
         f"{a['variants']} 种次序有 {a['matched']} 种通过首轮逐位核对，最少相差 {a['errors']} 个 BF16 值。再用 43 组缓存长度、活跃掩码与幅值做核对，{a['words']:,} 个有效输出中有 {a['extra']:,} 个不同。"
         f"筛选布局的耗时为现有变长实现的 {a['ratio']:.3f} 倍。"+("通过单算子筛选。" if a["selected"] else "保留原注意力。")]
    g,b=data["sample"]["gather"],data["sample"]["argmax"]
    msg.append(f"输入嵌入读取由 {g['baseline']:.2f} 到 {g['best']:.2f} μs，已有随机噪声时的类别选择由 {b['baseline']:.2f} 到 {b['best']:.2f} μs。分块选择每段最大值和最靠左的下标，再按顺序合并，保持相同的全词表随机数流。包含分块边界、相等最大值和末段填充对照。")
    listing=[]
    for k,r in data["probes"].items():
        listing.append([k,f"{r['matched']}/4",f"{r['words']:,}",f"{r['mismatch']:,}",
                        f"{r['ratio']:.4f}" if r["ratio"] is not None else "—"])
    msg+=[table(["候选","整批一致","核对 logits 数","不等数","相对原组合用时"],listing),
          "以四个先导批次在固定前缀上逐位比较所有活跃行的 logits，另核对自由采样整批结果。选中 " + (data["name"] or "无") +
          "。计时中不含固定前缀的验证。各候选配置与选择结果见[筛选记录](order_selected.json)。"]
    if "timing" in data:
        rows=[]
        for key,r in data["timing"].items():
            lab="GSM8K" if key=="gsm" else "MATH 整数"
            d=r["ordered_vs_compact"]
            x=r["ordered_vs_flash"]
            m=data["memory"][key]
            rows.append([lab,f"{r['identical']}/{r['pairs']}",f"{r['tokens']:,}",
                    f"{d['base_tps']:.1f}",f"{d['candidate_tps']:.1f}",f"{d['gain_pct']:+.2f}",
                    ci(d["ci95_pct"]),f"{x['gain_pct']:+.2f}",ci(x["ci95_pct"]),
                    f"{m['ordered']-m['compact']:+.0f}"])
        msg+=["### 在全新起点上检验剩余收益",
              "以下是完整的在线训练更新，每任务八个种子，每种子六个起点，三个方法的六种执行次序各出现一次。对同一输入只保留原始 FlashAttention 解码器的更新。核对两卡轨迹、KL、梯度、参数和优化器状态。原组合指 tinygroup，变长基线指未加组合优化的同后端解码器。速度为有效监督 token/s，额外常驻量是两种解码器创建时分配量的差，两卡分别取大，含 CUDA Graph 的私有缓冲。",
              table(["任务","全部一致","位置","原组合","新组合","相对原组合 %","95%","相对变长基线 %","95%","额外 MiB"],rows)]
    if "long" in data:
        y=data["long"]
        msg.append(f"单独对原组合和新组合复核三条连续 100 步的 GSM8K 训练轨迹。{y['pairs']} 组完整更新全部匹配，"
             f"每侧 {y['tokens']:,} 个位置。吞吐由 {y['base_tps']:.1f} 到 {y['candidate_tps']:.1f} token/s，"
             f"增幅 {y['gain_pct']:+.2f}%（95% 区间 {ci(y['ci95_pct'])}%），累计节省 {y['saved']:.2f} 秒。"
             "这个对照测量原组合之上的增量。")
    msg.append("预先复制权重改变常驻显存。检验只覆盖本机型号、软件版本、批量和实际运行的前缀，不能推出任意输入逐位等价。见[实施方案](order_protocol.json)和[独立检查](order_holdout_protocol.json)。")
    return msg
