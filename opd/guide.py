"""Short guide to the existing evidence, with workloads kept separate."""
from . import runtime


def progress(d,ci):
    """A short entry point while long GPU panels are still being measured."""
    from .direct_trial import headline
    items=["# A800 全词表 OPD 研究导读",
           f"阶段报告更新于 {d['created_utc']}。只汇总已结束并通过核对的实验。须查看当前批次的时间戳和样本数。",
           f"绝对路径为 {runtime.ROOT}/next/report.html，也可直接读[中文报告](report.md)或查看[数据](summary.json)。",
           "## 已有证据",
           "[原始投影实验](../report.md)中，相对按位置分块，单遍协方差的整步吞吐变化 −0.14%，峰值显存下降 2.43 GiB。见[梯度与通信证明](frozen_head.md)。"]
    if d.get("decoder_confirmation",{}).get("complete"):
        items.append(headline(d["decoder_confirmation"],ci))
    if d.get("stream"):
        items.append("分卡训练中，提前处理已生成的前缀是主要收益来源。调整计算位置和调整流水线时序分开比较。详见[训练可更新输出头](stream_training.md)。")
    if d.get("accum_train"):
        vals=[]
        for k,label in (("gsm","GSM8K"),("math","MATH 整数")):
            a=d["accum_train"]["tasks"][k]["means"]
            x=a["independent"]["p95"]
            y=a["stratified"]["p95"]
            vals.append(f"{label} 从 {x:.3f} 秒降至 {y:.3f} 秒")
        items.append("[四微批独立训练](accum_training.md)中，分层抽样降低了第 95 百分位步时，"+"，".join(vals)+"。平均步时和准确率需分开判断。")
    items+=["## 研究方向","建议先看[可训练头通信](head_communication.md)、[方向限制](directional.md)、[双端同步](mirrored.md)和[正向与混合 KL](tilt.md)。"
        "这些推导假设公开实数头和联合开集。坐标数、字节数和总耗时分别记录。"
        "新颖性和录用可能性仍需进一步评审。","## 分项进度"]
    runs=(("directions","KL 方向的 72 次训练","kl_experiments.md"),
          ("caps","计划轮数上限","cap_training.md"),("checkpoints","实际冻结头的行列式检验","checkpoint_ranks.md"),
          ("answer_length","解码上限敏感性","length_sensitivity.md"),("dual","双卡分工","dual_training.md"),
          ("atomic","vLLM 复现性","atomic_replay.md"),("targets","正向目标预计算","forward_training.md"),
          ("widths","师生宽度组合","width_training.md"),("replica","优化器副本","replica_training.md"),
          ("contraction","隐梯度精度","contraction_training.md"),("replication","96 次独立训练复验","replication_training.md"))
    ready=[f"[{label}]({path})" for key,label,path in runs if d.get(key) and (runtime.ROOT/"next"/path).is_file()]
    pending=[label for key,label,path in runs if not d.get(key) or not (runtime.ROOT/"next"/path).is_file()]
    if ready:
        items.append("已汇总的项目有"+"、".join(ready)+"。")
    if pending:
        items.append("待汇总的项目有"+"、".join(pending)+"。")
    return "\n\n".join(items)+"\n"


def page(d,table,ci):
    from . import width_notes,retake_notes
    tasks=(("gsm","GSM8K"),("math","MATH 整数"))
    folder=str(runtime.ROOT/"next")
    paired=[]
    timed=[]
    for task,label in tasks:
        direct=d["decoder_confirmation"]["tasks"][task]
        full=direct["full"]
        stream=d["stream"]["tasks"][task]["comparisons"]
        pick=lambda new,base:next(x for x in stream if x["candidate"]==new and x["reference"]==base)
        a=pick("stream_remote","post_local")
        b=pick("stream_remote","stream_local")
        paired.append([label,f"{full['gain_pct']:+.2f}",ci(full["ci95_pct"]),f"{a['gain']:+.2f}",
                    f"{b['gain']:+.2f}",f"{b['head_change']:+.2f}"])
        dep=d["deployment"]["tasks"][task]
        acc=dep["accuracy"]
        timed.append([label,f"{dep['fixed_kl']['delta']:+.5f}",f"{dep['answer_nll']['delta']:+.5f}",
                      f"{100*acc['delta']:+.2f}",ci(acc["ci95"],100)])
    items=["# 全词表 OPD 研究导读",
        f"本机目录为 {folder}。优先读[通信论文草稿](head_draft.pdf)、[中文摘要](research_brief.md)和[交互报告](report.html)。",
        "**建议以可训练输出头的通信下界为主稿。** 每步最少需要传多少信息和每步实际快多少，是两个分别验证的问题。"
        "保持训练目标时，部署优先用完整轨迹解码优化。若师生必须分卡，提前启动教师可带来较大收益。"
        "相同排程下单独改动计算端，收益小得多。",
        "## 1. 速度增益来自哪一步",
        "单机 A800 80 GB，后期 0–5 号卡分为三组双卡并行。主配置为 Qwen3-8B 教师和 Qwen3-0.6B 学生。"
        "下表增幅均为百分比。第二列是在每卡放全套模型、冻结输出头时，优化完整生成相对原解码器的整步收益。"
        "第四列改用师生各放一张卡、训练输出头两个因子，比较流水教师算与整段学生算。末两列固定流水计划，仅将 KL 和梯度从学生端移至教师端。",
        table(["任务","完整解码","95%","分卡流水","只换计算端","头通信量"],paired),
        "两种部署的批量和训练参数不同，增幅不能相加。完整解码的 1,200 对更新逐位一致。"
        "分卡训练中相同切分下 1,200 步的两种计算位置也一致。跨切分时教师数值可能改变，不能将流水和整段宣称为逐位等价。"
        "见[训练输出头](stream_training.md)和[两端分担投影](dual_training.md)。",
        "[初始投影实验](../report.md)里，单遍协方差与较强的位置分块基线相比，数据并行整步吞吐变化 −0.14%，峰值内存减少 2.43 GiB。"
        "对双遍重算的优势不足以支持端到端加速主张。",
        *width_notes.short(d.get("widths"),table,ci),
        "## 2. 哪些结果可以作为论文贡献",
        "精确反向 KL 在公开一般位置实数头、联合开集和连续有限轮消息下，可给出两个方向全部可行预算。冻结头、只训练 A、只训练 B、同时训练和稠密头分别处理。"
        "正向 KL 另有局部连续代价和全紧盒高精度比特主项。取 8,192 个位置、秩 8、两个因子都训练且返回一个 KL，局部最少实数坐标为反向 17,992,633、正向 9,726,841。"
        "离散前缀、有限精度和权重同步必须单独处理。见[双向预算](directional.md)、[正向与混合 KL](tilt.md)、[位数与误差](precision.md)和[实测链路](head_experiments.md)。",
        "如果教师也要更新输出头和优化器副本，学生还须交付因子梯度或足够的状态。8B→0.6B、秩 8，两端同步时按实数坐标算，教师回传相对交换两套状态首次严格节省在 395 个位置。"
        "实现直接发送 FP32 因子梯度，报文字节相应门槛为 797。仅学生接收导数时两个门槛分别为 592 和 1,196。见[同步证明](mirrored.md)和[实测调用](replica_training.md)。",
        "相关工作已经覆盖[教师隐状态传输](https://bamos.github.io/2026/12/16/full-vocab-opd/)、[冻结头正向缓存](https://jonathanc.net/blog/kl-cache-trick)和[提前处理已生成前缀的公开摘要](https://acceptodds.com/papers/iclr2027-24418)。"
        "新推导仍需同行审查。投稿主张宜聚焦训练因子改变消息的条件、可达成本及其与实测时间的差异。",
        "## 3. 多跑更新能否提高正确率",
        "固定相同墙钟，优化完整解码后减去原版的终点评测如下。KL 使用初始学生的固定前缀，NLL 使用验证题给定答案，越低越好。准确率差和区间为百分点，GSM8K 取 256 上限，MATH 整数取 512。",
        table(["任务","Δ 反向 KL","Δ 标签 NLL","Δ 准确率","95%"],timed),
        "固定前缀 KL 与参考 NLL 的变化方向相反。各任务 12 个新配对种子，准确率区间覆盖零，不能据此证明等效。"
        "另按相同更新次数做 [72 次 KL 方向训练](kl_experiments.md)。下表仅比较纯正向减纯反向，训练目标和生成长度可以改变。"]
    if d["directions"]:
        rows=[]
        for key,label in tasks:
            z=d["directions"]["tasks"][key]["primary"]
            a,b=z["forward_nll"],z["forward_accuracy"]
            rows.append([label,f"{a['delta']:+.4f}",f"{100*b['delta']:+.2f}",ci(b["ci95"],100),f"{b['sign']['holm']:.4f}"])
        items+=[table(["任务","Δ 标签 NLL","Δ 准确率 pp","95% pp","准确率校正 p"],rows)]
    if d.get("answer_length"):
        x=d["answer_length"]["tasks"]
        gsm,math=[x[k]["contrasts"]["forward"]["long"] for k in ("gsm","math")]
        items+=[f"两个任务的正向 KL 参考 NLL 都更低，主准确率未同步提高。MATH 512 上限下 12 个种子都下降，"
               "符号检验按种子，区间还考虑题目差异，两者回答的问题不同。"
               f"[事后延长生成](length_sensitivity.md)至 GSM8K 512、MATH 1,024 后，正向减反向准确率差依次为 "
               f"{100*gsm['delta']:+.2f} 和 {100*math['delta']:+.2f} 个百分点，MATH 的 95% 区间为 {ci(math['ci95'],100)}。"]
    if d.get("contraction"):
        rows=[]
        for k,label in tasks:
            q=d["contraction"]["tasks"][k]
            timings=q["paired"]["contrasts"]
            diff=q["fits"]["comparisons"]["two_dual"]["accuracy"]
            rows.append([label,f"{timings['full_dual-vs-full_local']['gain_pct']:+.2f}",
                      f"{timings['two_dual-vs-two_local']['gain_pct']:+.2f}",
                      f"{timings['one_dual-vs-one_local']['gain_pct']:+.2f}",
                      f"{100*diff['delta']:+.2f}",ci(diff["ci95"],100)])
        items+=["## 4. 单卡算法变快以后还有多少分工收益",
            "输出头可训练时，按相同精度列出双卡分工相对学生独算的整步增幅。每次只更换隐梯度中的一次乘法。末两列另取新种子训练 100 步，比较补偿分工减 FP32 学生算的主准确率。",
            table(["任务","FP32 %","补偿 %","单项 %","Δ 准确率 pp","95% pp"],rows),
            "补偿和单项都改变浮点计算。详见[计算精度与 72 次训练](contraction_training.md)。"]
    if d.get("replication"):
        items+=["## 5. 分层抽样的复验",
                retake_notes.conclusions(d["replication"]),
                "另取 24 个训练种子，复用原试题，四组分别训练。参见[96 次训练和四项准确率检验](replication_training.md)。"]
    items+=["## 6. 数据和复核",
        "冻结输出头的下界可在[四个实际 Qwen3 师生组合](checkpoint_ranks.md)上核对。检验直接读取 BF16 权重，精确验证实数模型需要的秩。有限精度通信所需字节仍取决于精度要求和输入域。",
        "通信研究另见[正向分算与 B 刷新](forward_training.md)。另一份[生成预算论文草稿](paper_draft.pdf)与[证明](proof.md)讨论截断偏差、方差与峰值。"
        "实测见[梯度累积](accum_training.md)、[保留前两阶矩的预算上限](cap_training.md)和[vLLM 重放](atomic_replay.md)。",
        "全部结果见[完整中文报告](report.md)和[汇总数据](summary.json)。基础题库重复使用，受控复跑次数与独立训练次数分开。"
        "部分实验由先前观察驱动，未进行跨全部探索的统一误差控制。"
        f"源代码在 {runtime.PROJECT}，可离线核验的压缩包在 {runtime.ROOT}/OPD-study.zip。"]
    return "\n\n".join(items)+"\n"
