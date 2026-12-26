"""Forward KL, payload accounting, numerical behavior and full-step timing."""
from . import target_plan as p
from .stream_results import NAMES


LABELS=dict(student="学生整算",teacher="教师整算",late32="末端分算 32",early32="提前分算 32",
            early16="提前分算 16",late16="末端分算 16",refresh32="提前后重算 32")


def label(g):
    return [NAMES[g["task"]],"只训练 A" if g["head"]=="A" else "训练 A 和 B"]


def short(d,table):
    if not d:
        return []
    from .next_report import ci
    rows=[]
    for g in d["groups"].values():
        x=g["contrasts"]["early32-vs-student"]
        y=g["contrasts"]["early32-vs-late32"]
        rows.append([*label(g),f"{x['gain_pct']:+.2f}",ci(x["ci95_pct"]),f"{x['wire_pct']:+.2f}",
                     f"{y['gain_pct']:+.2f}",f"{g['matches']['start']}/288"])
    return ["## 正向 KL 的输出头能否提前计算",
        "仅这里使用正向 KL。比较相同生成、相同分段教师前向和相同训练参数。前两项是 FP32 教师统计量提前计算相对传教师状态的整步吞吐变化及区间，载荷计入更新 B 的传输。最后两列比较同一种统计量在生成期间计算与结束后计算。",
        table(["任务","输出头","吞吐 Δ%","95%","载荷 Δ%","提前 Δ%","提前与末端一致"],rows),
        "共 1,152 个训练起点、6,912 次完整更新。比较限于同一目标和可训练集合。详见[正向 KL 与输出头实测](forward_training.md)和[通信推导](tilt.md)。"]


def article(d):
    from .next_report import mdtable as table,ci
    values=[]
    effects=[]
    traffic=[]
    errors=[]
    match=[]
    for g in d["groups"].values():
        for m in p.modes(g["head"]):
            z=g["metrics"][m]
            values.append([*label(g),LABELS[m],f"{z['ms']:.2f}",f"{z['tps']:.1f}",
                           f"{z['teacher_peak']/1024:.3f}",f"{z['student_peak']/1024:.3f}",
                           f"{z['cache']/2**20:.1f}"])
            traffic.append([*label(g),LABELS[m],*[f"{z[k]/2**20:.3f}" for k in ("forward","reply","refresh","wire")],
                           f"{z['inputs']/2**10:.2f}"])
            errors.append([*label(g),LABELS[m],*[f"{z[k]:.4g}" for k in ("loss_error","dh","da")],
                           f"{z['db']:.4g}" if g["head"]=="both" else "—"])
        for a,b in p.comparisons(g["head"]):
            z=g["contrasts"][b+"-vs-"+a]
            effects.append([*label(g),LABELS[b],LABELS[a],f"{z['gain_pct']:+.3f}",ci(z["ci95_pct"]),
                           f"{z['wire_pct']:+.2f}",f"{z['sign']['holm']:.5f}" if "sign" in z else "—"])
        match.append([*label(g),*[str(g["matches"][k]) for k in ("direct","start","other","algebra")]])
    body=["# 在生成结束前处理正向 KL 的教师分布",
        "本试验固定正向 KL，即 KL(教师 ∥ 学生)。反向 KL 的训练结果和精确通信问题另列。"
        "实验在冻结头链路诊断、反向流水试验和首批三个 GSM8K 损失方向训练种子之后设计。使用新种子，仍在同一题库和同一台机器上进行。"
        "每项任务的两种头训练选择共用种子，分别执行不同更新。不能合并成独立样本。",
        *short(d,table)[1:3],
        "## 教师在什么时刻需要学生的输入",
        "[Jonathan Chang 的 KL Cache Trick](https://jonathanc.net/blog/kl-cache-trick) 已经给出冻结学生头的概率加权均值缓存。"
        "对可训练学生头 W₀ + BA，令 U = HAᵀ。学生可在本地得到学生概率 p。教师分布 q 对学生隐梯度的贡献可拆为 qW₀ 和 (qB)A。"
        "A 的梯度只需要 qB 和学生本地的 H。B 的梯度还需要 qᵀU。损失需要教师熵、qW₀ 与 H 的内积、qB 与 U 的内积。完整计算使用所有词，未选稀疏候选。",
        "只训练 A 时，教师只读常量 W₀、B 和自己的状态，一旦有了前缀就能得到全部教师统计量。"
        "同时训练 B 时，本实验用学生训练前向得到 U。此前算过的教师词表概率可以保留，等 U 到达再算 qᵀU，或仅保留隐状态并在 U 到达后重投影。"
        "不能把解码器中的隐藏状态无条件视为训练前向。本试验独立执行学生训练前向。",
        "## 协议与计时",
        "教师为 Qwen3-8B，学生为 Qwen3-0.6B。每步从当前学生生成 16 条回答，最多 256 个词元，在全批回答词元上归一化一次。"
        "每次都更新主干 Q、V 适配器和输出头输入因子 A，分开比较固定 B 与更新 B。秩均为 8，输出头两因子初值非零。采用原反向流水的切点，不用本次计时重新调参。"
        "每任务 12 个种子，每个种子连续 24 个状态。每个状态轮换顺序复原后各跑六次完整更新，只有教师整算的更新进入下一状态。",
        "学生整算接收 BF16 教师状态。教师整算接收 BF16 学生状态并返回损失、BF16 隐梯度与可训练头的 FP32 梯度，两个 GPU 同步运行头的 AdamW。"
        "分算由学生计算 p 侧，教师计算 q 侧。末端分算等教师完整前向后再处理 q，提前分算逐段处理。两种方法采用相同的分块顺序。"
        "后缀 16 仅将消息中的 qW₀ 转为 BF16，其余统计量均为 FP32。后缀 32 保持各统计量为 FP32。"
        "所有路径使用 FP32 输出的 BF16 投影，冻结学生权重的梯度收缩先把输入拆为两项 BF16，分别做 FP32 输出的矩阵乘再相加。没有以这一近似冒充逐位 FP32。",
        "三组双卡并行执行。墙钟取两卡同步后的较大值，从清空梯度到两侧优化器完成，包含生成、师生主干、所有投影与梯度、必要的统计量缓存、通信和 B 更新传输。"
        "预热、输入准备、还原、哈希与独立参考计算不计。显存是调用内各设备最大已分配量，包含试验还原所需的常驻副本。缓存列只计提前分算时为 qᵀU 暂存的概率峰值。",
        table(["任务","输出头","实现","ms/步","词元/秒","教师 GiB","学生 GiB","暂存 q MiB"],values),
        "吞吐按汇总位置数除以汇总时间。每组前两行是预先固定的比较，双侧逐种子符号检验共八项做 Holm 校正。"
        "95% 区间在每一物理卡对内分别重抽四个配对种子，共 20,000 次。区间只反映本机与现有题库条件下的种子差异。",
        table(["任务","输出头","方案","对照","吞吐 Δ%","95%","载荷 Δ%","校正 p"],effects),
        "## 链路上发送了什么",
        "按每个训练步统计，前三列是头部计算阶段的学生发送、教师回复与更新后刷新，末列是独立的提示和回答通信。"
        "两因子均更新时，分算中学生发送 FP32 的 U，教师返回 qW₀、qB、qᵀU 和一个熵标量，学生将新的 B 同步到教师。"
        "教师不用 A。只训练 A 时省去 U、qᵀU 和 B 刷新，头部阶段完全单向。"
        "下表统计协议层张量，不含 NCCL 封包、试验校验和评测。",
        table(["任务","输出头","实现","发送 MiB","回复 MiB","刷新 MiB","头部 MiB","输入 KiB"],traffic),
        "对于 n 个位置，同时更新 A、B 时，分算 32 需 4,160n + 9,723,908 字节，分算 16 需 2,112n + 9,723,908 字节。"
        "与传递教师状态的 8,192n 比，从 2,412 或 1,600 个位置起严格更少。"
        "这两个数包含 B 刷新。本试验未采用归一化子空间编码，实际字宽、传输内容与[单次通信下界](tilt.md)不同。",
        "## 与独立参考的偏差",
        "每个起点都以相同学生和教师隐状态重新执行 FP32 词表投影、完整 log_softmax 和自动微分。"
        "下表 KL 是均值的最大绝对误差，梯度为逐次相对 L2 误差之最大值。隐梯度在主干实际消费的 BF16 精度上比较。",
        table(["任务","输出头","实现","KL","隐梯度","A 梯度","B 梯度"],errors),
        "每格分母为 288。逐位核对回答、两侧隐状态、损失、主干消费的隐梯度，以及主干和头的可训练梯度、参数和 AdamW 状态。"
        "第三个比较在只训练 A 时取提前 16 与末端 16，同时训练时取提前 32 与重算 32。最后一列改变收缩公式，浮点路径可能不同。",
        table(["任务","输出头","学生与教师整算","提前与末端 32","附加比较","整算与提前 32"],match),
        "这里的配对状态仅用于评估执行方式，没有另行建立答题准确率优势。"
        "见[固定方案](targets/protocol.json)、[CPU 验算](targets/cpu.json)、[汇总](targets/summary.json)、[逐种子](targets/seeds.csv)和[逐次更新](targets/calls.csv)。"]
    return "\n\n".join(body)+"\n"
