"""Communicate measured time and observed matching separately from communication theory."""
from . import dual_plan as p
from .stream_results import NAMES


LABELS=dict(post_local="整段、学生",post_dual="整段、两卡",stream_local="流水、学生",
            stream_remote="流水、教师",serial="流水、分工串行",dual="流水、分工并行")


def short(d,table,ci):
    if not d:
        return []
    rows=[]
    for task,g in d["tasks"].items():
        for a,b in p.CONTRASTS:
            q=g["contrasts"][b+"-vs-"+a]
            same=dict(post_local="post" if b=="post_dual" else "across",
                      stream_local="parallel",stream_remote="live",serial="sequence")[a]
            rows.append([NAMES[task],LABELS[b],LABELS[a],f"{q['gain_pct']:+.2f}",ci(q["ci95_pct"]),
                f"{g['match'][same]}/288",f"{q['sign']['holm']:.5f}" if "sign" in q else "—"])
    return ["## 两张卡能否分担全词表计算",
        "在每项任务的 12 个新种子上，各取连续 24 个训练起点。每个起点重跑六条路径，得到 576 组、3,456 次实测。两卡按监督位置分工，保留单卡的梯度累加次序，计入头梯度同步。下表的正数表示左侧方案每秒处理的监督位置更多。",
        table(["任务","方案","参照","吞吐 Δ%","95%","更新相同","校正 p"],rows),
        "各任务前四项合并做八项 Holm 校正。最后一项只做描述，更新相同列要求全部四条流水路径一致。跨分段时教师隐状态可能有浮点差异。详见[按位置分工的逐项结果](dual_training.md)及[有限发送预算的定理](directional.md)。"]


def article(d):
    from .next_report import mdtable as table,ci
    clocks=[]
    traffic=[]
    comparisons=[]
    full=[]
    for task,g in d["tasks"].items():
        for mode in p.ARMS:
            z=g["metrics"][mode]
            clocks.append([NAMES[task],LABELS[mode],f"{z['tokens']:,}",f"{z['tps']:,.1f}",f"{z['mean_ms']:.2f}",
                           f"{z['stage_ms']:.2f}" if mode in p.DUAL else "—",f"{z['same']}/288"])
            traffic.append([NAMES[task],LABELS[mode],*[f"{z[j]/2**20:.3f}" for j in ("forward","reply","refresh","head_bytes")],
                            f"{z['teacher_peak']/1024:.2f}",f"{z['student_peak']/1024:.2f}"])
        for a,b in p.CONTRASTS:
            q=g["contrasts"][b+"-vs-"+a]
            comparisons.append([NAMES[task],LABELS[b],LABELS[a],f"{q['delta_ms']:+.2f}",f"{q['delta_mib']:+.2f}",
               *[f"{q['pairs'][pair]:+.2f}" for pair in p.s.PAIRS]])
        z=g["metrics"]["dual"]
        full.append(f"{NAMES[task]} 每步平均 {z['tokens']/288:,.1f} 个位置，交给教师 {z['prefix']:,.1f} 个。"
                    f"总位置数不足以分工而退回学生计算的起点为 {g['match']['fallback']} 个。")
    return "\n\n".join(["# 让两张 A800 同时计算输出头",
        "单机链路测量显示，减少传输可以节省的时间远小于全部输出投影时间。若两端都持有两个输出头，便可以按位置分工。这里检验完整蒸馏更新的步时和可复现性，另记录实际载荷。",
        *short(d,table,ci),
        "## 算术和通信",
        "学生在每次更新前按当前参数采样 16 个回答，上限为 256。使用 Qwen3-8B、Qwen3-0.6B，训练学生 Q、V 和独立输出头两个秩 8 因子。第一张卡运行教师，第二张卡运行学生。整段组将回答全部生成后交给教师。流水组使用此前[先导实验](stream/design.json)冻结的切分。所有组都使用实际生成的全部监督位置。",
        "基线每 1,024 个位置计算一个全词表矩阵块，最后一块可不满。令 n 为实际位置数，m 为最接近 n/2 的整块前缀长度，恰好居中时取更大的整块长度，且至少留一个位置给学生。学生将前 m 个学生隐状态和已乘输入因子的特征发给教师。教师发送其余位置的教师隐状态。双方各自在本地计算两次投影、反向 KL、行梯度和主要的隐梯度收缩。",
        "为了逐位核对原算术，教师发回前缀各行的 FP32 损失、低秩项和基础隐梯度，以及输出因子 B 的部分梯度。学生保留本地各块的 logit 梯度，收到教师的部分和后，按原有块次序累加自己的 B 梯度。学生统一执行完整行数的其余矩阵乘法和除法。这会增加暂存开销。只有一块时全在学生侧计算。两卡需要的最终 A、B 梯度以 FP32 发给教师，双方分别更新各自的头与 AdamW 状态。",
        "串行对照使用相同分工和报文，学生等待教师发回前缀结果后才开始自己的输出头计算。流水教师组由教师算全部位置并直接回传完整梯度，复用原有的双端优化器方案。仅学生算的组不维护教师处的学生头副本。",
        "## 逐项步时和数值检查",*full,
        table(["任务","路径","总监督位置","token/s","均步 ms","分工段 ms","同切分匹配"],clocks),
        "每行包含 288 个真实更新。从清梯度开始，计入采样、两个主干、全部输出头计算、通信、反传和优化器，以两端同步墙钟较大者计时。复原起点、准备问题、预热和校验在步时外。分工段用双端 CUDA 事件分别从隐状态就绪计到传完头梯度，逐步取较大值再平均，包含等待。它和整步时间的起点不同。",
        "同切分匹配比较同一教师处理顺序下的学生单算参照。要求采样、两侧隐状态、KL、返回主干的 BF16 梯度、全部训练参数及其梯度和 AdamW 状态一致。参与双端更新时另核对头副本。校验使用逐步摘要。切分方式不同的两条路径可能因教师前向浮点差异而产生不同监督信号。",
        "## 每步通信与峰值显存",
        table(["任务","路径","正向 MiB","回传 MiB","刷新 MiB","合计 MiB","教师 GiB","学生 GiB"],traffic),
        "通信只统计输出头相关张量，不含生成过程的 token 消息和 NCCL 控制信息。刷新是学生另发给教师的最终头梯度。投影阶段使用可直接还原计算次序的定长字段。连续实数最少坐标和这些实际数据的字节量有不同定义。峰值取全部计时更新中各端最大的 PyTorch 已分配显存，不含外部库全部保留量。",
        table(["任务","方案","参照","Δ ms","Δ MiB","卡 0–1 %","卡 2–3 %","卡 4–5 %"],comparisons),
        "前两列差值是方案减参照，最后三列是各自吞吐增幅。每组六种方案轮换执行，每个位置都出现四次。按双卡组分层，每组四个训练种子配对抽样，共 20,000 次。每个起点只有流水分工并行组进入下一步。复用题目和硬件，这组测试不提供新的独立收敛或准确率结果。",
        "可核对[冻结方案](dual/protocol.json)、[配对统计](dual/summary.json)、[逐种子计时](dual/seeds.csv)和[每次调用](dual/calls.csv)。"])+"\n"
