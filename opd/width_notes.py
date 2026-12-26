"""Reader-facing interpretation of the vector-byte break-even point."""
from . import width_plan as p


NAMES = {"8-06":"8B→0.6B", "14-06":"14B→0.6B", "8-4":"8B→4B", "14-4":"14B→4B"}
LABEL = dict(local="学生",remote="教师",dual="分工并行",serial="分工串行",wide="学生大块",wide_remote="教师大块")


def short(d,table,ci):
    if not d:
        return []
    rows = []
    for task,g in d["tasks"].items():
        r = g["contrasts"]["remote-vs-local"]
        u = g["contrasts"]["dual-vs-local"]
        link = g["links"]["8192"]
        rows.append([NAMES[task],f"{g['vector_pct']:+.0f}",
              f"{link['remote']['median_ms']-link['local']['median_ms']:+.3f}",f"{r['gain_pct']:+.2f}",
              ci(r["ci95_pct"]),f"{u['gain_pct']:+.2f}",ci(u["ci95_pct"]),f"{g['match']['same_tile']}/288"])
    return ["## 用四组模型区分通信量、链路时间和整步吞吐",
        "冻结输出头，统一使用 1,024 行分块，基准由学生计算。教师算一列仅改变计算端，并行一列把整块监督位置分到两张卡上。"
        "向量变化按双向相对单向的 BF16 字节计算。链路差为 8,192 个位置上教师算减学生算的纯通信中位毫秒数，包含标量。"
        "整步按实际生成长度计算，每步至多 4,096 个位置。区间为配对 95% 区间。",
        table(["模型","向量 Δ%","链路 Δms","教师算 %","95%","并行 %","95%","四路更新相同"],rows),
        "4B 指 Qwen3-4B-Instruct-2507。14B→4B 处在向量字节持平点，教师另需返回 4 字节标量。"
        "详见[逐级计时及大块对照](width_training.md)。"]


def article(d):
    from .next_report import mdtable as table,ci
    timings,traffic,tests,control,links,devices = [],[],[],[],[],[]
    for task,g in d["tasks"].items():
        for m in p.ARMS:
            x = g["metrics"][m]
            timings.append([NAMES[task],LABEL[m],f"{x['tokens']/288:.1f}",f"{x['tps']:,.2f}",
                 f"{x['mean_ms']:.2f}",f"{x['probe_ms']:.3f}",f"{x['matches']}/288",f"{x['max_kl_abs']:.2e}"])
            traffic.append([NAMES[task],LABEL[m],f"{x['prefix']:.1f}",f"{x['head_bytes']/2**20:.4f}",
                 f"{x['token_bytes']/2**10:.3f}",f"{x['teacher_peak']/1024:.2f}",f"{x['student_peak']/1024:.2f}"])
        for a,b in p.CONTRASTS:
            z = g["contrasts"][b+"-vs-"+a]
            devices.append([NAMES[task],LABEL[b],LABEL[a],*[f"{z['pairs'][v]:+.2f}" for v in p.s.PAIRS]])
            tests.append([NAMES[task],LABEL[b],LABEL[a],f"{z['delta_ms']:+.2f}",f"{z['gain_pct']:+.2f}",
                       ci(z["ci95_pct"]),f"{z['sign']['holm']:.5f}" if "sign" in z else "—",
                       f"{z['matches']}/288"])
        for n in p.SIZES:
            block = g["links"][str(n)]
            pair = [block[k] for k in ("local","remote","dual")]
            links.append([NAMES[task],f"{n:,}",*[f"{y['head_bytes']/2**20:.5f}" for y in pair],
                          *[f"{y['median_ms']:.3f} / {y['p95_ms']:.3f}" for y in pair]])
        z = g["match"]
        control.append([NAMES[task],g["t"],g["d"],f"{z['fallback']}/288",f"{z['same_tile']}/288",
                        f"{z['all']}/288",f"{z['replayed']}/864"])
    return "\n\n".join(["# 师生分卡时，通信临界点是否也是速度临界点",
        "原有的 Qwen3-8B→0.6B 对照只覆盖了双向向量较小的情况。这里用本机四个词表完全相同的检查点做交叉对照，"
        "实际检验节省 60%、节省 50%、持平和增加 25% 四种情形。未使用 1.7B。相同计算端的比较都在同一模型组合内进行。",
        *short(d,table,ci),
        "## 为什么字节量可提前确定",
        "令 n 为本步有效位置数，d 和 t 是学生和教师的隐层宽度。只在学生端算，传 2nt 字节的教师状态。"
        "只在教师端算，传 2nd 字节的学生状态，返回 2nd 字节的学生隐梯度和 4 字节的损失。"
        "这些数字包含实际用到的张量，剔除了 NCCL 协议开销。生成过程中的 token 报文单列。",
        "若教师计算最前面 m 个位置，且 0 < m < n，两侧交换状态，教师再返回前缀的梯度与逐行损失。"
        "共 2(n−m)t + 4md + 4m 字节。逐行 FP32 损失在学生端按原顺序合并。取最接近 n/2 的 1,024 行整块前缀，"
        "平局向上，至少给学生留一个位置。不能分工时全部交给学生。串行路径发送相同报文，学生收到前缀结果才开始自己的词表运算。",
        "## 训练时钟和数值检查",
        "Qwen3 系列，教师 8B 或 14B，学生 0.6B 或 4B-Instruct-2507。每张卡持有两个冻结输出头，学生嵌入绑定并冻结。"
        "训练学生主干 Q、V 秩 8 LoRA，AdamW 学习率 0.00001。共用 0.6B 的提示模板和原版 CUDA Graph 解码器。"
        "每步在 GSM8K 训练问题上重新采样 16 条回答，达到 EOS 或 256 结束。"
        "教师沿用 8B→0.6B 先导试验得到的 160 和 256 两个释放点，未对其他模型重新调参。",
        f"三对 A800 同时工作，每对四个种子，每个模型组合 12 个种子。每个种子 24 个连续起点，合计 {d['states']:,} 个起点，"
        f"{d['calls']:,} 次完整更新。每次从该状态复原 LoRA、AdamW 和抽样流，使用轮换顺序，只有学生 1,024 行基准进入下一步。"
        "用两端同步墙钟较大值，从清梯度到参数更新完成，含生成、两个主干、投影、反传和传输。预热、准备提示、复原与校验在计时外。"
        "吞吐按总监督位置除以总秒数。大块使用 2,048 行，其余使用 1,024 行。投影用 BF16 输入、FP32 GEMM 输出，"
        "梯度系数取 BF16。相同的数学目标允许浮点误差。",
        table(["模型","路径","均位置","token/s","均步 ms","投影 ms","对学生相同","KL 最大差"],timings),
        f"投影列单独复用固定起点的隐状态各测三遍，包含实际通信。选择每条轨迹第 1、7、13、19 步，合计 {d['probes']:,} 次。"
        "该列取各次双端同步墙钟较大值的平均，无法直接从整步耗时中扣除。",
        table(["模型","教师宽","学生宽","无法分工","同块四路","全部六路","投影重放"],control),
        "更新相同要求回答、师生隐状态、标量 KL、回传 BF16 隐梯度、主干 LoRA 梯度、参数及 AdamW 状态的逐步摘要相同。"
        "投影重放单独检查同路径整步内的 KL 与隐梯度。较大的分块可能改变矩阵计算顺序。未按比对结果筛选样本。",
        "## 逐项对照",
        table(["模型","方案","参照","整步 Δms","吞吐 Δ%","95%","校正 p","相同更新"],tests),
        "每行是方案减参照。按物理卡对分层，在每对四个种子内配对重抽 20,000 次。每组合前四个对照共同进行 16 项 Holm 校正，"
        "采用种子级双侧精确符号检验。区间逐项给出。末三项为描述性对照。题目重复且共用同一主机，结果不能外推至其他互联。",
        table(["模型","方案","参照","0–1 增幅 %","2–3 增幅 %","4–5 增幅 %"],devices),
        "## 报文和显存",
        table(["模型","路径","平均教师行","头 MiB","生成 KiB","教师 GiB","学生 GiB"],traffic),
        "头和生成消息按步平均。显存是该端整步 PyTorch 已分配峰值的最大值，包含载入模型，未统计外部库的全部占用。",
        "## 纯传输",
        table(["模型","位置","学生 MiB","教师 MiB","分工 MiB","学生 ms","教师 ms","分工 ms"],links),
        f"每种尺寸每条路径 288 次，合计 {d['link_calls']:,} 次。预分配与训练报文相同的形状和类型，"
        "包含每轮 P2P 的提交和同步，不含模型运算。每个时间格依次为中位数与 P95。8,192 只用于链路压测。"
        "该实验只比较相同状态下的系统开销，不评估训练后答题或长期收敛。",
        "可复核[方案](widths/protocol.json)、[汇总](widths/summary.json)、[逐种子](widths/seeds.csv)、"
        "[逐次更新](widths/calls.csv)、[投影复跑](widths/probes.csv)及[链路数据](widths/links.csv)。"])+"\n"
