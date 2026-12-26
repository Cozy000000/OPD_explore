"""Interpret measured optimizer copies separately from mathematical coordinates."""
from . import replica_plan as p


LABELS=dict(single="仅学生",refresh="刷新",repeat="双方重算",remote="教师算",serial="分工串行",dual="分工并行")


def short(d,table,ci):
    if not d:
        return []
    rows=[]
    for n in p.PRIMARY:
        g=d["sizes"][str(n)]
        z=g["contrasts"]["remote-vs-repeat"]
        y=g["contrasts"]["dual-vs-refresh"]
        rows.append([f"{n:,}",f"{g['ordinary']:,}",f"{g['joint']:,}",
             f"{z['payload_pct']:+.2f}",f"{z['gain_pct']:+.2f}",ci(z["ci95_pct"]),f"{y['gain_pct']:+.2f}"])
    return ["## 让教师也同步更新学生输出头",
        "教师若要在下一步直接使用学生输出头，可以保留它的参数和优化器副本。此时学生端计算完毕后还要交付头梯度，或发送状态让教师重算。"
        "表中第 2、3 列是仅学生需要导数、双方都需要因子梯度两种任务的最少实数坐标。后四列是独立 GPU 实测。"
        "载荷与教师算增幅相对两端各算一次，并行增幅相对学生计算后发回梯度。",
        table(["位置","仅学生","两端同步","载荷 Δ%","教师算 %","95%","并行 %"],rows),
        f"使用真实 GSM8K 隐状态和非零 AdamW 一阶、二阶矩。{d['matched']:,}/{d['calls']:,} 次与参照学生更新相同，"
        f"{d['mirrored']:,}/{d['expected']:,} 次需要副本的调用两端一致。只计入输出头、通信和头优化器。详见[同步下界](mirrored.md)和[同步开销](replica_training.md)。"]


def article(d):
    from .next_report import mdtable as table,ci
    latency,wire,testing=[],[],[]
    for n in p.SIZES:
        g=d["sizes"][str(n)]
        vals=[g["metrics"][m] for m in p.MODES]
        latency.append([f"{n:,}",*[f"{z['mean_ms']:.3f}" for z in vals],f"{g['matched']}/432",f"{g['mirrored']}/360"])
        wire.append([f"{n:,}",*[f"{z['head_bytes']/2**20:.5f}" for z in vals],
                      f"{g['joint']:,}",f"{g['ordinary']:,}"])
        if n in p.PRIMARY:
            for a,b in p.CONTRASTS[:p.PAIRWISE]:
                z=g["contrasts"][b+"-vs-"+a]
                testing.append([f"{n:,}",LABELS[b],LABELS[a],f"{z['delta_ms']:+.3f}",
                       f"{z['gain_pct']:+.2f}",ci(z["ci95_pct"]),f"{z['sign']['holm']:.5f}"])
    header=["位置",*[LABELS[k] for k in p.MODES]]
    return "\n\n".join(["# 两端都要更新输出头时，选择在哪里计算",
        "在下一步需要随时切换计算端的系统中，教师可能要保存学生输出头副本。本实验分别测量维持两份秩 8 输出头的代价、额外重算和通信量。"
        "若部署不需要切换或教师不使用学生头，则可以只在学生端维护参数，最左边的参照对应这个较弱要求。",
        *short(d,table,ci),
        "## 六条实际路径",
        "每对 A800 上分别有一张教师和学生卡，双方持有两个输出头。教师为 Qwen3-8B，学生为 Qwen3-0.6B。"
        "初始化非零输出头 A、B 因子，学生主干 Q、V 同时训练。每个种子先用训练问题实际更新一次，保留两端一致且有历史的头优化器。"
        "随后用更新后的学生在留出的 GSM8K 问题上生成，收集教师和学生隐状态。打乱有效位置，取嵌套前缀到 8,192。"
        "以下实测均在同一组初始参数、AdamW 一阶和二阶矩上复跑。所有组的投影、隐层梯度、两个因子梯度均使用相同的 1,024 行分块。",
        "1. 仅学生计算时只传教师隐状态，学生更新输出头。",
        "2. 刷新路径在学生计算后将两个 FP32 因子梯度发给教师。两端各走一步优化器。",
        "3. 双方重算交换两套 BF16 隐状态。两张卡分别执行全部投影和梯度计算，再各自更新。",
        "4. 教师算接收 BF16 学生隐状态，回传 BF16 隐梯度、两个 FP32 因子梯度和一个 FP32 KL。教师本地保留头梯度。",
        "5. 分工并行依照[分卡训练](dual_training.md)按位置分工，教师发送前缀中间量，学生维持原顺序归约。学生另将最终两个因子梯度发给教师。",
        "6. 分工串行的报文与并行相同，学生等到前缀结果才开始计算后缀。",
        "## 三个不同的临界点",
        "保留两个因子副本时，按 [同步证明](mirrored.md) 的连续实坐标计费，395 个位置起，发送全部学生状态并压缩回传比交换两套隐状态更省。"
        "若允许只在学生侧保有梯度，和单向传教师状态相比的节省门槛为 592。"
        "实际 GPU 报文没有做基变换。两份 FP32 因子梯度合计 4,894,720 字节。"
        "教师算需要 4,096n + 4,894,724 字节，双方重算为 10,240n，首次严格小于后者在 n = 797。"
        "同仅学生的 8,192n 相比，首次严格节省在 1,196。刷新消耗 8,192n + 4,894,720，在 2,390 与双方重算持平。"
        "这些转折点由报文定义确定。速度还依赖计算并发和排队。",
        table([*header,"同步坐标","原坐标"],wire),
        "前六个方案列为一次头调用传输的 MiB，不包含初次加载、生成、NCCL 控制流。最后两列是根据连续理论计算的实数坐标，不能直接乘固定字节数得到实际下界。",
        "## 计时和一致性",
        table([*header,"学生匹配","副本匹配"],latency),
        "时间单位为毫秒。每行每个方法 12 个种子，各 6 遍。每个种子轮换顺序，每种方法在每个时隙都出现一次。"
        "从头梯度清空到头优化器完成，取两端同步墙钟的较大值再平均。实际投影、梯度、传输和更新全部计入。"
        "初始完整训练步、后续生成和采集主干激活、预热、校验以及复原在该时钟之外。"
        "学生匹配要求交付的 BF16 隐梯度、KL、两因子梯度、参数和 AdamW 状态都与该输入的首个仅学生参照一致。"
        "副本匹配只检查有双端输出要求的五条路径。没有按一致性筛选计时。",
        table(["位置","方案","参照","Δ ms","吞吐 Δ%","95%","校正 p"],testing),
        "差值为方案减参照，正的吞吐增幅代表更快。四个主要长度和四项预设比较使用双侧配对符号检验，按 16 项 Holm 校正。"
        "按三组双卡分层重抽 12 个种子，共 20,000 次。复用题目和设备，不能把同一激活的重复计时视作独立模型。",
        "见[固定方案](replica/protocol.json)、[全部统计](replica/summary.json)、[逐次记录](replica/calls.csv)和[逐种子汇总](replica/seeds.csv)。"])+"\n"
