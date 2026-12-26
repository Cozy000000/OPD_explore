"""Bilingual manuscript inputs for the split-head training follow-up."""
from .stream_results import ROUTES,NAMES


def fmt(x):
    return f"[{x[0]:+.2f}, {x[1]:+.2f}]"


def compact(d):
    if not d:
        return []
    primary=[]
    for task,x in d["tasks"].items():
        r=x["comparisons"][0]
        same=x["comparisons"][1]
        link=x["comparisons"][4]
        primary.append(f"{NAMES[task]} 相对整段教师计算后把隐状态发给学生，边生成边做教师前向并回传梯度的整步吞吐变化为 **{r['gain']:+.2f}%**（95% 区间 {fmt(r['ci'])}%）。固定相同切分和计算端，只改变能否提前启动教师，吞吐变化 {same['gain']:+.2f}%。固定相同流水排程，只把 KL 移到教师端，变化 {link['gain']:+.2f}%。")
    return [*primary,
        "[Streaming OPD](https://arxiv.org/abs/2611.22298) 已讨论分段交付。另在 [ChunkOPD 的在审稿公开摘要](https://acceptodds.com/papers/iclr2027-24418) 中，作者已经提出让教师在生成期间处理已提交的前缀。该摘要与本实验使用的重叠机制直接相关。没有复现其完整系统，本文不主张首创前缀打分。",
        f"追加了 {d['fits']} 次 100 步的输出头与主干联合训练。独立运行时，固定同一套分块计划，在两种计算位置间逐步核对，{d['matched']:,}/1,200 步的采样、师生隐状态、损失、梯度、权重和优化器状态均一致。全部 {d['mirror']:,} 次教师端更新都核对了两份输出头的梯度、权重和 AdamW 状态。"
        "适用于师生分卡、每批 16 条的同步更新。与两卡各放全套模型的实验分开计数。见[跨步训练报告](stream_training.md)。"]


def section(d,table,brief=False):
    if not d:
        return []
    out=["## 让教师提前处理当前批的前缀",*compact(d)]
    out.extend(["这里每组双卡分别放一套 8B 教师和 0.6B 学生。每步由当前学生重新生成 16 条回答，最多 256 个词元。保留全部已生成位置的反向 KL，按全批有效回答词元总数做一次归一化，等本批完成后才更新参数。基础嵌入冻结。除主干 Q、V 的秩 8 适配器外，在输出端加独立的秩 8 适配器，同时训练两个非零因子。以下 36 条训练轨迹单列，不计入冻结头实验。",
        "### 跨步更新为什么不必每次发送适配器权重",
        "学生侧计算时，只发送教师隐状态。教师侧计算时，学生发送 BF16 隐状态，教师回传学生反传实际使用的 BF16 隐层梯度、两个 FP32 因子梯度和一个 FP32 KL。保留完整的因子梯度，省去正交变换。令 n 为监督位置数。按这两种数值格式，一次头部通信分别为 8,192n 与 4,096n + 4,894,724 字节。从 1,196 个位置起后者更小。这里计入的是实际数据类型，前述 592 则来自等价实数坐标计数。",
        "头部的两端采用完全相同的初始化、FP32 梯度和独立于主干的融合 AdamW，学习率为 1e-5。当前实验无需下一步权重广播。若使用跨主干和头部的全局裁剪、异步更新、不同的浮点规约或混合两种计算位置，可能需要同步公共标量或重新复制状态。协议的模型载荷不含用于计时、校验或评测的额外信息。"])
    schedule=[]
    main=[]
    details=[]
    verify=[]
    diagnostic=[]
    scores=[]
    for key,x in d["tasks"].items():
        name=NAMES[key]
        pred=d["design"]["tasks"][key]
        schedule.append([name," / ".join(map(str,pred["cuts"])),f"{pred['post_ms']:.2f}",
                      f"{pred['regular_ms']:.2f}",f"{pred['critical_ms']:.2f}",f"{x['cache_mib']:.1f}"])
        for mode,z in x["route"].items():
            main.append([name,ROUTES[mode],f"{z['ms']:.2f}",f"{z['tps']:,.2f}",
                     f"{z['head_mib']:.3f}",f"{z['input_kib']:.2f}",f"{z['peak_mib']/1024:.2f}"])
        for a in x["comparisons"]:
            details.append([name,ROUTES[a["candidate"]],ROUTES[a["reference"]],f"{a['gain']:+.2f}",
                            fmt(a["ci"]),f"{a['wins']}/6",f"{a['byte_change']:+.2f}"])
        z=x["checks"]
        verify.append([name,f"{z['packet_match']}/144",f"{z['paired']}/144",f"{z['teacher_match']}/144",
                       f"{z['backbone_match']}/144",f"{z['full_match']}/144",f"{z['stable']}/600"])
        diagnostic.append([name]+[f"{x['max_error'][s]:.4g}" for s in
                              ("teacher","hidden_gradient","a","b","backbone")])
        z=x["validation"]
        for m,row in z["paths"].items():
            scores.append([name,ROUTES[m]]+[f"{v:.6f}" for v in row])
    out.extend(["### 排程如何选择",
        "最后一个提示位置预测第一个回答词元。采样 u 个词元后，若该条仍在继续，则教师可读入这 u 个回答词元，提前得到第 u+1 个预测。若该条自然结束或已达上限，教师只读回答长度减一。每层保留前缀 KV，只计算新增查询，用右下对齐的因果掩码。每轮传入 int32 的提示或新增词元和每行可用数量。完成的行不再进入教师注意力。",
        "用独立的 6 条校准轨迹估计每个候选边界 v 的到达时刻 R(v)，以及已经处理到 u 后新增一块的服务时间 S(u,v)。设 F(k,v) 为 k 块后最早完成时刻，则 F(k,v) = minᵤ{max(F(k−1,u),R(v))+S(u,v)}。在相同边界和块数上，更早的完成时间对任何后续安排均不劣，由归纳得到递推最优性。末端取学生训练前向与教师完成时刻的较大者，再对块数取最小。并列时优先少分块，再取教师更早完成。该结论针对给定的确定性时间表。真实到达时间、并发争用和传输成本会随排程变化。",
        "每任务 11 个候选终点，最多 5 块，穷举全部 386 种合法计划复核。0 表示立即启动提示前向。固定间隔对照取 0、64、128、192、256。下表时间仅为头部开始前两侧都已就绪的**预测**时间，KV 为预分配缓存。",
        table(["任务","选择的终点","整段 ms","固定 ms","选择 ms","KV MiB"],schedule),
        "### 真实训练时钟",
        f"{d['paired']} 个配对起点各自执行六种完整真实更新。每个训练种子取前 24 步，轮换顺序并且只把流水教师算的参数传到下一起点。整段先完成生成，再跑一次完整教师前向。分块结束后算沿用所选分块，等回答结束才把生成段交给教师。流水允许当前批生成和教师计算重叠。固定间隔教师算采用等间隔。计时包含消息打包、生成、主干、双侧投影和全词表梯度、传输、学生反传和 AdamW，取双卡较慢的同步墙钟。题目查找、恢复、校验和评测单列。输入通信按固定宽度打包，头部载荷与输入载荷分开。",
        table(["任务","方案","ms/步","词元/秒","头 MiB/步","输入 KiB/步","峰值 GiB"],main),
        "吞吐按总词元数除以总秒数。峰值为两张卡中更高的最大已分配显存，包含预存验证数据和比较时的状态副本。下面每行是候选相对参照的变化。字节列包含词元消息和头部载荷。按完整训练种子配对枚举 6⁶ 个有放回的重采样序列，报告 95% 分位区间。每任务首行为预设主要比较，研究门槛是区间下端超过 5%。其他行为归因对照。三个卡组在同一台机器上并行，种子区间未覆盖跨机器不确定性。",
        table(["任务","候选","参照","吞吐 Δ%","95%","更快","字节 Δ%"],details)])
    if brief:
        out.append("分块与整段的有限精度差异、训练质量和逐种子数据详见[分卡训练报告](stream_training.md)。")
        return out
    out.extend(["### 精度与连续训练",
        "同一起点的六种方案必须采到同一回答。固定切分列要求两个整段方案一致，且所选分块的延迟执行和两种流水执行一致。中间三列对比整段学生算与流水教师算。全状态包含回答、师生隐状态、训练 KL、隐层梯度、因子与主干梯度、权重和优化器。末列比较分别从头完成 100 步的两种流水执行。每个位置只参与一次损失，仍可能因内核矩阵形状和浮点规约顺序而变化。",
        table(["任务","回答相同","固定切分","教师相同","主干相同","全状态相同","独立流水相同"],verify),
        "下表固定配对起点，比较流水教师算与整段学生算的最大相对 L2 误差。主干只包含可训练的查询和值投影因子。每个字段分别取最坏步。",
        table(["任务","教师隐状态","隐层梯度","A 梯度","B 梯度","主干梯度"],diagnostic),
        f"连续训练用每任务 6 个种子，每个种子 3 条独立的 100 步轨迹，合计 {d['steps']:,} 步。除已留存的更新外另有 {d['calls']-d['steps']:,} 次配对复跑，共 {d['calls']:,} 次训练调用。评估时固定每个种子的初始学生对 128 个验证提示生成的前缀，统一用整段教师状态计算全词表 KL。下表为种子均值。此处没有测量解题正确率。",
        table(["任务","方案","初始 KL","24 步","100 步"],scores),
        "### 适用范围与资料",
        "[Streaming On-Policy Distillation](https://arxiv.org/abs/2611.22298) 已研究分段交付监督、覆盖率和策略滞后。此处只检查同一版本的整批更新、前缀 KV 复用、排程以及训练输出头时的计算位置。没有验证多机部署、动态批合并、异步教师、全参数训练或相对两卡副本式训练的优势。该实验在已完成冻结头方向部分训练后提出，使用新种子和相同的题库。",
        "复核时发现延迟对照要同时推迟提示消息，在校准前修正并做了发送顺序测试。见[固定方案](stream/protocol.json)、[修正记录](stream/prompt_correction.json)、[校准结果](stream/design.json)、[逐种子表](stream/seeds.csv)、[汇总](stream/summary.json)、[小模型前缀检查](stream/cpu_prefix.json)、[排程检查](stream/cpu_plan.json)和[混合精度包检查](stream/cpu_packet.json)。原始每步记录在 stream/run_*.json。"])
    return out
