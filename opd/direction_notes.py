"""Readers should be able to tell the goal of each KL experiment from its table."""
from . import direction_plan as p


TASK={"gsm":"GSM8K","math":"MATH 整数"}
ARMS={"reverse":"反向","forward":"正向","mixed":"各半"}
LINK={"hidden":"传教师状态","roundtrip":"教师算，返回梯度",
      "moment32":"传 FP32 期望","moment16":"传 BF16 期望"}


def ci(row,scale=1,prec=5):
    a,b=row["ci95"]
    return f"[{a*scale:+.{prec}f}, {b*scale:+.{prec}f}]"


def principal(d,table):
    rows=[]
    for task,x in d["tasks"].items():
        for m in ("mixed","forward"):
            n,a=[x["primary"][m+"_"+k] for k in ("nll","accuracy")]
            rows.append([TASK[task],ARMS[m],f"{n['delta']:+.5f}",ci(n),f"{n['sign']['holm']:.5f}",
                f"{100*a['delta']:+.2f}",ci(a,100,2),f"{a['sign']['holm']:.5f}"])
    return table(["任务","目标","Δ NLL","95%","NLL 校正 p","Δ 正确 pp","95% pp","正确校正 p"],rows)


def short(d,table):
    if not d:
        return []
    lines=["## 改变 KL 方向后，教师拟合与解题效果怎样变化",
       "前面的主实验都使用反向 KL。观察到等时训练中固定前缀 KL 与参考答案 NLL 方向相反后，用新种子做了单独的目标对照。"
       f"追加 {d['fits']} 次独立训练，合计 {d['training_steps']:,} 步。每次 200 步，每步两张卡共生成 32 条回答，保存全部位置。"
       "下表均以纯反向 KL 为参照。NLL 在 128 道验证题的原始标签上计算，越低越好。正确率用留出题，越高越好。两任务、两个比较、两种指标的八项符号检验一起做 Holm 校正。",
       principal(d,table)]
    for task,x in d["tasks"].items():
        z=x["comparisons"]["forward"]
        lines.append(f"{TASK[task]} 的纯正向方案相对纯反向，初始学生固定前缀上的反向 KL 变化为 {z['fixed_reverse']['delta']:+.5f}，"
            f"正向 KL 变化为 {z['fixed_forward']['delta']:+.5f}。参考文本前缀上的正向 KL 变化为 {z['gold_forward']['delta']:+.5f}，"
            f"参考标签相对教师分布的交叉熵差项变化为 {z['gold_residual']['delta']:+.5f}，后两个变化相加得到参考 NLL 变化。")
    lines.append("这个干预改了优化目标，不能计入反向 KL 的无损提速。两类问题与前面实验复用，解码长度、计分和独立链路测量见[KL 方向补充实验](kl_experiments.md)。")
    return lines


def article(d):
    from .next_report import mdtable as table
    out=["# 改变 KL 方向的代价、教师拟合与解题表现",
        "GSM8K 的完整反向 KL 在等时实验中多训练了约 29 步。12 个种子的固定前缀 KL 全部下降，原始参考文本 NLL 却全部上升。为研究这两个指标为何会分开，固定步数，改动蒸馏散度。"
        "这是事后提出的问题。实验方案在本组链路测量和训练开始前单独保存。主实验继续保留原始反向 KL。",
        "记学生、教师分布为 p、q。每位置损失为 α KL(p‖q) + (1−α) KL(q‖p)，三组的 α 分别取 1、0.5、0。"
        "三组均从当前学生独立采样，并把前缀视为固定输入。对学生 logits 的梯度为 α p(D−EₚD) + (1−α)(p−q)，其中 D 是学生与教师的 logits 差。"
        "已有 [GKD](https://arxiv.org/abs/2306.13649) 和 [ARKD](https://arxiv.org/abs/2606.29869) 研究蒸馏方向，"
        "[Strauss 等](https://arxiv.org/abs/2611.23397) 分析了 OPD 目标与学习顺序。这里比较固定算力设置下的训练指标，并单独测量正向 KL 的教师消息。",
        "## 训练和测试",
        "Qwen3-8B 和 Qwen3-0.6B 的基础参数、输入嵌入和输出头冻结。学生只训练 Q、V 的秩 8 LoRA，AdamW 学习率为 1e−5。"
        "每次训练用两张 A800，每张卡上有一套模型并生成 16 条回答，采样温度为 1，到 EOS 或 256 终止。按全批有效回答位置取均值。"
        "所有方法使用同一个计算两种 KL 的内核以及相同的完整解码器。每个匹配三元组的初始化、题序、采样随机数种子相同。"
        "第一步的回答逐项核对，更新后各学生重新采样自己的轨迹。每任务 12 个种子，六种运行先后各出现两次。参考文本、标签和判分不参与参数更新。",
        "两任务各在 128 道留出验证题上检查模型，固定前缀取各自种子的初始学生样本，新前缀由当前学生生成。"
        f"另生成 {d['answers']:,} 条完整贪心测试回答，每条只生成一次，最多 512 个词元，分别在前 256 和全部位置判分。"
        "GSM8K 的主判分用前 256 个词元，在 1,319 道本地测试题上提取井号标记后的数字，否则取最后一个数字。MATH 的主判分用 512 个词元，在本地留出的 1,024 道整数题上提取最后一个整数框。该划分不能作为官方 MATH 测试集。",
        "## 预先指定的八个比较",
        "纯反向为参照，下表是候选减参照。NLL 按所有答案 token 平均，单位为 nat，越小越好。正确率以百分点计，越大越好。"
        "NLL 区间取 20,000 次成对种子重采样，正确率区间同时对种子和题目成对重采样 10,000 次。"
        "对 12 个种子的差值做双侧符号检验，零差值剔除，八项一起做 Holm 校正。校正只针对本补充实验。种子检验和双向重采样区间的变异来源不同。",
        principal(d,table)]
    end=[]
    fit=[]
    decomp=[]
    count=[]
    for task,x in d["tasks"].items():
        for m,y in x["means"].items():
            end.append([TASK[task],ARMS[m],f"{y['nll']:.4f}",f"{100*y['accuracy256']:.2f}",
                    f"{100*y['accuracy512']:.2f}",f"{100*y['strict']:.2f}",f"{y['length']:.1f}",
                    f"{y['seconds']:.1f}",f"{y['pooled_tps']:,.0f}"])
            fit.append([TASK[task],ARMS[m]]+[f"{y[k]:.5f}" for k in
                   ("fixed_reverse","fixed_forward","fresh_reverse","fresh_forward","gold_reverse","gold_forward")])
            if m!="reverse":
                z=x["comparisons"][m]
                decomp.append([TASK[task],ARMS[m]]+[f"{z[k]['delta']:+.5f}" for k in
                  ("nll","gold_forward","gold_residual","gold_student_entropy","fixed_student_entropy")])
                a,n=[x["primary"][m+"_"+q] for q in ("accuracy","nll")]
                count.append([TASK[task],ARMS[m],n["sign"]["lower"],a["sign"]["higher"],a["sign"]["ties"],*a["switches"]])
    out.extend(["## 200 步后的绝对值",
        table(["任务","目标","参考 NLL","256 %","512 %","主判且 EOS %","平均长度","秒","词元/秒"],end),
        "平均长度来自上限 512 的测试回答。训练秒数是每步两卡耗时最大值之和的种子平均，排除验证和哈希。吞吐按总有效词元数除以总训练时间。"
        "目标改变会影响生成长度与监督位置总数，不能用这个表估算传输内核加速。",
        table(["任务","目标","NLL 降低种子","正确率提高种子","正确率持平种子","错转对","对转错"],count),
        "两个转移数按匹配种子和题目累加，复用同一道题的结果相关。",
        "## 前缀来源与方向",
        table(["任务","目标","固定反向","固定正向","新反向","新正向","参考反向","参考正向"],fit),
        "固定、参考均在同一前缀上比较。新前缀会随策略改变，两个量一起变化。上表每个模型都用完整词表独立重算两个方向的 KL。",
        "## 参考 NLL 差值来自哪里",
        "在相同标签历史和下一词 y 上，−log p(y) = H(q) + KL(q‖p) + R，"
        "其中 R = −log p(y) − E_q[−log p]。固定教师和固定输入使 H(q) 在差值中抵消，所以 ΔNLL = Δ正向 KL + ΔR。"
        "R 可以为负，这是标签与教师按分布取期望时的交叉熵差异。分解是算术恒等式，不能单凭它判断因果机制。",
        table(["任务","目标","Δ NLL","Δ 正向 KL","Δ R","Δ 参考前缀熵","Δ 固定前缀熵"],decomp),
        "最后两列为学生分布熵的变化。逐模型 0、100、200 步数据见[检查点表](directions/checkpoints.csv)。"])
    link=d["link"]
    out.extend(["## 单独的双卡正向 KL 通信实测",
        "[Chang 的 KL Cache Trick](https://jonathanc.net/blog/kl-cache-trick) 已给出冻结头的期望缓存。以上训练使用数据并行。下面固定真实隐状态，单独测量两卡头部计算与传输，所有路线只以正向 KL 为目标。"
        "线性学生头 W 和隐藏状态 h 给出梯度 Wᵀ(p−q)。教师可以发送每个位置的 Wᵀq，并额外发送一个全批熵和。"
        "学生同时计算 Wᵀp 和 log Zₛ。批损失之和等于各位置 log Zₛ 减去 h 与 Wᵀq 的内积再减去总熵。"
        "教师计算无需接收学生隐状态。两端分别把概率拆成两份 BF16 做矩阵乘法，并在 FP32 中相加。",
        f"每任务三组卡各一个独立采样种子，四种位置数和四种路线，每条件 2 次预热、12 次平衡轮换，共 {d['exchanges']:,} 次计时。"
        "先在每个任务与卡组中取 12 次中位数，再列六个中位数的中位数。相对耗时先逐组比再取中位数，负值更快。"
        "载荷只算应用消息。误差比较最终送入主干的 BF16 隐层梯度与独立 FP32 自动微分，列六个条件的最坏值。",
        table(["位置","协议","MiB","载荷 Δ%","ms","耗时 Δ%","KL 绝对误差","梯度相对 L2"],[
             [x["n"],LINK[x["method"]],f"{x['mib']:.3f}",f"{x['change']:+.2f}",f"{x['median_ms']:.3f}",
              f"{x['time_change']:+.2f}",f"{x['worst_loss']:.3g}",f"{x['worst_gradient']:.3g}"]
             for x in link["table"]]),
        f"训练前，双向 KL 融合内核在 {len(link['checks'])} 个条件下相对独立 FP32 自动微分的最大逐词损失误差为 {link['max_error']:.3g}，"
        f"最大隐层梯度相对 L2 为 {link['max_rel']:.3g}。纯反向时，与此前单方向内核的最大梯度相对差为 {link['old_rel']:.3g}。"
        "这组实测对末端精度敏感，实数公式不直接给出 BF16 的最小载荷。",
        "## 复核材料",
        "[方向定理与证明](kl_orientation.md) · [固定方案](directions/protocol.json) · [CPU 算术对照](directions/cpu.json) · "
        "[按种子汇总](directions/rows.csv) · [按卡组和任务的通信](directions/link.csv) · [完整汇总](directions/summary.json)。"
        "原始训练记录在 directions/train，逐题判分在 directions/score。没有混用训练步数和测试答案数。"])
    return "\n\n".join(out)+"\n"
