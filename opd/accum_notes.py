"""Results of stratifying four stopping draws at one optimizer boundary."""


TASKS=(("gsm","GSM8K"),("math","MATH 整数"))


def table(headers,rows):
    return "\n".join("| "+" | ".join(r)+" |" for r in [headers,["---"]*len(headers),*rows])


def fmt(panel,scale=1.,k=3):
    return "["+", ".join(f"{scale*x:+.{k}f}" for x in panel["ci95"])+"]"


def short(result,tab):
    if not result:
        return []
    rows=[]
    for key,task in TASKS:
        x=result["tasks"][key]
        a,b=[x["means"][k] for k in ("independent","stratified")]
        for name,label,scale in (("cv","变异系数 %",100.),("p95","P95 秒",1.)):
            z=x["contrast"][name]
            rows.append([task,label,f"{scale*a[name]:.3f}",f"{scale*b[name]:.3f}",
                         f"{scale*z['delta']:+.3f}",fmt(z,scale),f"{z['sign']['lower']}/12",
                         f"{z['sign']['holm']:.5f}"])
    out=["## 每四个微批更新一次的实测结果",
         "在上述条件梯度实验之后，另取 24 个新种子做 48 次训练。每个种子分别跑独立抽样和分层抽样。每次更新四个微批，每个微批有 32 条当前学生的新回答。两组都使用四终点投影，均在同一台机器的双卡组上训练 100 步。下表按次计算变异系数和第 95 个顺序统计量，再跨种子平均。差值取分层减独立，变异系数差用百分点。四项双侧符号检验统一做 Holm 校正。",
         tab(["任务","步时指标","独立","分层","差值","95%","下降","校正 p"],rows)]
    for key,task in TASKS:
        x=result["tasks"][key]["contrast"]
        out.append(f"**{task}** 的平均步时变化为 {x['mean']['delta']:+.3f} 秒，95% 区间 {fmt(x['mean'])}。"
                   f"答题准确率变化为 {100*x['accuracy']['delta']:+.2f} 个百分点，95% 区间 {fmt(x['accuracy'],100.,2)}。")
    return out+["训练步时波动、平均速度和答题质量应分别判断。未测多机同步等待。[完整实验](accum_training.md) · [预先写入的方案](accum_train/protocol.json) · [逐次训练](accum_train/seeds.csv) · [逐步计时](accum_train/updates.csv)"]


def article(result):
    items=["# 把分层终点用于真实的 OPD 梯度累积",
           "在四微批梯度积分结果出来后锁定方案。复用题库和模型，使用新初始化和抽样种子。除终点相关性外，两条训练路径使用相同配置。所有结果都属于同一台六卡 A800 服务器上的探索。"]
    items.extend(short(result,table)[:-1])
    items+=["## 控制条件",
        "微批内从训练集无放回随机抽取 32 个问题，微批之间独立重抽。同一优化器步内保持学生参数不变。每个微批沿用随机终点的非负校正，单独按该微批的全局目标归一化，然后四个微批等权平均。每张卡在 FP32 累积本地梯度，将其除以四，再跨两卡求和并执行一次 AdamW。四批相连后按总 token 数重新归一化会得到不同的目标。",
        "每个种子的两个实验共享初值、问题、采样随机流、分层内余数和排列。独立组使用四个打乱的均匀数，分层组在打乱前分别映射到四个等宽区间。模型开始分化后，回答按各自当前学生重新生成。2 张卡在同一微批上共享终点。三组双卡同时运行，各组内两种先后次序各用两次。",
        f"启动时用四种终点各一次做对照，比较四次分别跨卡汇总的梯度均值与一次跨卡汇总的累积梯度。最大相对 L2 误差为 {max(x['max_error'] for x in result['tasks'].values()):.3g}。每步核验两个副本的 LoRA 参数、梯度和 Adam 状态摘要，每个微批核验非负权重和总权重。",
        "每步先同步，再计入四次生成、师生前向、全词表损失、反传、梯度归一化与通信、优化器更新。取两卡同步结束的较大墙钟时间。数据准备、清空梯度、验证、摘要计算和日志在计时之外。预热后保留全部 100 步。没有以计划轮数代替耗时。",
        "## 计划、有效工作量与速度"]
    timing=[]
    quality=[]
    diffs=[]
    for key,name in TASKS:
        x=result["tasks"][key]
        for arm,lab in (("independent","独立"),("stratified","分层")):
            y=x["means"][arm]
            timing.append([name,lab,f"{y['mean_plan']:.2f}",f"{y['sd_plan']:.2f}",
              f"{100*y['omitted']:.1f}",f"{y['mean_max_length']:.1f}",f"{y['mean_tokens']:.0f}",
              f"{y['mean']:.3f}",f"{y['sd']:.3f}",f"{y['tps']:.0f}"])
            quality.append([name,lab,f"{y['fixed']:.5f}",f"{y['fresh']:.5f}",f"{y['nll']:.5f}",
                            f"{100*y['accuracy256']:.2f}",f"{100*y['accuracy512']:.2f}"])
        for k,label,scale in (("tps","位置/秒",1.),("fixed","固定 KL",1.),("fresh","新生成 KL",1.),
                               ("nll","参考 NLL",1.),("accuracy","准确率百分点",100.)):
            z=x["contrast"][k]
            n=1 if k=="tps" else 2 if k=="accuracy" else 5
            diffs.append([name,label,f"{scale*z['delta']:+.{n}f}",fmt(z,scale,n)])
    items.extend([table(["任务","抽样","计划均值","计划 SD","未分到 256 的步 %","最长长度之和","位置/步","均值秒","SD 秒","位置/秒"],timing),
        "每次训练先在步内累积，再按步计算均值和样本标准差，最后跨种子平均。最长长度之和是四个微批中各自最长回答的已见长度相加。自然 EOS 会改变这项统计。",
        "## 训练终点的质量",
        table(["任务","抽样","固定 KL","新生成 KL","参考 NLL","256 准确率 %","512 准确率 %"],quality),
        "每次训练结束后，另用 128 道验证题，分别在初始学生的固定前缀和最终学生新生成的前缀上计算完整反向 KL。参考 NLL 是原始答案的逐 token 平均负对数似然。独立测试中用最终学生贪心生成，GSM8K 取 1,319 题的前 256 个 token，MATH 本地整数子集取 1,024 题的前 512 个 token。两种长度从同一次生成读取。",
        table(["任务","分层减独立","差值","95% 区间"],diffs),
        f"共 {result['updates']:,} 个优化器步，{result['micro']:,} 个训练微批和 {result['answers']:,} 条测试回答。配对重采样以种子为单位，共 20,000 次。准确率对种子和问题交叉重采样 10,000 次。均值和质量读数是次要描述，区间跨零不能证明等价。单机步时波动无法直接推算多机同步收益。",
        "[实验方案](accum_train/protocol.json) · [逐种子数据](accum_train/seeds.csv) · [逐步数据](accum_train/updates.csv) · [完整汇总](accum_train/summary.json) · [数学推导第 20 节](proof.md)"])
    return "\n\n".join(items)+"\n"
