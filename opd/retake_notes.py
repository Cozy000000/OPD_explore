"""Read out planned outcomes on fresh training seeds, separate from exploratory comparisons."""
from . import retake_plan as p
from .accum_notes import table,TASKS,fmt
from .analysis import read

NAMES={"independent":"独立","stratified":"分层","full":"完整","cap836":"上限 836"}
LABEL={"maximum":"最大步时 (s)","p95":"P95 (s)","tps":"位置/秒"}


def conclusions(d):
    lines=[]
    for key,name in TASKS:
        z=d["tasks"][key]["comparisons"]["stratified-vs-independent"]
        diff=100*z["accuracy"]["delta"]
        verdict="达到预设判据" if z["accuracy"]["confirmed"] else "未达到预设判据"
        lines.append(f"{name} 分层减独立的准确率差为 {diff:+.2f} 个百分点，"
                     f"交叉区间 {fmt(z['accuracy'],100.,2)}，{verdict}。"
                     f"P95 步时差为 {z['p95']['delta']:+.3f} 秒。")
    return " ".join(lines)


def short(d,tab):
    if not d:
        return []
    rows=[]
    for task,label in TASKS:
        t=d["tasks"][task]
        for a,b,key in p.QUALITY:
            x=t["comparisons"][f"{b}-vs-{a}"][key]
            rows.append([label,NAMES[a],f"{100*t['means'][a][key]:.2f}",f"{100*x['mean']:.2f}",
                         f"{100*x['delta']:+.2f}",fmt(x,100.,2),f"{x['sign']['higher']}/12",
                         f"{x['sign']['holm']:.5f}","是" if x["confirmed"] else "否"])
    return ["## 梯度累积的准确率信号能否复现",
        "首次 48 次训练中，GSM8K 的次要指标出现 +0.71 个百分点的差异。随后预先写下判据，重用题目并更换全部训练种子，另做 96 次独立训练。每组 100 步，每步四个微批。完整组按通常方法生成到 EOS 或 256，所有方法均在已生成的位置使用全词表反向 KL。差值为分层减对照，单位为百分点。",
        tab(["任务","对照","对照 %","分层 %","差值","95%","胜出","校正 p","通过"],rows),
        "每个任务 12 个新种子。四个主比较用双侧配对符号检验并做 Holm 校正。确认提升需要均值为正、校正 p ≤ 0.05 且种子和题目的配对交叉 95% 区间下限大于零。未通过也不能推出等效。",
        conclusions(d),
        "[复验与计时](replication_training.md) · [预先固定的方案](replication/protocol.json) · [种子表](replication/seeds.csv) · [逐步计时](replication/updates.csv)"]


def article(d):
    rows=[]
    scores=[]
    clocks=[]
    old=read("next/accum_train/summary.json")
    for key,name in TASKS:
        t=d["tasks"][key]
        for arm in p.ARMS:
            z=t["means"][arm]
            rows.append([name,NAMES[arm],f"{z['mean_plan']:.1f}",f"{z['mean_tokens']:.0f}",
                         f"{z['mean']:.3f}",f"{z['p95']:.3f}",f"{z['maximum']:.3f}",
                         f"{100*z['cv']:.2f}",f"{z['tps']:.1f}"])
            scores.append([name,NAMES[arm],f"{100*z['accuracy256']:.2f}",f"{100*z['accuracy512']:.2f}",
                f"{100*z['strict']:.2f}",f"{z['fixed']:.4f}",f"{z['fresh']:.4f}",
                f"{z['tail']:.4f}",f"{z['nll']:.4f}"])
        for a,b,m in p.PERF:
            x=t["comparisons"][f"{b}-vs-{a}"][m]
            scale=100*x["delta"]/t["means"][a][m]
            k=1 if m=="tps" else 3
            clocks.append([name,NAMES[b]+" − "+NAMES[a],LABEL[m],f"{x['delta']:+.{k}f}",
                fmt(x,k=k),f"{scale:+.2f}",str(x["sign"]["higher" if m=="tps" else "lower"]),
                f"{x['sign']['holm']:.5f}"])
    source=old["tasks"]["gsm"]["contrast"]["accuracy"]
    items=["# 四微批 OPD 复验记录",*short(d,table)[:-1],"## 发现阶段与复验阶段",
        f"发现阶段 GSM8K 观察到 {100*source['delta']:+.2f} 个百分点，交叉区间 {fmt(source,100.,2)}。"
        "只把这次探索用于提出假设，复验的推断未合并旧结果。主指标是 GSM8K 前 256 个 token 的数值正确率和本地 MATH 整数子集 512 个 token 内的方框答案正确率。每题使用同一模型的贪心解码。"
        f"共做 {d['answers']:,} 次解码，包含重用的题目，不能视为同等数量的独立观测。"
        "交叉区间来自 10,000 次种子与题目分别重抽，两方法始终按种子和题目配对。符号检验忽略平局，胜出列的分母保留全部种子。区间是逐项区间。",
        "## 训练设计",
        "教师 Qwen3-8B，学生 Qwen3-0.6B，冻结词表头与嵌入。学生 Q、V 上训练 rank-8 LoRA。每张卡处理 16 个回答。两个进程共享微批终点。先在每个微批上按全局目标归一化，再把四个微批的梯度等权平均，执行一次 AdamW。每步共 128 个新采样回答。相同种子的四条训练路径共享初始权重、问题序列和采样随机数，学生演化后各自重新生成。三个双卡组同时运行，组内各方法在四个次序位置各出现一次。",
        "前三种方法的单个终点分布和位置权重规则一致。独立组的四个终点相互独立，分层组打乱四个等宽概率区间内的独立均匀数。上限 836 组保持两两独立，使计划轮数的总和至多为 836。该约束保持固定分支梯度累积的前两阶矩。完整组使用真实回答上的普通均匀位置权重。"
        "先比较每种终点各一次的梯度累积与分别归约四个梯度再平均，再用四个完整回答微批重做检查。"
        f"最大相对 L2 误差为 {max(t['max_error'] for t in d['tasks'].values()):.3g}。",
        "## 训练工作量与耗时",
        table(["任务","策略","计划轮数","实际位置","平均秒","P95 秒","最大秒","CV %","位置/秒"],rows),
        "全部数字先在一次训练内计算、再跨种子平均。同步取两卡较大墙钟时间，计入四次生成、师生前向、全词表损失、反传、梯度通信与优化器。数据准备、清空梯度、校验和日志在外。P95 是 100 次步时中的第 95 小值。最大值只针对本次样本。位置/秒取各训练实测位置总数除以总秒数，再求平均。相同步数允许总时间与监督位置数不同。",
        table(["任务","比较","指标","差值","95%","相对 %","有利 / 12","校正 p"],clocks),
        "八个预设计时对比单独进行双侧符号检验和 Holm 校正。区间按双卡组分层对配对种子重抽 20,000 次。相对差以对照均值为分母。有利指步时更小或吞吐量更高。吞吐量按实际监督位置统计。",
        "## 其他评测",
        table(["任务","策略","256 %","512 %","严格 %","固定 KL","新 KL","尾部 KL","NLL"],scores),
        "严格正确还要求在主指标的解码上限内结束。固定和新 KL 分别来自初始学生与训练后学生的验证前缀，尾部为固定前缀第 161 位及以后。NLL 计算参考回答。除上面明确列出的两组假设外，其余量作描述性报告。相同测试题、同一服务器与短程训练限制外推。复验试验本身没有检验跨任务泛化或等时质量。",
        "[发现阶段](accum_training.md) · [计划上限与同状态对照](cap_training.md) · [复验方案](replication/protocol.json) · [逐次训练](replication/seeds.csv) · [逐步计时](replication/updates.csv) · [汇总](replication/summary.json)"]
    return "\n\n".join(items)+"\n"
