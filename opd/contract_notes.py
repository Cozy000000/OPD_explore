"""Ablate the base contraction and follow changed gradients through independent fits."""
from . import contract_plan as p
from .stream_results import NAMES

LABELS=dict(full_local="FP32 学生",full_dual="FP32 分工",one_local="单项学生",one_dual="单项分工",
            two_local="补偿学生",two_dual="补偿分工")


def short(d,table,ci):
    if not d:
        return []
    rows=[]
    for k,g in d["tasks"].items():
        a=g["paired"]
        for m,name in (("full","FP32"),("two","补偿"),("one","单项")):
            b=a["contrasts"][m+"_dual-vs-"+m+"_local"]
            c=a["metrics"]
            local=c[m+"_local"]["tps"]
            rows.append([NAMES[k],name,f"{local:,.1f}",f"{c[m+'_dual']['tps']:,.1f}",
                    f"{b['gain_pct']:+.2f}",ci(b["ci95_pct"]),f"{a['equal'][m]}/288"])
    return ["## 更快的单卡投影会怎样改变分工收益",
        "对冻结基座权重所乘的 logit 梯度分别采用 FP32、两项 BF16 补偿或单项 BF16。其余计算相同。"
        "表中按同一种精度，比较双卡分工与学生独算的整步 token/s。最后一列检查同一起点重跑一次后全部训练状态是否一致。",
        table(["任务","计算","学生算","分工","增幅 %","95%","相同更新"],rows),
        "不同精度间的隐梯度舍入会改变主干更新。另做 72 次独立的 100 步训练并评测 84,348 个回答，详见[精度、速度与终点评测](contraction_training.md)。"]


def article(d):
    from .next_report import mdtable as table,ci
    speed,error,endpoints,ab,contrasts=[],[],[],[],[]
    for k,g in d["tasks"].items():
        a=g["paired"]
        b=g["fits"]
        for m in p.MODES:
            z=a["metrics"][m]
            speed.append([NAMES[k],LABELS[m],f"{z['tokens']:,}",f"{z['tps']:,.2f}",f"{z['mean_ms']:.2f}",
                       f"{z['peak_mib']/1024:.2f}",f"{z['matches']}/288"])
        for mode in ("two","one"):
            z=a["numerics"][mode]
            error.append([NAMES[k],"补偿" if mode=="two" else "单项",f"{100*z['different']/z['elements']:.4f}",
                       *[f"{z[f]['median']:.3g} / {z[f]['max']:.3g}" for f in ("hidden","body","step")],
                       f"{z['body']['min_cos']:.8f}"])
        for ref,other in p.CONTRASTS:
            z=a["contrasts"][other+"-vs-"+ref]
            contrasts.append([NAMES[k],LABELS[other],LABELS[ref],f"{z['delta_ms']:+.3f}",f"{z['gain_pct']:+.2f}",
                        ci(z["ci95_pct"]),f"{z['sign']['holm']:.5f}" if "sign" in z else "—"])
        for mode in p.FITS:
            z=b["means"][mode]
            endpoints.append([NAMES[k],LABELS[mode],f"{z['pooled_tps']:,.2f}",f"{z['initial_kl']:.5f}",
                         f"{z['fixed']:.5f}",f"{z['initial_nll']:.5f}",f"{z['nll']:.5f}",f"{100*z['accuracy']:.2f}",
                         f"{100*z['accuracy256']:.2f}",f"{100*z['accuracy512']:.2f}"])
            if mode!=p.FITS[0]:
                for key,label in (("fixed","固定 KL"),("nll","标签 NLL"),("accuracy","准确率 pp")):
                    item=b["comparisons"][mode][key]
                    mult,digits=(100,2) if key=="accuracy" else (1,5)
                    ab.append([NAMES[k],LABELS[mode],label,f"{mult*item['delta']:+.{digits}f}",
                           ci(item["ci95"],mult,digits),f"{item['sign']['holm']:.5f}"])
    matches="，".join(f"{NAMES[k]} 为 {g['paired']['equal']['common_head']}/288" for k,g in d["tasks"].items())
    return "\n\n".join(["# 更快的投影基线与训练数值敏感性",
        "分工收益会随单卡算法改变。为避免只同较慢的 FP32 隐梯度实现比较，在相同投影、目标和释放计划下改变一项矩阵乘法。"
        "不把常见的高低位分解单独作为创新。先复跑相同起点，再做彼此独立的训练。",
        *short(d,table,ci),
        "## 只改变一项",
        "令 Z 为学生输出，G 为逐行 KL 对 Z 的梯度，学生输出头 W = W₀ + BA。W₀ 已经是 BF16，A、B 是 FP32。"
        "隐梯度等于 GW₀ + (GB)A。只替换第一项。FP32 组在乘法前将 W₀ 精确转为 FP32。单项组将 G 取整为 BF16 得到 U，计算 UW₀。"
        "补偿组再将 G − U 取整为 BF16 得到 R，计算 UW₀ + RW₀。两个低精度方案的 GEMM 输出为 FP32。"
        "所有方法交给主干的梯度最后都转为 BF16。logits、损失、其余因子项和两个头梯度的计算顺序保持不变。"
        "为隔离计算差异，所有组都保留 FP32 基座副本。",
        "## 从同一状态重新生成并更新",
        "教师 8B、学生 0.6B，训练输出头 A、B 和主干 Q、V 的秩 8 因子。两项任务各 12 个新种子，每个种子取 24 个连续更新起点。每个起点重复六种计算，"
        "恢复参数、优化器和随机流。每步 16 条回答，上限 256，按此前各任务既定计划提前启动教师，投影块 1,024 行。"
        "只有 FP32 分工路径进入下个起点。学生算只维护学生一份头，分工路径还同步更新两端的头。",
        table(["任务","路径","总位置","token/s","均步 ms","峰值 GiB","与 FP32 学生相同"],speed),
        "墙钟包含生成、学生与教师前向、输出头、传输、反传与更新。取每次同步后两端时间的较大值。"
        "不计预热、状态恢复、校验、存储和评测。显存取所有步两端 PyTorch 最大分配值。"
        "判定相同要求回答、两个隐状态、KL、交给主干的梯度、主干及输出头的参数、梯度和 AdamW 状态全部逐步一致。"
        f"六种方法在同一起点上教师隐状态、KL 和输出头更新都一致的起点数，{matches}。",
        table(["任务","方案","参照","步时 Δms","吞吐 Δ%","95%","校正 p"],contrasts),
        "增幅为总有效 token 数除以总秒数的相对变化。按设备对分层重抽种子 20,000 次。每任务前六项共 12 项预设比较按种子作双侧精确符号检验，并用 Holm 校正。末两项仅描述。",
        "## 单步误差怎样传给优化器",
        table(["任务","方法","隐梯度不同 %","隐梯度","主干梯度","参数增量","最小主干余弦"],error),
        "比较相同学生计算端。以 FP32 路径最终交付的 BF16 隐梯度为参照，先统计元素不同的比例。"
        "中间三列依次报告相对 L2 误差的中位数与最大值。主干包括 Q、V LoRA，参数增量是一步 AdamW 后减去同一起点。"
        "这些指标描述不同算术实现之间的差异，未计算精确实数误差界。",
        "## 另外 72 次 100 步训练",
        "另取每项任务 12 个种子，每种子三次从相同起点独立训练。问题和抽样种子相同，轨迹随各模型自身更新演化。"
        "验证 KL 在各种子初始学生生成的 128 条固定轨迹上算全词表反向 KL。标签 NLL 在留出的 128 道问题所配原始答案上计算，不加 EOS。"
        "测试题用贪心生成到 512，另保留 256 位置时的答案。GSM8K 主指标取 1,319 题、上限 256，按标记数字或最后数字打分。"
        "MATH 整数主指标取 1,024 题、上限 512，按方框整数打分。准确率各列单位为百分比。",
        table(["任务","路径","训练 token/s","初始 KL","最终 KL","初始 NLL","最终 NLL","主准确率","256","512"],endpoints),
        table(["任务","相对 FP32 学生","指标","差值","95%","校正 p"],ab),
        "每项结果为候选减 FP32 学生基线。KL、NLL 越低越好。准确率差用百分点，另按种子和题目做 10,000 次交叉重抽，"
        "其余区间按设备对分层重抽种子 20,000 次。终点共 12 个种子级双侧符号检验，单独做 Holm 校正。"
        "题库反复使用，置信区间包含零不能证明等效。闭环比较同时改变分工与算术，单步分解见上方配对测试。",
        "可复核[固定方案](contraction/protocol.json)、[汇总](contraction/summary.json)、[配对计时](contraction/calls.csv)、"
        "[数值误差](contraction/errors.csv)、[计时种子](contraction/seeds.csv)和[独立训练](contraction/fits.csv)。"])+"\n"
