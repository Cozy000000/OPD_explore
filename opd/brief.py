"""A reader-facing decision memo assembled only from complete, paired experiments."""
from .direct_trial import headline
from . import deployment_report,long_math_report,shrink_report,atomic_report,accum_notes,cap_notes,retake_notes,dual_notes,target_notes,width_notes,replica_notes,contract_notes


TASKS=(("gsm","GSM8K"),("math","MATH 整数"))


def transfer(d,table,ci):
    rows=[]
    for key,name in (*TASKS,("code","MBPP+"),("large_teacher","14B 教师"),("large_student","4B 学生")):
        r=d["route"][key]
        rows.append([name,f"{r['gain']:+.2f}","缩短" if r["candidate"] else "完整",
                     f"{r['observed']:+.2f}",ci(r["observed_ci"]),f"{r['selected_with_pilot']:+.2f}"])
    scaled=[]
    for key,name in TASKS:
        g=d["rescale"][key]["groups"]
        engine=d["service"]["tasks"][key]["arms"]["vllm-l2"]["rate"]
        scaled.append([name,*[f"{g[str(k)]['gain']:+.2f}" for k in (256,512,1024)],
                   f"{engine['gain_pct']:+.2f}",ci(engine["ci95_pct"])])
    parts=["## 先检查回答长度和生成引擎",
        "每项先运行 12 次完整更新，从长度和解码耗时预测四终点投影的实际位置吞吐增幅，预计至少快 5% 才缩短生成。随后另测 48 个配对状态。末列将先导步骤并入双方总耗时和总位置。以下增幅均相对各自完整生成，单位为百分比。",
        table(["工作负载","预测","选择","候选实测","95%","所选方案含先导"],rows),
        "每个任务另取 72 个配对状态，在相同潜在响应上改变上限。再独立换用本机 vLLM，按步刷新 LoRA，每个任务 72 个状态。vLLM 列比较该引擎内的投影方案与完整生成，计入导出和加载时间。两种引擎按各自随机流采样。均为每卡 16 个请求的同步批，没有测持续补入请求。",
        table(["任务","256","512","1,024","vLLM 256","vLLM 95%"],scaled)]
    diff=sum(q["arms"]["vllm-"+m]["divergences"] for q in d["service"]["tasks"].values()
             for m in ("l2","positive"))
    parts.append(f"vLLM 首轮严格前缀检查失败。按原配置从头复跑并保留全部状态，两个短方案和各自完整基线合计 {diff:,} / 9,216 个回答对出现 token、长度或 EOS 差异。回答对复用完整基线，不能作为独立样本。外部引擎的速度结果限于同一起始模型和问题。")
    if "long" in d["ordered"]:
        x=d["ordered"]["long"]
        parts.append(f"在保持完整轨迹的组合优化上又测试了算子替换。额外 {x['pairs']} 组逐步一致的配对更新，增量为 {x['gain_pct']:+.2f}%（{ci(x['ci95_pct'])}%）。详见完整报告中的算子筛选和常驻显存开销。")
    elif "timing" in d["ordered"]:
        a=[d["ordered"]["timing"][k]["ordered_vs_compact"]["gain_pct"] for k,_ in TASKS]
        parts.append(f"在完整轨迹的组合优化上继续替换算子，GSM8K 与 MATH 整数各测 48 次，增量为 {a[0]:+.2f}%、{a[1]:+.2f}%。没有进行额外的连续百步复核。")
    return parts


def late(d,table,ci):
    x=[]
    for g in d["extension"]["groups"].values():
        a=g["segments"]["beyond"]
        x.append([dict(TASKS)[g["task"]],"初始学生" if g["source"]=="initial" else "教师",
                  f"{a['tokens']:,}",f"{a['delta']['reverse_kl']:+.5f}",
                  ci(a["ci95"]["reverse_kl"],1,5),f"{g['sign']['holm']:.5f}"])
    y=[]
    for k,label in TASKS:
        b=d["positive"]["branch"][k]
        f=d["floor_fit"]["groups"][k]["comparisons"]["posmean"]
        y.append([label,f"{b['reduction']:+.2f}",ci(b['ci']),f"{f['tail_kl']['delta']:+.5f}",
            f"{f['sign']['holm']:.5f}",f"{100*f['accuracy']['delta']:+.2f}",ci(f["accuracy"]["ci95"],100)])
    paired=d["common_prefix"]["math"]
    u,v=[paired["contrasts"][k] for k in ("initial","teacher")]
    return ["## 训练上限之外的固定历史",
        "把 96 个学生放到初始学生或教师生成的固定测试前缀上。比较四终点投影减同终点直接平均在第 257 至 512 位的反向 KL。原训练上限是 256。每种来源保留所有到达该区间的题，不根据答题结果筛选。差值描述条件预测，不能推断自主生成时的准确率。",
        table(["任务","来源","位置","Δ KL","95%","校正 p"],x),
        f"看到 MATH 的两种前缀方向相反后，事后把两侧限定在相同的 {paired['questions']} 道题、相同的 {paired['tokens']:,} 个位置。学生前缀上的差为 {u['delta']:+.6f}，教师前缀为 {v['delta']:+.6f}。两种来源生成的文字仍然不同。详见[共同位置对照](common_prefix.csv)。",
        "## 六终点的方差保证与另外 48 次训练",
        "为每个已见位置保留至少均匀权重的 4/17，可将最坏条件均方误差控制在全批位置梯度方差的 13/17 以内。这个上界可以达到。实际相对 MSE 则按完整梯度平方范数归一化，两者分母不同。",
        "前两列数值是在每任务 36 个新起点上，相对四终点投影的 LoRA 相对 MSE 降幅。后几列比较六终点保底与同终点直接平均，均为 100 步训练。后续训练复用上面每任务 12 个种子，单列为探索性结果。准确率用百分点，校正 p 值只检验固定第 161 至 256 位 KL。",
        table(["任务","MSE 降幅 %","95%","Δ 尾部 KL","校正 p","Δ 准确率","95%"],y)]


def render(d,table,ci):
    if not d["complete"]:
        raise ValueError("Wait for the common validation and held-out test sets")
    from .head_results import get as head_row
    from .stream_notes import compact as stream_compact
    from .direction_notes import short as direction_short
    from . import answer_notes,checkpoint_notes
    hp=d["head_probe"]
    headplain,headcompact=[head_row(hp,8,8192,route) for route in ("plain16","coded16")]
    h=d["hardware"]["compact_long"]
    u=d["paired"]["pairs_unit"]["unit"]
    controls=d["direct"]["pairs_unit"]
    g=d["panels"]["unit"]
    t=d["math_unit"]
    q=d["unit"]["integrals"]
    c=d["balance"]["tasks"]
    s=[c[k]["contrasts"]["l2-vs-unit"] for k in ("gsm","math")]
    r=[q[k]["comparisons"]["unit-vs-power"]["reduction"] for k in ("gsm","math")]
    nt=sum(x["trained"] for x in d["status"].values())+sum(
        d[k]["trained"] for k in ("math_transfer","math_unit"))
    nt+=sum(x["trained"] for x in d["repeat"]["status"].values())
    nt+=sum(x["trained"] for x in d["floor_fit"]["status"].values())
    nt+=sum(x["trained"] for x in d["deployment"]["status"].values())
    nt+=d["longmath"]["trained"]
    shifts=[x["difference"] for v in d["host_load"].values() for x in v["pairs"].values()]
    exact_states=sum(x["same_as_direct"] for v in d["host_load"].values() for x in v["pairs"].values())
    fixed=[]
    for key,label in (("gsm","GSM8K"),("math","MATH 整数")):
        ctl=d["repeat"]["groups"][key]["comparisons"]
        for k,method in (("unit","原校正"),("l2","最小平方和")):
            sub=ctl[k+"-vs-unitmean"]
            sign=sub["tail_sign"]
            fixed.append([label,method,f"{sub['early_kl']['delta']:+.5f}",f"{sub['tail_kl']['delta']:+.5f}",
                          f"{sign['lower']} / 12",f"{sign['holm']:.5f}",f"{100*sub['accuracy']['delta']:+.2f}"])
    rows=[]
    effects=[]
    for lab,p,a in (("GSM8K 300 s",g,g["questions"]),("MATH 整数 150 s",t["panel"],t["questions"])):
        for name,tag in (("full","完整"),("unit","四终点校正"),("unitmean","同终点平均"),
                         ("adjacent","178 / 179"),("power","幂律")):
            arm=p["arms"][name]
            y=arm["evaluations"][-1]
            x=a["arms"][name]
            rr=x["vs_full"]
            if name=="unit":
                effects.append(rr)
            rows.append([lab,tag,f"{arm['mean_steps']:.1f}",f"{arm['candidate_tps']:,.0f}",
                         f"{y['fixed_kl']['mean']:.4f}",f"{y['tail_kl']['mean']:.4f}",
                         f"{100*x['accuracy']:.2f}",
                         "—" if name=="full" else f"{100*rr['delta']:+.2f} {ci(rr['ci95'],100)}"])
    if all(v["ci95"][0]>0 for v in effects):
        msg="两个任务中四终点校正相对完整生成的主准确率区间均在零以上。需要新任务检验选择偏差和泛化。"
    elif any(v["ci95"][1]<0 for v in effects):
        msg="至少一个任务中四终点校正相对完整生成的主准确率区间完全低于零。应直接报告质量代价。"
    else:
        msg="两个任务尚未共同支持四终点校正能提高答题准确率的主张。区间覆盖零不意味着质量等效。"
    qc=d["extended"]["panels"]["unit"]["arms"]["unit"]["vs_full"]
    ds=[d["tails"][k][0] for k in ("unit","math_unit")]
    return "\n\n".join([
        "# 全词表在线蒸馏的通信和生成预算",
        f"**投稿优先考虑精确反向 KL 的通信下界与可训练输出头。** 把两端可发送的信息量、回传梯度所需精度及实际耗时分开验证。随机生成终点与当前批梯度均值的可达边界可另写一篇。工程部署中，完整轨迹解码优化已有逐步一致性证据。"
        f"每次训练使用两张 A800 80 GB，后期三组双卡并行，主配置为 Qwen3-8B 教师与 0.6B 学生，冻结输出头和嵌入，训练 Q、V 的 rank-8 LoRA。冻结头反向 KL 主实验共 {nt} 次短程训练。另有 {d['stream']['fits']} 次可训练输出头、{d['directions']['fits']} 次不同 KL 方向、{d['accum_train']['runs']} 次梯度累积、{d['replication']['runs']} 次四组独立复验、{d['contraction']['fits']} 次隐梯度计算精度对照。合计 {nt+d['stream']['fits']+d['directions']['fits']+d['accum_train']['runs']+d['replication']['runs']+d['contraction']['fits']} 次，按种子配对并复用题目。训练次数、随机种子数与逐步测速分开统计。",
        "## 已能支持的结论",
        headline(d["decoder_confirmation"],ci),
        table(["任务","原版 token/s","最终版 token/s","节省秒","再缩短 Δ%","相对原版合计 Δ%","抽样梯度误差 %"],
              [[label,f"{v['full']['base_tps']:,.0f}",f"{v['full']['candidate_tps']:,.0f}",
                f"{v['full']['saved']:.2f}",f"{v['short']['gain_pct']:+.2f}",
                f"{v['joint']['gain_pct']:+.2f}",f"{v['gradient']*100:.1f}"]
               for task,label in TASKS for v in [d["decoder_confirmation"]["tasks"][task]]]),
        "节省时间是六条完整轨迹合计。第三种方案在最终版中缩短生成并校正权重，记录后恢复状态。只有原版和最终版的完整生成逐步一致。算子替换增加的常驻量约 409 至 423 MiB，详见[筛选](order_selected.json)和[复核方案](direct_protocol.json)。",
        f"1. **第一版优化。** 相同 FlashAttention 后端上，双流、已结束序列处理和保持累加次序的低秩小矩阵实现，将吞吐从 {h['base_tps']:,.0f} 提至 {h['candidate_tps']:,.0f} token/s，"
        f"提升 {h['gain_pct']:.2f}%（95% 区间 {ci(h['ci95_pct'])}%）。三个种子各 100 步，{h['tokens']:,} 个监督位置，节省 {h['saved_seconds']:.2f} 秒。"
        "生成、KL、梯度、参数和优化器状态逐步一致。此项比较限于本机同一后端。另有 vLLM 上的随机终点对照。\n"
        f"2. **允许单步噪声。** 同一优化解码器上，预抽 132、133、192、256 四个终点之一，平均 178.205 轮。64 组配对中，比完整生成快 {u['gain_pct']:.2f}%（{ci(u['ci95_pct'])}%），"
        f"比共享幂律快 {controls['unit-vs-power']['gain_pct']:.2f}%。"
        f"与同终点直接平均的差为 {controls['unit-vs-unitmean']['gain_pct']:+.2f}%，相对有偏的 178 / 179 轮为 {controls['unit-vs-adjacent']['gain_pct']:+.2f}%。"
        f"实际抽样的一步 LoRA 梯度平均相对误差 {100*u['gradient_rel_mean']:.1f}%。两类加速不能相加。\n"
        f"3. **误差不随可见数单调变化。** 与共享幂律比，四终点方案在 GSM8K、MATH 各 18 个起点上的相对 MSE 降幅分别为 {r[0]:+.2f}% 和 {r[1]:+.2f}%。"
        f"再保持终点不动，用已见长度调整权重，在每个任务另取 24 个起点，相对原四终点权重的降幅分别为 "
        f"{s[0]['reduction']:+.2f}%（{ci(s[0]['ci95'])}%）和 {s[1]['reduction']:+.2f}%（{ci(s[1]['ci95'])}%）。正数表示误差降低。",
        *deployment_report.section(d["deployment"],table,ci,brief=True),
        f"**并行负载检查。** 用原始解码器同一批起点分别测量三组双卡单独工作与三组同时工作时的解码加速比。六个任务和卡组组合中，并发减单组的加速幅度差为 {min(shifts):+.2f} 至 {max(shifts):+.2f} 个百分点，{exact_states}/216 个起点复现主试验摘要。该检查复用相同轨迹。详见[并行负载对照](host_load_summary.json)。",
        *transfer(d,table,ci),
        *shrink_report.section(d["shrink"],table,ci,brief=True),
        *atomic_report.short(d["atomic"],table),
        *long_math_report.section(d["longmath"],table,ci,brief=True),
        "## 每个任务六个种子的等时训练",
        table(["任务","方法","步","token/s","固定 KL","尾部 KL","准确率 %","相对完整 pp [95%]"],rows),
        msg+f"GSM8K 主评测最多 256 个 token，改用 512 时，校正方案相对完整生成的差为 {100*qc['delta']:+.2f} 个百分点，区间 {ci(qc['ci95'],100)}。"
        "MATH 使用本地训练题中的整数答案留出集，按 512 个 token 内的末个答案框判分。没有使用官方 MATH 测试集。",
        f"**参考答案拟合变差。** 四终点校正前后的参考答案 NLL 在 GSM8K 从 {g['initial']['answer_nll']:.3f} 升到 {g['arms']['unit']['evaluations'][-1]['answer_nll']['mean']:.3f}，在 MATH 整数从 {t['panel']['initial']['answer_nll']:.3f} 升到 {t['panel']['arms']['unit']['evaluations'][-1]['answer_nll']['mean']:.3f}。该指标与对教师的 KL 衡量不同问题。",
        f"**速度的反例。** 等时训练中，四终点校正的实际监督吞吐相对完整生成在 GSM8K 为 {g['arms']['unit']['gain_pct']:+.2f}%，在 MATH 为 {t['panel']['arms']['unit']['gain_pct']:+.2f}%。"
        f"去掉起始十步后，完整生成中达到 256 个位置的回答占比分别为 {100*d['regimes']['unit']['full']['at_limit']:.2f}% 和 {100*d['regimes']['unitmath']['full']['at_limit']:.2f}%。"
        "当长回答很多时，减少步时也会丢掉大量监督位置。",
        f"相同终点下，校正方案相对直接平均的固定前缀尾部 KL 差为 GSM8K {ds[0]['summary']['tail']['delta']:+.5f}、"
        f"MATH {ds[1]['summary']['tail']['delta']:+.5f}。按训练种子做双侧符号检验，Holm 校正后的 p 值为 {ds[0]['sign']['holm']:.4f} 和 {ds[1]['sign']['holm']:.4f}。"
        "每个任务只有六个种子。该比较只反映 160 个位置之后的拟合。",
        "## 额外 96 次固定步数复验",
        "同一题库，各用 12 个新种子，每种方法 100 步。下表比较校正与同终点直接平均。四项尾部 KL 检验使用双侧配对符号检验并做 Holm 校正。负的 KL 差表示校正后拟合更好，准确率差用百分点。主检验只覆盖尾部拟合。",
        table(["任务","候选","Δ 前段","Δ 尾部","尾部降低","校正 p","Δ 准确率"],fixed),
        *late(d,table,ci),
        "## 使用梯度累积时的另一个选择",
        "四个微批各自归一化并等权累积，窗口内不更新模型。将四个随机终点分层抽样再打乱，计划总轮数的标准差由 102.16 降至 0.38。下表是四终点投影的条件梯度误差。每行固定同一个学生，对 12 组微批积分所有终点。理论上个别组的梯度误差可能增大。下节另做累积训练，检验实际步时和质量。",
        table(["任务","学生","MSE 降幅 %","95%","误差更低"],[
             [name,which,f"{z['reduction']:+.2f}",ci(z["ci95"]),f"{z['lower']}/12"]
             for key,name in TASKS for stage,which in (("initial","初始"),("trained","100 步"))
             for z in [d["accumulation"]["tasks"][key]["stages"][stage]["l2"]]]),
        *accum_notes.short(d["accum_train"],table),
        *cap_notes.short(d["caps"],table),
        *retake_notes.short(d["replication"],table),
        f"**多重检验。** 前八组的 20 个双侧配对符号检验，分组 Holm 校正后有 {d['sign_tests']['local']} 项低于 0.05。作为事后敏感性检查，合并校正后有 {d['sign_tests']['joint']} 项。显著差异可以有利也可以不利。追加长回答实验后，九组共 22 项，联合校正时有 {d['extended_signs']['joint']} 项低于 0.05。详见[各项方向与 p 值](sign_tests_extended.csv)。",
        "## 通信主线，训练学生输出头时的额外成本",
        "在已知当前公共参数、隐状态能独立变化的联合开集上，给出了冻结头、单个低秩因子、两个因子和完整输出头的连续通信代价。8B → 0.6B 的秩 8 输出适配器从 592 个位置开始有坐标节省空间。8,192 个位置时，按 2 字节示意，冻结头、两个秩 8 因子、完整头的最少载荷依次为 32、34.32、64 MiB。实际 GPU 测试另计往返等待、精度和压缩开销。固定激活实测与下面的分卡训练分别计时。",
        f"实测 8,192 个位置、秩 8，以单向传教师激活为基准。改为传学生激活和 BF16 梯度，直接回传的含输出头耗时变化 {headplain['head_change']:+.2f}%，压缩回传 {headcompact['head_change']:+.2f}%。后者单算链路为 {headcompact['link_change']:+.2f}%，把因子变换刷新另行加回后估计为 {headcompact['fresh_change']:+.2f}%。负值表示节省时间。三组双卡共 {hp['head']:,} 次完整头调用，测固定隐状态，未计主干和优化器。",
        "允许随机消息时，若逐输入限制全部输出的均方根误差，最坏输入上的期望比特数仍有相同的高精度主项。若只要求常数成功概率，最长记录的主项也相同，期望长度的主项要乘成功率。该结论对固定维度、误差趋零成立。",
        "冻结头时，公开混合两种 KL 可以区分交互与教师单向发送的代价。例如教师有效宽度为学生的四倍，仅求隐层梯度，反向权重为误差容限的平方根。以学生隐状态的坐标数乘以精度位数为单位，交互需要 1.5 份，单向需要 2.5 份。这里比较的是不同目标的高精度极限，前面的主实验使用纯反向 KL，改变目标的实验在后面单列。",
        "一般位置实数头的精确反向 KL 还给出所有发送限额下的最少回传。即使允许多轮交互，仍有一个按位置分工的方案同时满足两侧预算。秩 8 时，如果允许学生先发信息，只看教师回传能节省坐标的第一个批大小是 395 个位置。总通信量开始节省则要 592 个位置。在各步外部输入可独立变化、每步输出都要恢复等条件下，多步联合编码的下界为逐步下界之和。",
        "[通信论文草稿](head_draft.pdf) · [独立证明](head_communication.md) · [随机比特证明](precision.md) · [不同 KL 方向的通信公式](kl_orientation.md) · [回传成本和多步联合编码](repeated.md) · [任意发送限额下的最少回传](directional.md) · [可训练头与混合 KL](tilt.md) · [实际通信与梯度](head_experiments.md) · [逐卡组原始表](headprobe_pairs.csv)",
        "## 让分卡教师提前计算当前前缀",
        *stream_compact(d["stream"]),
        *dual_notes.short(d["dual"],table,ci),
        *width_notes.short(d["widths"],table,ci),
        *replica_notes.short(d["replica"],table,ci),
        *contract_notes.short(d["contraction"],table,ci),
        *checkpoint_notes.short(d["checkpoints"],table),
        *target_notes.short(d["targets"],table),
        *direction_short(d["directions"],table),
        *answer_notes.short(d["answer_length"],table),
        "## 可投稿的范围",
        "通信路线可用 *Communication Limits for Distillation with Trainable Language Model Heads*。主要结果是固定有限轮精确连续协议的双向预算刻画。面向离散前缀的实用字节下界仍然开放。已知工作包含传教师隐状态和按前缀提前打分，新增系统证据应单独报告同一排程下的分工对照。",
        "另一篇建议题目为 *What Can a Shared Rollout Budget Preserve in On-Policy Distillation?* "
        "针对可变 EOS、共享随机终点、当前批 token 平均、非负归一化和单位置权重上限，给出可行性、偏差与最坏方差边界。"
        "固定期望预算时用线性时间递推同时最大化每种自然长度下的期望可见数。再在同一停止分布下，处理未知最终长度的权重平方和最小化问题。",
        "[STOPD](https://arxiv.org/abs/2610.21337)、[SH-OPD](https://arxiv.org/abs/2611.20687) 与[随机望远镜估计](https://proceedings.mlr.press/v97/beatson19a.html)已覆盖相近思想。"
        "稿件同时报告新增约束及定理、同一终点的有偏对照和跨任务反例。不把随机截断、单纯形投影或解码调度单独列为首创。"
        "4B 学生只测过配对速度与单步误差。长推理、全参数训练及长期质量还需要独立实验。",
        "[英文草稿](paper_draft.pdf) · [可编辑正文](paper_draft.md) · [完整实验](report.md) · [交互版](report.html) · [证明第 13 至 21 节](proof.md) · [分段对照](tail_effect.csv) · [数值记录](summary.json)"
    ])+"\n"
