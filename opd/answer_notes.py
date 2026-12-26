"""Post hoc cap sensitivity on already trained students."""
from .direction_notes import ARMS,TASK


def pp(z):
    return f"{100*z:+.2f}"


def pct(z):
    return f"{100*z:.2f}"


def ci95(z):
    return "["+", ".join(pp(q) for q in z["ci95"])+"]"


def short(x,table):
    if not x:
        return []
    rows=[]
    for k,g in x["tasks"].items():
        for m,z in g["contrasts"].items():
            a,b,c=z["short"],z["long"],z["net"]
            rows.append([TASK[k],ARMS[m]," → ".join(map(str,g["cuts"])),pp(a["delta"]),pp(b["delta"]),
                        pp(c["delta"]),ci95(c),f"{c['sign']['holm']:.5f}"])
    return ["## 测试回答写得更长时，KL 方向的差异是否改变",
        "本项在看到 512 位置的正确率后追加。每次在同一条长回答上打两个分。各项准确率差都减去反向 KL，单位为百分点。交互量等于长上限差减去短上限差。正数表示候选方法在延长时比反向 KL 多挽回正确答案。",
        table(["任务","目标","上限","短差","长差","交互","交互 95%","交互校正 p"],rows),
        "用全部 36 个 MATH 学生重测 512 并生成到 1,024，另在原 GSM8K 数据上复核。"
        "旧记录与复跑、短解码与长解码的前缀一致性分别检查。见[长度复验](length_sensitivity.md)。"]


def article(x):
    from .next_report import mdtable as table
    a=x["checked"]
    absolute=[]
    endpoint=[]
    for task,g in x["tasks"].items():
        for m,z in g["means"].items():
            absolute.append([TASK[task],ARMS[m],*[pct(z[k]) for k in ("short","long","capped_short","capped_long")],
                      f"{z['gain']:.1f}",f"{z['loss']:.1f}",pct(z["strict_long"])])
        for m,z in g["contrasts"].items():
            b=z["long"]
            endpoint.append([TASK[task],ARMS[m],pp(z["archive"]["delta"]),pp(z["short"]["delta"]),
                      pp(b["delta"]),ci95(b),pp(z["strict_long"]["delta"]),f"{b['sign']['holm']:.5f}" if "sign" in b else "—"])
    rows=[[{"initial":"初始学生","teacher":"教师"}[name],pct(r["short"]),pct(r["long"]),pct(r["capped_long"])]
                   for name,r in x["anchors"].items()]
    parts=["# 改变推理上限对蒸馏目标比较的影响",
       "在[方向实验](kl_experiments.md)中，正向 KL 组的 MATH 整数题在 512 个词元下少答对 1.47 个百分点。"
       "12 个训练种子均降低，种子和题目同时重采样得到的区间仍跨零。此处检验延长生成后的变化。"
       "沿用所有 200 步模型、原测试题和判分规则。实验是事后诊断，不能用来替换原主结果。",
       *short(x,table)[1:3],
       "## 两个长度使用同一条轨迹",
       "GSM8K 使用原有 47,484 条贪心回答，分别判分至 256 和 512。MATH 整数在原来 36 个模型上各对 1,024 题重新生成两次，"
       "一次仍使用 512 上限，另一次生成到 1,024，同时对后一条回答在 512 和 1,024 处判分。新增 73,728 条回答，其中半数用于重放检查。"
       "各任务独立统计，前者取井号后的数字或末尾数字，后者取最后一个整数框。EOS 可提前结束。",
       f"对新增的 36,864 组复跑，512 重放的解析答案、正确、长度或 EOS 与原档不一致有 {a['replay_fields_mismatch']:,} 组。"
       f"重放与长解码前 512 个 token 含补齐位的逐位差异有 {a['full_slot_mismatch']:,} 组，其中 {a['first_256']:,} 组在前 256 位分叉。"
       f"直接取长解码前缀与原档比较，解析或状态字段变化 {a['prefix_fields_mismatch']:,} 组，正确性变化 {a['prefix_hit_mismatch']:,} 组。"
       "原档不含完整生成 token，不声称直接逐位复原原档。所有不一致均保留。",
       "下表各准确率和未结束比例以百分数表示。错转对、对转错是同一学生在延长时的每种子平均题数。严格长准确率额外要求模型已经结束。",
       table(["任务","方法","短正确","长正确","短未结束","长未结束","错转对","对转错","严格长正确"],absolute),
       "当两次都使用同一条长回答时，准确率的增加严格等于新增正确题数减掉丢失的正确题数再除以题数。"
       "对两个模型分别计算该变化再做差，消除了两次使用不同缓存宽度造成的比较偏移。还剩余的差异可能与题目难度、输出格式和生成内容有关。",
       "## 原主结果和长上限的对比",
       table(["任务","目标","原短差","同轨短差","长差","长差 95%","严格长差","长差校正 p"],endpoint),
       "区间按 12 个训练种子和题目两个维度独立重采样 10,000 次，各目标和两个上限内使用配对索引。"
       "符号检验看每个训练种子在同一题集上的差值，双侧，去除平局。"
       "本次单列六项 Holm 校正，覆盖两个任务的四个长度交互量和 MATH 1,024 位置的两个终点差。"
       "未跨全部探索校正。区间涵盖零不能证明等效。训练期的生成上限一直为 256。",
       "## 同一批 MATH 整数题的已有参照",
       "复用先前测得的初始学生和教师上限 1,024 的贪心输出，每种模型只有一次。仅用于描述，不能视为另外 12 次模型重复。",
       table(["模型","512 正确 %","1,024 正确 %","1,024 未结束 %"],rows),
       "[追加前固定的方案](answer_length/protocol.json) · [配对数据](answer_length/seeds.csv) · [汇总](answer_length/summary.json) · "
       "[先前训练](directions/summary.json)。逐题原始复验存于 answer_length 下，每行字段顺序在方案中。"]
    return "\n\n".join(parts)+"\n"
