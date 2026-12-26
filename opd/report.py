"""Summarize the original JSON records without fitting or simulating timings."""
from collections import defaultdict
from statistics import median

from . import runtime
from .analysis import read, paired_summary
from .study import decision


def summary():
    result = decision()
    result.update(math=read("math.json"), gpu=read("device_test.json")["gpus"])
    if (runtime.ROOT/"paired_liger.json").exists():
        rows = read("paired_liger.json")
        if len(rows) == 9:
            result["liger_control"] = paired_summary(rows, "DP_liger")
    if (runtime.ROOT/"dp_accuracy.json").exists():
        result["dp_accuracy"] = read("dp_accuracy.json")
    if (runtime.ROOT/"launch_counts.json").exists():
        result["profile"] = {}
        for op, counts in read("launch_counts.json").items():
            if sum(n for _, n in counts["top"]) == counts["launch_count"]:
                result["profile"][op] = {
                    "compute_kernels": sum(count for name, count in counts["top"]
                                           if not name.startswith(("Memcpy", "Memset"))),
                    "projection_gemms": sum(count for name, count in counts["top"]
                                            if "gemm" in name and name.endswith("_tn"))}
    for layout, control in (("dp", "DP"), ("disagg", "A")):
        key = f"paired_{layout}.json"
        if (runtime.ROOT/key).exists():
            blocks = read(key)
            if len(blocks) == 12:
                result["paired_"+layout] = paired_summary(blocks, control)
        rows = read(f"gate_{layout}.json")
        real = [s for r in rows for s in r["steps"] if not s["oracle"]]
        result["gate"][layout]["medians_ms"] = [
            {k: median(r["gpus"][i]["ms"][k] for r in real)
             for k in real[0]["gpus"][i]["ms"]} for i in (0, 1)]
        result["gate"][layout]["seed_effect_pct"] = {
            str(seed): 100*(sum(s["seconds"] for r in rows if r["seed"] == seed
                                for s in r["steps"] if not s["oracle"]) /
                            sum(s["seconds"] for r in rows if r["seed"] == seed
                                for s in r["steps"] if s["oracle"]) - 1)
            for seed in (7, 13, 37)}
    result["nccl"] = {r["route"]: r["median_ms"] for r in read("nccl.json") if r["tokens"] == 8192}
    result["operators"] = {r["method"]: {k: r[k] for k in ("ms", "p95_ms", "peak_mib",
                                                           "gemm_tflops", "mean_kl", "chunk")}
                           for r in read("operator_8192.json")}
    if (runtime.ROOT/"memory_controls.json").exists():
        result["budget"] = [{k: v for k, v in r.items() if k != "raw_ms"}
                            for r in read("memory_controls.json")]
    if (runtime.ROOT/"full_batch_accuracy.json").exists():
        result["accuracy_details"] = {}
        for r in read("full_batch_accuracy.json"):
            row = result["accuracy_details"].setdefault(r["method"], {})
            row[str(r["seed"])] = dict(tokens=r["n"], kl_error=r["mean_abs_delta"],
                                       hidden_rel=r["hidden"]["rel_l2"], lora_rel=r["lora"]["rel_l2"],
                                       hidden_cos=r["hidden"]["cosine"], lora_cos=r["lora"]["cosine"],
                                       repeat_rel=r["repeat_reference"]["rel_l2"])
    if (runtime.ROOT/"replay.json").exists():
        times = defaultdict(list)
        for r in read("replay.json"):
            times[r["variant"]].append(r["seconds"]*1000)
        result["replay_ms"] = {name: median(vals) for name, vals in times.items()}
    if (runtime.ROOT/"shadow_vjp.json").exists():
        result["shadow"] = read("shadow_vjp.json")
    return result


def pct(x):
    a, b = x["ci95_pct"]
    return f'{x["gain_pct"]:+.2f}% [{a:+.2f}%, {b:+.2f}%]'


def verdict(r):
    lines = [("理想对照的 95% 区间尚允许 5% 收益，需要进一步测试。"
              if r["upper_pct"] >= 5 else "**未达到 5% 整步吞吐门槛，停止扩大训练。**")]
    if "paired_dp" in r and "paired_disagg" in r:
        main = r["paired_dp"]["DP_cov"]
        delta = (max(r["paired_dp"]["DP"]["max_peak_mib"])-max(main["max_peak_mib"]))/1024
        lines.extend(["",
            f'在数据并行布局上直接替换算子，位置分块为 {main["base_tps"]:.2f} token/s，'
            f'协方差为 {main["candidate_tps"]:.2f} token/s，变化 {pct(main)}。'
            f'两张卡中较高的整步分配峰值下降 {delta:.2f} GiB。'
            f'分卡时将计算移到教师端并使用协方差，变化 {pct(r["paired_disagg"]["D"])}。'])
    if "dp_accuracy" in r:
        valid = all(k["mean_abs_delta"] < 1.e-4 and k[stage]["rel_l2"] < .01 and
                    k[stage]["cosine"] > .9999 for k in r["dp_accuracy"]
                    for stage in ("hidden", "lora"))
        if valid and len(r["dp_accuracy"]) == 9:
            lines.extend(["", "每卡 16 条的数据并行布局中，位置分块、协方差及 Liger FP32 输出对照均通过三个种子的精度复核。"])
    failed = [label for key, label in (("fused_tokens", "位置分块"), ("fused_cov", "协方差"))
              if not r["accuracy"][key]]
    if failed:
        lines.append("单学生卡 32 条时，" + "、".join(failed) + "未通过所有种子的梯度检查。")
    return lines


def markdown(r):
    gate = r["gate"]
    lines = [
        "# Qwen3 全词表 OPD 双卡实测",
        "",
        "Qwen3-8B → Qwen3-0.6B，两张 A800-SXM4-80GB（0、1，NV8）。"
        "监督吞吐按有效回答 token 总数除以整步总墙钟秒数，包含重新采样、两侧主干、通信、完整反向 KL、学生反传和 AdamW。"
        "每步 32 道 GSM8K 训练题，每条最多生成 256 个 token，遇 EOS 停止。"
        "学生 Q/V LoRA 秩 8，冻结输出头及绑定嵌入。学生残差使用 FP32 累加，投影输入为 BF16，归约为 FP32。",
        "",
        "## 投入判断",
        "",
        *verdict(r),
        "",
        "## 整步优化空间",
        "",
        "| 部署 | 真实 token/s | 预存梯度 token/s | 相对自身的变化及 95% 区间 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (("disagg", "师生分卡"), ("dp", "两卡各放一套师生模型")):
        item = gate[key]
        lines.append(f'| {label} | {item["base_tps"]:.2f} | {item["candidate_tps"]:.2f} | {pct(item)} |')
    m = gate["disagg"]["medians_ms"]
    dp = gate["dp"]
    lines.extend([
        "",
        f'数据并行的 {dp["actual_steps"]} 个真实步骤中，按每步墙钟耗时较长的卡统计，'
        f'平均整步 {dp["baseline_mean_ms"]:.2f} ms，生成平均耗时 {dp["slower_endpoint_rollout_mean_ms"]:.2f} ms，'
        f'占整步 {dp["slower_endpoint_rollout_share"]:.2%}。在回答 token 数固定时，'
        f'若吞吐要增加 5%，平均每步需要节省 {dp["mean_ms_needed_for_5pct"]:.2f} ms。'
        f'直接复用相同轨迹的预存隐层梯度，实测平均只节省 '
        f'{dp["baseline_mean_ms"]-dp["ideal_mean_ms"]:.2f} ms。'
        "生成阶段仍包含学生逐 token 采样所用的输出头，优化训练阶段的 KL 无法省掉这部分。",
        "",
        f'实际数据并行相对实际分卡为 {pct(gate["actual_dp_over_disagg"])}。'
        f'分卡的预存梯度对照相对最快真实基线为 {pct(gate["ideal_disagg_over_best"])}。',
        "",
        f'分卡的教师、学生主干中位耗时分别为 {m[0]["teacher"]:.2f}、{m[1]["student"]:.2f} ms。'
        f'学生在完成主干后等到收到教师状态约 {m[1]["received"]:.2f} ms，随后计算损失和隐层梯度约 {m[1]["objective"]:.2f} ms。'
        "预存梯度允许学生提前反传，分卡的理想收益包含这部分依赖消除。该对照只估计给定实现和排程下的优化空间。",
        "",
        "每种部署使用 7、13、37 三个种子，各 6 个 ABBA 配对块。每块恢复完全相同的 LoRA 和优化器状态，"
        "实测两次真实步骤和两次理想步骤，四次都重新生成并核对 token，仅提交最后一个真实更新。"
        "按种子和完整配对块进行 20000 次分层配对 bootstrap。跨部署配对使用相同题目，"
        "两卡分批采样的随机流不同，跨部署没有强制相同回答长度。区间描述这组硬件和工作负载的重复性。",
    ])
    lines.extend(["", "下表 A、B 在学生端计算，C、D 在教师端计算。A、C、DP 使用位置分块，B、D、DP_cov 使用单遍协方差。"
                  "直接配对使用 3 个种子各 4 个起点，每个起点轮换各方法的测试顺序，分别真实生成并更新一次，"
                  "只将基线的更新传递到下一组。该实验不检验长期收敛。"])
    for key, ref in (("paired_disagg", "A"), ("paired_dp", "DP")):
        if key not in r:
            continue
        control = r[key][ref]
        lines.extend(["", f"## 真实生成配对对照，基准为 {ref}", "",
                      f'每种方法有 {control["trials"]} 个配对步骤，共 {control["total_tokens"]:,} 个有效回答 token。'
                      "表内各方法使用完全相同的回答。", "",
                      "| 方法 | token/s | 相对变化及 95% 区间 | 配对变化中位数 | 最大平均 KL 差 |",
                      "|---|---:|---:|---:|---:|"])
        for name, row in sorted(r[key].items()):
            lines.append(f'| {name} | {row["candidate_tps"]:.2f} | {pct(row)} | {row["median_gain_pct"]:+.2f}% | {row["max_abs_kl_diff"]:.2e} |')
    comm = r["nccl"]
    if "liger_control" in r:
        trial = r["liger_control"]
        lines.extend(["", "### 补充对照", "",
                      "另用 3 个种子各 3 个配对起点，将投影精度补齐为 FP32 的 Liger 默认分块与两种实现一起计时。"
                      "这 9 组与主实验分开统计。使用分块前向函数直接取梯度，避免额外的标量反向同步。",
                      "", "| 方法 | token/s | 相对 Liger 变化及 95% 区间 |",
                      "|---|---:|---:|"])
        for name in ("DP_liger", "DP", "DP_cov"):
            item = trial[name]
            lines.append(f'| {name} | {item["candidate_tps"]:.2f} | {pct(item)} |')
    lines.extend(["", "## 投影与链路", "",
                  "| 8192 个位置 | 中位 ms | P95 ms | 额外峰值 MiB | GEMM TFLOP/s |",
                  "|---|---:|---:|---:|---:|"])
    for name, op in r["operators"].items():
        lines.append(f'| {name} | {op["ms"]:.2f} | {op["p95_ms"]:.2f} | {op["peak_mib"]:.1f} | {op["gemm_tflops"]:.1f} |')
    ops = r["operators"]
    lines.extend(["",
                  f'单遍相对同精度重算为 {ops["fused_recompute"]["ms"]/ops["fused_cov"]["ms"]:.3f}×。'
                  f'相对位置分块，单遍耗时增加 {100*(ops["fused_cov"]["ms"]/ops["fused_tokens"]["ms"]-1):.2f}%。'
                  "投影基准使用 20 次预热和 100 次测量。dense 是 FP32 完整 Autograd 校验。"
                  "liger 为原始投影，liger_fp32 为补齐 FP32 输出的比较，nitro_frozen 移除 dW 但保留原有 BF16 logits 舍入。"
                  "显存为额外分配的峰值，不含基准前已驻留的权重和输入。",
                  "",
                  f'8192 个位置，单向 64 MiB 中位 {comm["one_way"]:.3f} ms，'
                  f'往返 32 MiB 中位 {comm["round_trip"]:.3f} ms，'
                  f'梯度回传使用 FP32 时共 48 MiB，中位 {comm["round_trip_fp32"]:.3f} ms。'
                  "这是 NCCL 载荷微基准，不含 KL、轨迹及标量回传。"])
    if "profile" in r:
        lines.extend(["", "在单独的 PyTorch Profiler 记录中，排除 Memcpy 和 Memset，按本机 cuBLAS 内核名识别投影。"
                      "位置分块按位置拆 GEMM，另两个方法按词表拆 GEMM，不能仅凭启动次数比较 FLOPs。",
                      "", "| 实现 | 计算内核启动数 | 其中师生投影 GEMM |", "|---|---:|---:|"])
        for name, row in r["profile"].items():
            lines.append(f'| {name} | {row["compute_kernels"]} | {row["projection_gemms"]} |')
    if "budget" in r:
        lines.extend(["", "| 共享显存上限 MiB | 方法 | 分块大小 | 中位 ms | 实测额外峰值 MiB |",
                      "|---:|---|---:|---:|---:|"])
        for row in r["budget"]:
            lines.append(f'| {row["budget_mib"]} | {row["method"]} | {row["chunk"]} | {row["ms"]:.2f} | {row["peak_mib"]:.1f} |')
    if "replay_ms" in r:
        lines.extend(["", "## 固定轨迹回放", "",
                      "不计生成，每种配置预热一轮，测三轮，列出中位数。pipe 每块传输 1024 个位置，fp32 提高梯度回传精度。"
                      "oracle_ready 保留教师完成信号，只移除投影、KL 与主载荷。",
                      "", "| 方法 | 训练部分 ms |", "|---|---:|"])
        for name, ms in sorted(r["replay_ms"].items()):
            lines.append(f"| {name} | {ms:.2f} |")
        replay = r["replay_ms"]
        ratio = replay["A"]/replay["oracle_ready"] - 1
        lines.extend(["", f"保留教师就绪依赖，去掉主载荷和投影，固定轨迹训练部分的吞吐增幅为 {ratio:.2%}。"
                      "该回放仅用一批固定输入，不是多种子的整步估计。"])
    math = r["math"]
    cov = math["kl"]["errors"]["cov"]
    lines.extend(["", "## 正确性与限制", "",
                  f'{math["kl"]["cases"]} 组 FP64 分块测试中，协方差路径的 KL、隐层梯度最大绝对误差分别为 '
                  f'{cov["max_kl"]:.3e} 和 {cov["max_grad"]:.3e}，协方差合并最大绝对误差为 {math["merge"]:.3e}。'
                  f'混合矩阵秩检查共 {math["mixed"]["cases"]} 组，失败 {len(math["mixed"]["failures"])} 组。'
                  "这些检查验证数值恒等式，通信下界的独立证明见源码目录下的 docs/proof.md。"
                  "原始 BF16 残差路径的小样本 LoRA 梯度误差曾超过 1%，各对照组都采用统一的 FP32 残差累加。"
                  "重新启动训练后首步输出可复现，提交更新后，非确定性主干反传可能令后续轨迹分叉。"
                  "中途被终止的种子从头重跑，不混用部分运行。"])
    if "accuracy_details" in r:
        lines.extend(["", "独立 FP32 Autograd 对相同 BF16 隐状态和头求导，覆盖每个受监督位置。"
                      "表中是三个种子中最大相对误差、最低余弦，按相对误差 <1% 且余弦 >0.9999 判定。",
                      "", "| 方法 | 隐层相对 L2 | LoRA 相对 L2 | 最低余弦 | 结果 |",
                      "|---|---:|---:|---:|---|"])
        for name, suite in r["accuracy_details"].items():
            hl = max(s["hidden_rel"] for s in suite.values())
            ll = max(s["lora_rel"] for s in suite.values())
            co = min(min(s["lora_cos"], s["hidden_cos"]) for s in suite.values())
            ok = "通过" if (len(suite)==3 and max(hl, ll) < .01 and co > .9999
                             and all(s["kl_error"] < 1e-4 for s in suite.values())) else "未通过"
            lines.append(f"| {name} | {hl:.4%} | {ll:.4%} | {co:.7f} | {ok} |")
    if "dp_accuracy" in r:
        lines.extend(["", "另对每卡 16 条的实际数据并行布局复核。按全局 token 总数归一化，两个副本的 LoRA 梯度相加后再比较。"
                      "此处的任务批量、采样流和头部矩阵形状与单学生卡 32 条的精度测试不同。",
                      "", "| 方法 | 最大隐层相对 L2 | 最大 LoRA 相对 L2 | 最低余弦 |", "|---|---:|---:|---:|"])
        for name in sorted(set(k["method"] for k in r["dp_accuracy"])):
            rows = [k for k in r["dp_accuracy"] if k["method"] == name]
            h = max(k["hidden"]["rel_l2"] for k in rows)
            l = max(k["lora"]["rel_l2"] for k in rows)
            cosine = min(k[d]["cosine"] for k in rows for d in ("hidden", "lora"))
            lines.append(f'| {name} | {h:.4%} | {l:.4%} | {cosine:.7f} |')
    if "shadow" in r:
        shadow = r["shadow"]["comparisons"]["fused_cov"]
        lines.extend(["", f'对种子 13 固定原先的输入 token 与 BF16 上游梯度，把两组梯度都传入 FP32 学生主干，'
                      f'对应的 LoRA 相对误差为 {shadow["shadow_lora"]["rel_l2"]:.4%}。'
                      "此实验更换了主干数值精度，只用于诊断误差放大，不改变原始 BF16 验收结果。"])
    lines.extend(["", "通信定理针对已知冻结线性头、联合开集和连续消息的精确实数模型。"
                  "结论不等价于 BF16 最小字节数。数据只代表本机 0、1 号卡及本次短回答设置，"
                  "不外推到多机、另一套推理引擎或长推理。分阶段使用 CUDA Events，独立计数使用 PyTorch Profiler。"
                  "未收集 Nsight Systems 时间线或 HBM 硬件计数器，表内 TFLOP/s 按 GEMM 形状和耗时推算。",
                  "", "复核时从同目录的 JSON 读取原始记录。实现、测试和独立推导保存在 /home/czy/OPD。"])
    return "\n".join(lines) + "\n"


def write():
    record = summary()
    runtime.save("summary.json", record)
    runtime.save_text("report.md", markdown(record))
    return record
