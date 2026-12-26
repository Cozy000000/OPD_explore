# 精确全词表 OPD 实验

## 新研究的报告位置

完整研究导读位于 `/data/czy-opd-20261223/next/START_HERE.md`，通信研究草稿位于 `/data/czy-opd-20261223/next/head_draft.pdf`。这两份文件在全部训练与配对复跑结束后生成。第二阶段探索可训练输出头、生成预算、梯度估计和保留完整轨迹的解码加速。当前阶段结果见 `/data/czy-opd-20261223/next/report.html` 和 `/data/czy-opd-20261223/next/report.md`。数学证明见 `/data/czy-opd-20261223/next/proof.md`。所有实验共用同一个结果目录总量限制。每次训练用两张卡，后期三组在 0 至 5 号卡并行执行。

完整面板通过后，生成 `/data/czy-opd-20261223/next/research_brief.md`、英文草稿 `/data/czy-opd-20261223/next/paper_draft.pdf` 和可编辑正文 `/data/czy-opd-20261223/next/paper_draft.md`。可独立核验的研究包为 `/data/czy-opd-20261223/OPD-study.zip`。命令见下方“读取报告和复现实验”。

## 第一阶段的投影审计

工作负载是 Qwen3-8B 蒸馏 Qwen3-0.6B，使用本机 0、1 号 A800。验证目标是相对最快精确基线，包含真实生成的有效监督吞吐至少增加 5%，配对 95% 区间下界也达到 5%。[推导与通信模型](docs/proof.md)覆盖固定轮次连续协议的混合秩证明和单向通信的单独结论。

## 位置与依赖

- 源码在 `/home/czy/OPD`。默认结果、编译缓存和复核清单在 `/data/czy-opd-20261223`，主报告为 `report.md`，机器可读汇总为 `summary.json`。不用下载权重或保存 checkpoint。
- 本地 Conda 环境 `reasoner`，Python 3.11，PyTorch 2.7.1+cu126，Triton 3.3.1，Transformers 4.52.4。CPU 只需运行数学与统计测试。BF16×BF16→FP32 的矩阵乘法在此版本中使用随 Torch 安装的 CUDA 12 cuBLAS。更高版本优先用带 out_dtype 的 torch.mm。
- 读取 `/data/qwen/Qwen3-8B`、`/data/qwen/Qwen3-0.6B` 和 `/home/czy/MAGI_train/dataset/train/gsm8k/gsm8k_train_prepared.jsonl`。1319 个互异训练问题中最后 128 个不参加优化。只使用问题文本。师生 tokenizer.json 校验值必须一致。
- `third_party/sources.json` 记录从上游取得的代码路径和 Git blob ID。Liger 采用 beta=1。liger_fp32 单独补齐 FP32 GEMM 输出，未修改其余算子。原版 Liger 及冻结头 Nitrobrew 在 Torch 2.7 会将 GEMM 结果先舍入 BF16。opd/nitro.py 是移除 dW 的独立适配，原件和许可证保存在 third_party 下。
- 在启用 CUDA 的环境中使用下面的命令。两卡任务会检查 PCI 顺序和可见卡号，并在任一卡空闲不足 70 GiB 时退出，避免挤占其他负载。其他结果目录也必须位于 /data。每次保存前检查结果目录大小，9 GB 后停止写入，为 10 GB 预算保留余量。

## 复核与复跑

```bash
cd /home/czy/OPD
PY=/home/czy/miniconda3/envs/reasoner/bin/python
export CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
# 只读汇总已有结果
"$PY" -B -m opd report
# 完整新一轮请设置一个新的私有数据目录，避免复用上一轮已完成的种子
export OPD_RESULTS=/data/czy-opd-$(date -u +%Y%m%d-%H%M%S)
"$PY" -B -m unittest -v tests.test_math tests.test_aggregation
"$PY" -B -m unittest -v tests.test_devices tests.test_cuda tests.link
"$PY" -B -m unittest -v tests.op_bench
"$PY" -B -m unittest -v tests.gate.EndToEnd.test_colocated
"$PY" -B -m unittest -v tests.gate.EndToEnd.test_disaggregated
"$PY" -B -m unittest -v tests.full_batch
```

`tests.full_batch` 是验收测试。任何种子的 LoRA 相对误差超过 1% 或余弦低于 0.9999 都会产生失败退出码，原始数据先保存。数值未通过时应保留失败结果。以下短程复核只验证实际性能、因果依赖和数值敏感性。

```bash
"$PY" -B -m unittest -v tests.paired_runs.PairedRuns.test_dp
"$PY" -B -m unittest -v tests.paired_runs.PairedRuns.test_split
"$PY" -B -m unittest -v tests.paired_runs.PairedRuns.test_replay
"$PY" -B -m unittest -v tests.paired_runs.PairedRuns.test_liger
"$PY" -B -m unittest -v tests.dp_accuracy
"$PY" -B -m unittest -v tests.sensitivity
"$PY" -B -m unittest -v tests.budget
"$PY" -B -m opd report --save
"$PY" -B -m unittest -v tests.results
```

同一结果目录支持以完整随机种子为单位恢复 gate 和 paired 测试。中断的种子重新从头运行，避免复用残缺的优化器状态。代码、输入或 GPU 变更后请使用新目录。以 `python -m opd study` 运行带去留判断的长程入口，它在约定的理想上界不足或真实协方差梯度未通过时停止。通过后才分别以 7、13、37 三个种子各跑 100 步独立训练和 128 条留出题的全词表 KL。

## 接口与实验定义

```python
from opd.loss import reverse_kl
loss = reverse_kl(hs, ht, ws, wt, mask, temperature=1.0,
                  method="fused_cov", chunk=16384)
loss.backward()
```

- 输入 hs、ht 的形状为 [..., d_s]、[..., d_t]，ws、wt 为 [V, d]，共享词表。布尔 mask 对应预测位置，实际 sampled token 位于下一列。平均只计算有效位置。全空选择返回可微的零。只支持学生隐状态一阶导数，冻结学生输出头和绑定嵌入，教师停止梯度。
- cov、tokens、recompute 为可读的 PyTorch 参考路径。fused_cov、fused_tokens、fused_recompute 为 CUDA 路径。位置分块的 chunk 表示位置数，其他两种表示词表行数。单遍指两侧各投影一次，归约可重读块内 logits。_comp 额外拆分 BF16 权重余项并做补偿 GEMM，不计入标准单遍性能。
- 训练样本由当前 LoRA 学生在完整 softmax 上生成，温度为 1，无 top-k/top-p 截断，禁用思考模板。CUDA Graph 重放单步 KV 解码，EOS 之后的行失活。每次最多生成 256 个新 token。对齐训练时移除左填充，在右侧填充，按因果关系只取生成位置前一列。优化器为 AdamW，学习率 1e-5，LoRA rank 8、alpha 16，Q/V 投影。计时路径统一使用 FP32 残差累加、BF16 主干矩阵乘法和 FP32 LoRA 参数。
- 分卡的 A/C 用位置分块，B/D 用协方差，A/B 在学生端计算，C/D 在教师端计算。DP 和 DP_cov 每卡各放一对模型，每卡 16 条，在全局 token 数归一化后对 LoRA 梯度求和。每个部署内部的配对步骤重置 LoRA 和 AdamW，逐 token 检查一致，同一块内只提交基线的更新。跨布局的随机采样流不同。
- gate 的 ABBA 是时间顺序，实际步骤、预存梯度、预存梯度、实际步骤。它与方法编号 A/B 无关。理想步骤仍然真正生成，并运行主干、反传与参数更新。回放诊断去掉生成时间，oracle_ready 额外保留教师完成这一因果依赖。以上诊断都不能冒充实际算法吞吐。
- 整步以两卡同步起点到更慢端结束的墙钟为准，不计编译、数据记录和测试校验。CUDA Events 只用来分解阶段。DP 的 objective 阶段还含有效 token 数 all-reduce 及其等待。通信微基准用每组 10 次传输的平均值，预热两组、统计十组，取每组较慢的端点。峰值来自 PyTorch allocator 的 allocated 指标，未包含外部 NCCL 等库保留的全部显存。
- 数学验证检查函数恒等式和构造的秩，连续下界另行证明。模型负载、网络、生成器或优化器变化时需重新测量。


## 第二轮研究，解码与当前批梯度

第二轮实验的主报告和推导默认在以下绝对路径下。

```text
/data/czy-opd-20261223/next/report.md
/data/czy-opd-20261223/next/report.html
/data/czy-opd-20261223/next/research_brief.md
/data/czy-opd-20261223/next/paper_draft.pdf
/data/czy-opd-20261223/next/paper_draft.md
/data/czy-opd-20261223/next/proof.md
/data/czy-opd-20261223/next/summary.json
/data/czy-opd-20261223/next/seed_results.csv
/data/czy-opd-20261223/next/math_seed_results.csv
/data/czy-opd-20261223/next/unitmath_seed_results.csv
/data/czy-opd-20261223/next/tail_effect.csv
/data/czy-opd-20261223/next/tail_protocol.json
/data/czy-opd-20261223/next/balance_protocol.json
/data/czy-opd-20261223/next/balance_checks.json
/data/czy-opd-20261223/next/cross_protocol.json
/data/czy-opd-20261223/next/route_protocol.json
/data/czy-opd-20261223/next/confirm_protocol.json
/data/czy-opd-20261223/next/confirm_gsm.csv
/data/czy-opd-20261223/next/confirm_math.csv
/data/czy-opd-20261223/next/risk_transfer.json
/data/czy-opd-20261223/next/rescale_summary.json
/data/czy-opd-20261223/next/positive_summary.json
/data/czy-opd-20261223/next/positive_fit_gsm.csv
/data/czy-opd-20261223/next/positive_fit_math.csv
/data/czy-opd-20261223/next/service_summary.json
/data/czy-opd-20261223/next/service_repeat.json
/data/czy-opd-20261223/next/shrink_protocol.json
/data/czy-opd-20261223/next/shrink_summary.json
/data/czy-opd-20261223/next/shrink.csv
/data/czy-opd-20261223/next/atomic_replay.md
/data/czy-opd-20261223/next/atomic/replay.csv
/data/czy-opd-20261223/next/head_draft.pdf
/data/czy-opd-20261223/next/head_communication.md
/data/czy-opd-20261223/next/precision.md
/data/czy-opd-20261223/next/kl_orientation.md
/data/czy-opd-20261223/next/kl_experiments.md
/data/czy-opd-20261223/next/repeated.md
/data/czy-opd-20261223/next/directional.md
/data/czy-opd-20261223/next/dual_training.md
/data/czy-opd-20261223/next/width_training.md
/data/czy-opd-20261223/next/mirrored.md
/data/czy-opd-20261223/next/replica_training.md
/data/czy-opd-20261223/next/contraction_training.md
/data/czy-opd-20261223/next/checkpoint_ranks.md
/data/czy-opd-20261223/next/replication_training.md
/data/czy-opd-20261223/next/tilt.md
/data/czy-opd-20261223/next/forward_training.md
/data/czy-opd-20261223/next/length_sensitivity.md
/data/czy-opd-20261223/next/stream_training.md
/data/czy-opd-20261223/next/head_experiments.md
/data/czy-opd-20261223/next/headprobe_summary.json
/data/czy-opd-20261223/next/headprobe_pairs.csv
/data/czy-opd-20261223/next/host_load_summary.json
/data/czy-opd-20261223/next/direct_summary.json
/data/czy-opd-20261223/next/deployment_summary.json
/data/czy-opd-20261223/next/longmath_summary.json
/data/czy-opd-20261223/next/speed.csv
/data/czy-opd-20261223/next/figures/
/data/czy-opd-20261223/next/audit.json
/data/czy-opd-20261223/OPD-study.zip
```

实验分为两条路线，精度标准要分别理解。

- 完整轨迹实验要求每一对实测的生成序列、KL、LoRA 梯度、参数、AdamW 状态完全相同。静态缓存只切去尚未使用的右侧列。变长注意力单独检查 QKV 和 LoRA 左因子合并、双流、保持累加顺序的小矩阵内核、失活行读取及其组合。不同解码后端的 BF16 数值有差异，逐位核对在同后端进行。
- 随机终点实验保留固定潜在完整批次的 token 平均梯度的条件期望。日志名 exact_160 和 exact_128 指此期望恒等式。单个更新会有噪声。校正方案按位置重新分配非负权重，原始全词表反向 KL、LoRA 和消费过的样本都可独立复核。adam_160 额外校正整个 AdamW 的一步转移。
- 所有训练都在线生成。单步速度试验统一恢复每个起点，随后只提交完整生成的更新。长程试验独立更新学生。未训练轨迹只用于固定前缀验证。测量只计真实参与监督的 token。记录的训练秒数包含前十次完整更新，不含初始化、校验和落盘。
- 训练文件中有 1,319 道 GSM8K 题，训练池 1,191 道，验证 128 道。另用本地测试文件 1,319 道题。代码迁移测试使用本地 MBPP+ 提示，只检验速度与梯度。更换师生规模时仅读取已有模型文件。新结果目录自带缓存与 LoRA 小文件，不写完整 checkpoint。
- GSM8K 共五组独立训练，分别为非确定性探索 15 次、确定性 100 步 45 次、静态解码 150 秒 55 次、变长解码 150 秒 36 次及逐位置覆盖 300 秒 36 次。四组确定性训练分别核对同种子前 10 步逐位相同。等时协议及顺序见 budget_protocol.json、budget_supplement.json、guard_protocol.json 和 unit_protocol.json。测试首选生成上限 256，512 用于观察截断敏感性。
- 另在本地 MATH 训练题中筛选字面整数解，按题目哈希划分 3,386 道训练、128 道验证、1,024 道留出题。使用已冻结的 GSM8K 策略，按六种方法、六个种子、每次 150 秒从头微调，共 36 次。主指标为贪心解码最多 512 个 token 后最后一个有效格式的整数框与标签一致。如最后一个框解析失败，主指标判错。见 math_protocol.json。请勿作为官方 MATH 测试成绩引用。
- 新增的最大覆盖策略按整数位置进行选择。它在固定平均预算、无偏、单位置权重不超过四倍的条件下，对每一种回答长度达到期望可见数的上界。它不保证最低梯度方差。见 proof.md 第 16 节。另用两组六个新种子、每组六个方法在 GSM8K 上按 300 秒、在同一本地 MATH 划分上按 150 秒执行，协议在 unit_protocol.json。两组共 72 次训练。该阶段的所有方法共用 challenge_selection.json 选择的同一变长解码器，训练和配对测速的随机种子分开。
- 8 个等宽块的权重分配和最大相关系数约束由 SciPy 线性规划外逼近，使用 threadpoolctl 控制线性代数线程。二进制计时和具体矩阵乘法选型依赖本机环境。双精度数值优化的原对偶价格独立复核。论文图使用系统 Cairo 与 Liberation Serif，HTML 离线阅读，交互逻辑可由本机 Node 验证。

### 逐位置权重、早段与尾部

第 17 节沿用四个终点，在保持均值和四倍上限的前提下减少期望权重平方和。opd/coverage_reference.py 中的 weights 和 loss 增加 balanced=True 选项，默认仍使用第 16 节的原分配。新增检验在观察原有逐分支数据后提出，使用新种子，测量的是条件梯度误差与实际吞吐。它们与前面 259 次独立训练分开统计。opd/balance.py 用二分法独立复核公式，并分别计算系数协方差的迹和最大特征值。

tail_protocol.json 在观察 100 步和 150 秒的结果之后、两组逐位置覆盖独立训练之前记录。tail_effect.csv 给出同一批固定前缀上第 1 到 160 个位置和第 161 个位置以后的差异。两个任务只对预先指定的同终点对照做符号检验和 Holm 校正。样本单位为配对训练种子。

### 固定步数的同终点复验

在观察 GSM8K 的 300 秒结果后，另设两组各 12 个新训练种子的实验，共 96 次。这两组与前面 259 次合计 355 次训练。完整生成、同终点直接平均和两种权重校正都更新 100 次。除完整生成外，后三种方法逐步核对终点相同。预先指定的四个主比较都以直接平均为对照，按训练种子做配对符号检验，进行 Holm 校正。每个模型还按相同解码器和留出题重新计算最终答题准确率。数据集和题目在研究中复用。

四终点复验启动后增加六终点保底和同终点直接平均两种方法。每项任务沿用那 12 个训练种子和相同的题目，前 10 步匹配已有完整生成结果，后 90 步共享六终点抽样。两项尾部 KL 对照单列 Holm 校正。新增 48 次后共 403 次短程训练，配对种子和题目均有复用。GSM8K 的测试输出上限是 256 和 512，MATH 使用本地训练题中的整数答案留出集，上限 512。

### 分别部署解码器的等时实验

为确认节省的时间能换来多少额外训练，增加 48 次等时训练，总数为 451。每项任务另选 12 对种子，原版和最终版各独立运行 300 秒。每次按顺序新建两个进程，释放默认采样器，只保留本次测量的解码器，完整生成到 EOS 或 256。丢弃第一个超时更新，用最后一个预算内学生评测。两版的共同更新逐一比对有效序列、损失和优化器状态。主要质量检验采用固定验证前缀上的 KL，双侧符号检验在两个任务间以 Holm 校正。另报告答题准确率、参考答案 NLL、更多更新的数量及匹配步峰值显存。详见 `next/deployment_protocol.json` 和 `next/deployment_summary.json`。

### 生成上限提升至 1,024 后的 MATH 实验

同一批问题的匹配测速显示 MATH 上限 256 时投影校正减少监督吞吐，上限 1,024 时提高。根据该结果选定后续场景，使用另外 12 个训练种子，每个种子各自训练完整、同终点直接平均和四终点投影三种学生 450 秒。前四步共同完整生成，主比较为第 60 步固定第 641–1,024 位 KL 及等时终点固定整段 KL。追加 36 次训练，累计 487 次。按同一条贪心轨迹计算上限 1,024 的整数答案和前 256、512 位答案，不把三个判分算作三条回答。长上限后的试验是探索性检验。见 `next/longmath_protocol.json`、`next/longmath.csv` 和 `next/longmath_summary.json`。

### vLLM 重复生成检查

原始前缀检查失败后，保留所有复跑记录。在一个案例上重复生成后，再用训练满 100 步的 24 个学生做独立诊断。每项任务每个学生使用四个批次，比较两次完整调用、上限 132 和 192 的两次调用。两次完整更新还要逐位检查梯度和 AdamW 状态。用相同的 96 个起点让默认配置、仅 LoRA 关闭分块累加、全局批次不变三种配置轮换三组 A800。每次计时后恢复，1,152 次更新均未计入额外训练次数。

复验程序为各进程配置独立工作目录。仅 LoRA 方案在 vLLM 进程启动前把 `VLLM_TUNED_CONFIG_FOLDER` 设为 `$OPD_RESULTS/next/lora_config` 的绝对路径，同时令 `VLLM_BATCH_INVARIANT=0`。全局方案取消配置目录并启用 [vLLM 自带功能](https://docs.vllm.ai/en/stable/features/batch_invariance/)。两份实现来自本机 vLLM 0.23.0，未修改库文件。配置仅针对 A800、学生输入宽度 1,024 和 LoRA 秩 8。不同推理后端和模型需要重新验证。不要把该目录全局应用到其他任务。

### 在当前批生成时提前启动教师

独立验证放在 `next/stream_training.md`。每个实验用两张卡，三组并行。沿用完整回答、一次同步更新的训练方式。教师对已生成的词元做增量前向。学生额外训练输出头上的两个低秩因子，教师侧计算 KL 时，两端用相同的 FP32 因子梯度和各自的 AdamW 状态更新。六种方案的计时按相同初始状态配对，另有 36 条 100 步的独立训练轨迹。固定前缀验证覆盖两种计算位置和两种教师排程。此项与冻结头实验、固定激活的理论最少坐标实验分开计数。三个任务阶段依次是校准、固定切分计划、训练与复核。试运行前的发送次序修正记录在 `next/stream/prompt_correction.json`。

### 用同一批训练终点复核测试长度

`tests.answer_length.Sensitivity` 在 72 次不同 KL 方向的冻结头训练结束后运行。GSM8K 沿用 256 和 512 的既有成对记录。每个 MATH 整数题学生在同一测试划分上重放 512 并独立生成到 1,024。在后一条轨迹上取两个上限的整数框判分，保留所有重放差异。新增 73,728 条回答，不做训练。见 `next/length_sensitivity.md`。

### 正向 KL 训练输出头时，教师预计算的成本

`docs/mirrored.md` 在反向或正权混合 KL 的双向下界中加入教师也需维护头梯度或 AdamW 一阶矩的条件。`opd/mirrored.py` 检查学生输入对头导数的雅可比以及成本。`opd/replica_plan.py` 固定六条测量路径，先真实训练一步，再用保留问题生成并固定隐状态。12 个种子、16 个位置数、每路径每尺寸 6 遍，单独对比仅学生更新与双端同步的代价。时间包含投影和头优化器，排除生成和主干。

`opd/contract_plan.py` 对同一个可训练输出头比较 FP32、一次 BF16 和两项 BF16 补偿三种隐梯度计算。强单卡基线与分工方案均在同一起点复跑。另取新种子独立训练 72 次、每次 100 步，评测共 84,348 个回答。结果在 `next/contraction_training.md`。

固定权重的冻结头定理见 `docs/checkpoint.md`。直接读 Qwen3-8B 和 14B 的输出头以及 0.6B 与 4B-Instruct-2507 的绑定嵌入，按二进制有理数处理完整词表，在若干个预设奇素数中依序寻找非零行列式余数。保留原始头字节哈希、所有主元、交换表、乘积矩阵哈希与复算脚本。归档复核主元乘积需要 Python 标准库，逐权重复算还需要源模型、NumPy、threadpoolctl、safetensors 和 PyTorch。检验覆盖已知头和连续实输入，不能据此主张网络字节数下界。

冻结头另做 2×2 宽度实验。使用 Qwen3-8B 和 14B 教师、0.6B 和 4B-Instruct-2507 学生。四个模型共享相同 tokenizer，14B→4B 位于双向向量字节相等的临界点。每个组合 12 个新种子，串行分工、并行分工与两种分块的师生各自单算共六种方法，1,152 个相同起点各重跑六次。另测三类报文和固定激活上的完整投影。详见 `next/width_training.md` 及 `next/widths/protocol.json`。

`docs/tilt.md` 给出正向和混合 KL 的可训练头通信结果。`opd/tilt.py` 用小矩阵检查梯度和子空间协议。`opd/target_plan.py` 固定补充测试，每任务 12 个新种子，分别更新 A 或同时更新 A 和 B。每个种子的连续 24 个起点使用相同随机数，比较六种计算位置和执行时机，只有教师整算延续。合计 1,152 个配对起点和 6,912 次更新，未计入独立训练总数。评估加入 B 同步对通信量的影响，按实际传输字宽记录，另外保存非计时参考梯度误差。见 `next/forward_training.md` 和 `next/targets/protocol.json`。

### 冻结头时，KL 方向怎样影响通信

`docs/kl_orientation.md` 推导纯正向、纯反向和公开混合权重下的精确通信代价，以及允许聚合损失和随机近似的统一比特公式。推导将正向 KL 作为不同的目标来比较。主实验保持原始反向 KL。交互与教师单向发送分别给出高精度主项。小矩阵实现和入口为 `opd/kl_orientation.py`、`opd/teacher_only.py` 与 `tests/kl_orientation.py`。

在等时训练中观察到参考标签 NLL 与固定前缀 KL 分离后，另取两组新种子、三种目标，每种子从头各做 200 步。共 72 次训练，独立于此前的 487 次冻结头、36 次训练输出适配器的反向 KL 试验。新方向的 8 项符号检验单独进行 Holm 校正。每条测试回答生成到 EOS 或 512，同时读取第 256 和第 512 位置。正向 KL 的双卡通信微基准使用固定激活。设置与结果在 `next/directions/protocol.json` 和 `next/kl_experiments.md`。

### 只计回传方向和多步联合编码

分方向的精确通信预算见 `docs/directional.md`，`opd.directional.cost` 与 `price` 分别计算发出坐标受限时的最少回传和非对称成本最优值。该定理按实数连续协议计数。实际双端分工为保留算术次序会多传 FP32 字段和同步梯度，单独评估。

补充推导见 `docs/repeated.md`。允许学生先发任意消息时，回传的最少坐标数由 `opd.repeated.return_count` 给出。多步状态更新的数值检查由 `tests.repeated` 运行。下界对每步公开初始参数、每步须恢复导数且外部输入可独立变化的局部模型成立。多步总量取等条件与实际部署中的权重同步需要分开验证。

### 可训练输出头的精确通信

独立证明在 `docs/head_communication.md`，冻结头的基础引理在 `docs/proof.md`。对当前头权重已知且冻结在一次通信内、隐状态有联合开集、允许固定有限轮联合连续实数通信的情形，分别分析完整头、只训练一个因子与同时训练两个 LoRA 因子的下界和可达协议。高精度确定性比特下界还覆盖可选的全批 KL 标量。随机协议的逐输入成功率、均方根误差和期望长度见 `docs/precision.md`，运行 `python -B -m unittest -v tests.precision` 可生成有限网格数值复核。查看 `opd/head_theory.py` 的 cost 函数可按模型维度计算通信坐标数。脚本在充分条件外主动报错，不把它外推到任意尺寸。

`opd/head_codec.py` 给出避免词表阶方阵的双向编码和复原，`opd/head_probe.py` 比较真实激活下单向和双向传输的开销。每组两张卡各跑一个学生或教师。每组取不同种子，轮换秩 8、64、128 的输出适配器，不保存额外权重。该实验只测固定状态的导数和通信。前面的 487 次独立训练冻结输出头和输入嵌入，仅训练主干 Q、V 适配器。分卡流水实验另有 36 次训练还更新输出头的两个低秩因子。

### 读取报告和复现实验

以下在 GPU 节点的项目根目录执行。CPU 汇总不加载模型。既有目录可用快照入口读取已完成面板。每次更新快照会改写同名汇总文件。完整复跑使用单独的 OPD_RESULTS 目录，在执行耗时的测试前核对磁盘配额。

```bash
cd /home/czy/OPD
PY=/home/czy/miniconda3/envs/reasoner/bin/python
export CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
# 默认目录汇总
"$PY" -B -m unittest -v tests.next_results.Results.test_snapshot
# 以下开始新复跑
export OPD_RESULTS=/data/czy-opd-$(date -u +%Y%m%d-%H%M%S)
"$PY" -B -m unittest -v tests.horizon tests.frontier_lp tests.quality_checks
"$PY" -B -m unittest -v tests.decode_probe tests.fast_decode.Decode.test_fast tests.packing
"$PY" -B -m unittest -v tests.rollout_pilot tests.online_runs
"$PY" -B -m unittest -v tests.grid_search tests.transport tests.spectral tests.transition.Optimizer.test_algebra
"$PY" -B -m unittest -v tests.cone.Domain.test_bound tests.minimax tests.minimax_curve tests.bias_tradeoff
"$PY" -B -m unittest -v tests.time_trial.Trial.test_protocol tests.guard_trial.Guard.test_protocol
"$PY" -B -m unittest -v tests.math_trial.MathTrial.test_protocol
"$PY" -B -m unittest -v tests.compact_speed.Challenge.test_protocol
"$PY" -B -m unittest -v tests.conditional tests.conditional_transport tests.repeat
"$PY" -B -m unittest -v tests.long_online.Train.test_primary tests.long_online.Train.test_testset
"$PY" -B -m unittest -v tests.reference_quality.References.test_first tests.reference_quality.References.test_teacher
"$PY" -B -m unittest -v tests.trim.Trim.test_probe tests.window_attention
"$PY" -B -m unittest -v tests.fast_decode.Decode.test_window tests.fast_decode.Decode.test_flash
"$PY" -B -m unittest -v tests.trim.Trim.test_wall tests.transfer
"$PY" -B -m unittest -v tests.join.Join.test_screen
# 下面的严格检验在本次环境中拒绝了合并投影，退出码为 1。查看逐前缀原始记录后继续独立方案。
"$PY" -B -m unittest -v tests.join.Join.test_probe
"$PY" -B -m unittest -v tests.join.Join.test_wall tests.join_probe
"$PY" -B -m unittest -v tests.transition.Optimizer.test_gpu tests.cone.Domain.test_gpu
"$PY" -B -m unittest -v tests.parallel tests.thin tests.ordered tests.active
"$PY" -B -m unittest -v tests.engines tests.integrated tests.risk_gpu
"$PY" -B -m unittest -v tests.coverage tests.unit_trial.TokenPolicy.test_protocol
"$PY" -B -m unittest -v tests.coverage_reference
"$PY" -B -m unittest -v tests.compact.Compact.test_protocol tests.compact.Compact.test_screen tests.compact.Compact.test_wall tests.compact.Compact.test_strict
"$PY" -B -m unittest -v tests.decode_ladder.Attribution.test_protocol
"$PY" -B -m unittest -v tests.transfer_risk
"$PY" -B -m unittest -v tests.compact_speed.Challenge.test_run
"$PY" -B -m unittest -v tests.unit_trial.TokenPolicy.test_branches tests.unit_trial.TokenPolicy.test_speed
"$PY" -B -m unittest -v tests.long_online.Train.test_controlled tests.long_online.Train.test_controlled_eval
"$PY" -B -m unittest -v tests.time_trial.Trial.test_train tests.time_trial.Trial.test_testset
"$PY" -B -m unittest -v tests.guard_trial.Guard.test_train tests.guard_trial.Guard.test_testset
"$PY" -B -m unittest -v tests.tail_effect.Tail.test_protocol
"$PY" -B -m unittest -v tests.balance
"$PY" -B -m unittest -v tests.unit_trial.TokenPolicy.test_train tests.unit_trial.TokenPolicy.test_students
"$PY" -B -m unittest -v tests.reference_quality.References.test_complete
"$PY" -B -m unittest -v tests.repeat_trial.Matched.test_protocol
"$PY" -B -m unittest -v tests.order_build tests.order_screen.Calibration.test_0design tests.order_decoder.Ordered.test_0stamp
"$PY" -B -m unittest -v tests.cross_speed.TransferTiming.test_protocol
"$PY" -B -m unittest -v tests.route.Rule.test_protocol
"$PY" -B -m unittest -v tests.math_trial.MathTrial.test_train tests.math_trial.MathTrial.test_students tests.math_trial.MathTrial.test_teacher
"$PY" -B -m unittest -v tests.unit_trial.TokenPolicy.test_train_math tests.unit_trial.TokenPolicy.test_students_math
"$PY" -B -m unittest -v tests.length_eval.Sensitivity.test_teacher tests.length_eval.Sensitivity.test_exploratory
"$PY" -B -m unittest -v tests.extrapolation.Transfer.test_0protocol
"$PY" -B -m unittest -v tests.length_eval.Sensitivity.test_controlled tests.length_eval.Sensitivity.test_budget tests.length_eval.Sensitivity.test_guard
"$PY" -B -m unittest -v tests.length_eval.Sensitivity.test_unit
"$PY" -B -m unittest -v tests.decode_ladder.Attribution.test_wall
"$PY" -B -m unittest -v tests.balance_gpu.HeldOut.test_branches tests.balance_gpu.HeldOut.test_wall
"$PY" -B -m unittest -v tests.cross_speed.TransferTiming.test_matched
"$PY" -B -m unittest -v tests.regret
"$PY" -B -m unittest -v tests.positive tests.positive_gpu.Floor.test_0spec tests.positive_gpu.Floor.test_0weights tests.positive_gpu.Floor.test_0curve
"$PY" -B -m unittest -v tests.service.Engine.test_0protocol tests.service.Engine.test_1peft tests.service.Engine.test_1interface
"$PY" -B -m unittest -v tests.floor_fit.Six.test_0protocol
"$PY" -B -m unittest -v tests.strata.Accumulation.test_0identity tests.strata.Accumulation.test_0protocol
"$PY" -B -m unittest -v tests.repeat_trial.Matched.test_train_gsm tests.repeat_trial.Matched.test_gsm_eval
"$PY" -B -m unittest -v tests.repeat_trial.Matched.test_train_math tests.repeat_trial.Matched.test_math_eval
"$PY" -B -m unittest -v tests.order_screen tests.order_decoder
"$PY" -B -m unittest -v tests.direct_trial.Direct.test_0spec tests.direct_trial.Direct.test_0recipe
"$PY" -B -m unittest -v tests.deployment.Restart.test_0protocol tests.deployment.Restart.test_0guards
"$PY" -B -m unittest -v tests.extrapolation
"$PY" -B -m unittest -v tests.common_prefix.Controls.test_0protocol
"$PY" -B -m unittest -v tests.rescale
"$PY" -B -m unittest -v tests.long_math.Long.test_0protocol tests.long_math.Long.test_0weights
"$PY" -B -m unittest -v tests.positive_gpu.Floor.test_1grad
# 这里启动另外两个终端的并行组，三个终端使用同一 OPD_RESULTS 和 PY。
# 终端 B
"$PY" -B -m unittest -v tests.pair23.Hardware.test_pair
"$PY" -B -m unittest -v tests.pair23.Restart
# 终端 C
"$PY" -B -m unittest -v tests.pair45.Hardware.test_pair
"$PY" -B -m unittest -v tests.pair45.Long
# 原终端 A
"$PY" -B -m unittest -v tests.positive_gpu.Floor.test_2speed
"$PY" -B -m unittest -v tests.service.Engine.test_1reporting tests.service_repeat.Replay.test_0protocol
"$PY" -B -m unittest -v tests.service.Engine.test_2gsm tests.service.Engine.test_3math
"$PY" -B -m unittest -v tests.service_repeat.Replay.test_1worker
"$PY" -B -m unittest -v tests.floor_fit.Six.test_1train_gsm tests.floor_fit.Six.test_2eval_gsm
"$PY" -B -m unittest -v tests.floor_fit.Six.test_3train_math tests.floor_fit.Six.test_4eval_math
"$PY" -B -m unittest -v tests.strata.Accumulation.test_1gsm tests.strata.Accumulation.test_2math
"$PY" -B -m unittest -v tests.common_prefix
"$PY" -B -m unittest -v tests.direct_trial.Direct.test_1gsm tests.direct_trial.Direct.test_2math
# 在三组同时运行时，于独立终端运行一次监控命令，记录实际卡号和并发快照
"$PY" -B -m unittest -v tests.gpu_pairs.Concurrent.test_observe
"$PY" -B -m unittest -v tests.host_load.Overlap.test_0protocol tests.shrink_trial.Stability.test_0protocol
# 可选预检。0–1 号卡核验六条执行路径、两种梯度汇总和输出头编码，2–3 号卡核验三个 vLLM 配置。
# 只在两组卡空闲时运行。这组测试不写入正式记录，也不使用正式计时种子。
"$PY" -B -m unittest -v tests.preflight.Check
# 等三组任务都结束后，才单独运行下列六卡对照。每组仍只使用两张卡。
"$PY" -B -m unittest -v tests.host_load.Overlap
"$PY" -B -m unittest -v tests.shrink_trial.Stability
# 六卡 48 组独立参数校准与四种 LoRA 配置。保留已冻结的校准文件时从 test_2a 开始。
"$PY" -B -m unittest -v tests.atomic.Replay
"$PY" -B -m unittest -v tests.head_theory tests.head_codec tests.precision tests.kl_orientation tests.repeated tests.directional tests.tilt tests.head_probe.Heads.test_0protocol
"$PY" -B -m unittest -v tests.head_probe.Heads.test_1six tests.head_probe.Heads.test_2summary
"$PY" -B -m unittest -v tests.stream_cpu tests.stream_gpu.Stream.test_0protocol
"$PY" -B -m unittest -v tests.stream_gpu.Stream.test_1gsm_pilot tests.stream_gpu.Stream.test_2math_pilot tests.stream_gpu.Stream.test_3freeze
"$PY" -B -m unittest -v tests.stream_gpu.Stream.test_4gsm_first tests.stream_gpu.Stream.test_5math_first
"$PY" -B -m unittest -v tests.stream_gpu.Stream.test_6gsm_second tests.stream_gpu.Stream.test_7math_second tests.stream_gpu.Stream.test_8results
# 同一先导方案。三组双卡在新的 24 个种子上轮换计算位置。
"$PY" -B -m unittest -v tests.dual.Concurrent
"$PY" -B -m unittest -v tests.targets.Forward
"$PY" -B -m unittest -v tests.widths.Boundaries
"$PY" -B -m unittest -v tests.mirrored tests.replica.Replica
"$PY" -B -m unittest -v tests.contraction.Strong
# 只用 CPU 读取四个现有输出头的确切 BF16 位型。两次复算使用不同构造、分块与消元顺序。
"$PY" -B -m unittest -v tests.checkpoints.Heads
# 同一个六卡环境，再做改变 KL 方向的独立补充试验
"$PY" -B -m unittest -v tests.direction.Direction
"$PY" -B -m unittest -v tests.answer_length.Sensitivity
# 四个微批只更新一次，48 次独立训练，共 19,200 个训练微批
"$PY" -B -m unittest -v tests.accum_gpu.Windows
# 保持梯度前两阶矩，1,440 个共同起点，4,320 个完整优化器步
"$PY" -B -m unittest -v tests.cap_gpu.Matched
# 不合并前期数据，使用新的 24 个训练种子做四组、96 次复验
"$PY" -B -m unittest -v tests.replication.Fresh
# 汇总和打包
"$PY" -B -m unittest -v tests.families tests.next_results.Results.test_final tests.paper tests.manuscript tests.communication_draft tests.audit_next
"$PY" -B -m unittest -v tests.package.Bundle.test_export
```

最后一个命令将数值记录、图、研究报告和源代码写入结果根目录的 OPD-study.zip，保留第三方许可证，排除模型、数据集原文文件和缓存。解压后在 OPD-study 下运行 `python -B verify.py`，仅依赖 Python 标准库。它先核对包内文件哈希，再独立复算匹配步数、吞吐、种子级损失与答题计数、分支梯度误差。若需重跑实验，请使用原始环境和数据。

符号检验汇总见 `next/sign_tests.csv`。等时训练、固定步数、延长前缀、上限干预、保底梯度、外部引擎、保底训练与独立部署共 20 项，按原八组和合并后各做一次 Holm 校正。另在 `next/sign_tests_extended.csv` 中把 1,024 上限后追加的两项也合并，九组共 22 项。合并口径是事后敏感性分析，保留负面和方向相反的结果。独立核验器从源数据重算检验统计量。

若运行中断，按相同设置重复具体入口。只复用已经结束且校验一致的完整训练，部分试验会从该种子起点重跑。不要把不同配置的实验合并在同一目录下。同一组双卡内的 GPU 测试需要依次运行。三组双卡互不重叠，分别使用独立的编译缓存。原组 0、1 运行常规试验，2、3 运行等时完整解码器，4、5 运行 MATH 长回答。各组保持全局批量 32。各次训练共同使用这台机器的 CPU 和主存，报告只比较同一组设备上的对照。

主要实现分别是有效长度递推 opd/horizon.py、方差上限 opd/spectral.py、因果分配及对偶证书 opd/transport.py、优化器校正 opd/transition.py、双卡在线训练 opd/online.py 和 opd/long_run.py、等时间协议 opd/time_trial.py、独立评测 opd/quality.py、配对统计 opd/online_stats.py 和汇总 opd/next_report.py。paper 目录的各脚本通过系统 Cairo 生成矢量 PDF，数据均来自结果目录。

第 13–15 节的理论和实验分别在 opd/minimax.py、opd/bias_tradeoff.py、tests/risk_gpu.py 和 opd/guard_trial.py。tests.integrated 会实际运行完整、早停、继续三个分支，用停止概率加权时间及位置。该计算仅用于估计条件期望，报告将它和实际抽样速度分开。tests.length_eval 重新从头贪心解码 512 轮，同时按同一轨迹的前 256 个 token 复算成绩，避免将解码器缓存长度造成的差异混入追加长度的效应。

### 梯度累积的分层终点

补充材料第 20 节使用四个微批各自按自身位置数平均后再等权合并。每次优化器更新前，通过 `opd.strata.uniforms(4, rng)` 产生四个共享概率值，各卡必须使用相同的列表。每次累积结束才推进一次优化器。独立整批平均与合并位置后只归一化一次的目标有区别。实测在两个固定模型状态上分别计算所有可能终点对应的 LoRA 梯度，核对轨迹并将误差 Gram 矩阵保存在 `next/accumulation_gsm.json` 和 `next/accumulation_math.json`。另在 24 个新种子上运行独立与分层两种方案，每种子每种方案 100 步，每步四个 32 条回答的微批。共 48 次训练，计时、分位数和质量记录见 `next/accum_training.md`，逐步数据见 `next/accum_train/updates.csv`。计时指标另做四项 Holm 校正。

### 保持前两阶矩的终点分配

四个微批独立生成、分别校正后等权累积时，终点两两独立可保持给定所有分支梯度后的累积均值与二阶矩。四终点分布允许将最坏计划总轮数从 1,024 降至 836。见 `next/proof.md` 第 21 节、`next/caps/certificates.json` 与 `next/cap_training.md`。首次使用 `opd.moment_coupling.draw(seed,j,836)` 时用有理数求解指定支撑集上的混合概率。之后缓存十个权重。第二个选项是 900。每次优化器更新用一个新 j，两个进程按同一顺序分配四个数。时间评估从同一个当前 LoRA 与 Adam 状态出发，每个候选完成四次真实生成和一次优化器更新。只让独立抽样延续。八项极端步时比较单独进行 Holm 校正。

首次 48 次梯度累积训练的 GSM8K 准确率出现约 +0.71 个百分点的次要信号。之后单独锁定 `next/replication/protocol.json`。12 个全新训练种子乘 2 个任务，每种子比较独立抽样、分层抽样、上限 836 和常规完整回答。四项准确率检验和八项计时检验分别做 Holm 校正。代码在 `opd/retake_*.py`，复验报告在 `next/replication_training.md`。

### 保持完整生成的变长解码配置

最终版在第一版 tinygroup 上增加嵌入读取、注意力输出投影、词表矩阵乘和分块采样。两个数据并行进程都可以调用以下代码。先捕获一次图，之后每次更新重复使用。内置本机选择的配置，不读取实验结果。确认性对照另用六个新种子，每个任务各 600 个完整步骤，对相同生成轨迹逐步核验。

```python
from opd.ordered_decode import a800_decoder

decoder = a800_decoder(trainer)
step, trajectory = trainer.update("full", question_ids, draw_seed, graph=decoder)
```

这里仅适配本地 Qwen3-0.6B、Q/V LoRA、冻结主干和词表、每卡 16 条与两个 EOS 标记。训练脚本会在每个 rollout 开始时刷新 LoRA 权重。下方是第一版配置，使用辅助流计算低秩左因子，失活行合并查询，Triton 维护 EOS 与计数状态。

```python
from opd.fast_decode import FastSampler

decoder = FastSampler(
    trainer.student, 16, trainer.data.max_prompt, limit=256,
    engine="flash", parallel="adapter", thin_mode=(128, 2, 4),
    active=True, group=True, commit=True,
)
decoder.capture()
step, trajectory = trainer.update("full", question_ids, draw_seed, graph=decoder)
```

这里的 trainer 是已初始化的 opd.online.Online 双卡训练器，两个进程输入相同的全局 32 个题目编号与随机种子。更换硬件、算子库或模型后重新做强制前缀和逐步一致性实验。逐位一致的结论限于实测环境和参照解码器。

### 零拟合四终点规则的最小接口

单独复制 opd/coverage_reference.py 即可使用，只依赖 PyTorch。以下假设已有按有效生成位置输出的未归约 KL，批次中所有回答都使用同一个预抽上限。用独立的随机流生成一次共享均匀数，先选上限、再在线采样。将自然 EOS 计入有效位置。输入矩阵只含回答部分，右侧至少填充至本次上限。

```python
from opd.coverage_reference import sample_stop, loss

stop = sample_stop(shared_uniform)
per_position_kl, response_mask = rollout_and_score(stop)
objective = loss(per_position_kl, response_mask, stop)
objective.backward()
```

示例中的 rollout_and_score 由训练器提供。多卡时将相同的 stop 送到所有数据并行进程，传入 process_group 来全局归约计数。若训练器对参数梯度取均值，另传 average_gradients=True。若各进程梯度已经求和，保留默认值。返回的标量是本进程训练贡献，记录全局 KL 时需匹配归约方式。不要在外层再除以已见位置数。

上述参考实现只对应 256 上限、四倍权重、期望 178.205 轮的特例。传入 `balanced=True` 可使用最后两行的最小平方和投影。训练代码按打包位置直接算系数。测试在 19 类小词表上逐分支用 FP64 自动微分核验，并独立模拟两卡计数及梯度归约。真实 Qwen3 的 BF16 结果以 unit_integral_gsm.json、unit_integral_math.json 和 pairs_unit.json 为准。

### 给每个已见 token 保留最低权重

`opd/positive.py` 只用 Python 标准库即可规划任意上限、单位置上限和最低比例。给定终点后只需已见长度，可复用同一份逐位置 KL。例子使用 4/17 的保底比例，生成函数仍由训练器提供。

```python
from opd.positive import plan, select, token_weights

rows = plan(256, 4.0, 178.20525122407508, 4 / 17)
row = select(rows, shared_uniform)
per_position_kl, response_mask = rollout_and_score(row.cut)
visible_lengths = response_mask.sum(-1).tolist()
w = token_weights(row, visible_lengths)
valid = response_mask[:, :len(w)]
losses = per_position_kl[:, :len(w)].float().masked_fill(~valid, 0.)
objective = (losses * losses.new_tensor(w)).sum()
objective.backward()
```

例子假定单进程看到完整批次。多卡时各卡共同决定 row，按 row.terms 中的前缀分界全局求和每个已见前缀的有效数量，训练梯度使用求和归约。见 `opd/online.py` 的 `prefix_combination`。标签 positive 与 posmean 使用相同终点，后者直接平均已见位置。

### vLLM 迁移试验

训练环境仍为 reasoner。仅额外的外部引擎试验调用本机 `/home/czy/miniconda3/envs/vllm-20/bin/python`，其中 vLLM 0.23.0、PyTorch 2.11.0、Transformers 5.12.1、Triton 3.6.0。适配器通过本地 safetensors 按步覆盖，子进程使用独立的输出盘缓存和临时目录。每卡仅看到该卡，禁用遥测和远端模型访问。三种方法和两种引擎均使用每卡 16 条提示的同步批，按相同起点轮换次序，每步导出与引擎调用均计时。跨引擎不做逐位相同的断言。权重刷新和可重复性对照在测试开始时执行。

原始试验的严格前缀检查曾失败，在 GSM8K 种子 4337 的第 5 个起点，看到早于两个终点的 token 分叉。最终程序保持逐项检查，记录外部引擎的所有不一致并保留计时。外部引擎性能和严格轨迹一致是两个指标。额外在该状态上每个上限重复生成 12 次，固定题目、采样种子和导出的适配器文件内容，每次更换引擎内编号。仅存逐题检查及摘要，不存解码文本。
