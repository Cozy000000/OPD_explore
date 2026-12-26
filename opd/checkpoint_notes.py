"""Checkpoint-specific certification of exact real-coordinate counts."""
from . import checkpoint,runtime
from .accum_notes import table


def short(rows,tab):
    if not rows:
        return []
    names={"Qwen3-0.6B":"0.6B","Qwen3-4B-Instruct-2507":"4B-Instruct-2507",
           "Qwen3-8B":"8B","Qwen3-14B":"14B"}
    lines=[]
    for z in rows:
        lines.append([names[z["teacher"]],names[z["student"]],str(z["size"]),str(z["prime"]),str(z["det"]),
                      str(z["reverse"]),str(z["teacher_only"]),str(z["forward"])])
    return ["## 在实际 Qwen3 输出头上检验通信下界",
        "逐一读取本机四个检查点的冻结输出头，将 BF16 位型当作精确的二进制有理数。四个组合的行列式在所列素数下均非零。后面三列列出每个位置只恢复隐梯度时需要的最少连续实坐标。反向列也适用于含严格正反向 KL 分量的混合损失，单向指只许教师发送的反向目标。纯正向的两种代价相同。",
        tab(["教师","学生","矩阵阶数","素数","行列式余数","反向交互","反向单向","正向"],lines),
        "这去掉了上述冻结头结论对随机权重的依赖。连续输入、已知头、精确实数运算等假设仍然保留。不能从表中推出 BF16 网络载荷的下界，也未验证更新后的可训练头。"
        "[逐项证明和复核方法](checkpoint_ranks.md) · [哈希与主元](checkpoint/summary.json)"]


def article(rows):
    proof=(runtime.PROJECT/"docs/checkpoint.md").read_text().replace("](proof.md)","](frozen_head.md)")
    checks=checkpoint.aggregate()["tensors"]
    return "\n\n".join([proof,*short(rows,table)[:3],
        "相同头在两次配对时均核对原始字节的 SHA-256。8B、14B 使用独立输出头，0.6B 和 4B-Instruct-2507 使用绑定嵌入。记录涵盖全部 151,936 行。输入配置和张量位置见[预设方案](checkpoint/protocol.json)。",
        table(["模型","输出头原始字节 SHA-256"],[[k,"\x60"+v+"\x60"] for k,v in sorted(checks.items())]),
        "独立核验脚本可核对主元乘积、行交换和报告数值。重新计算矩阵需要原始权重。为避免复制整套模型，归档只保留记录和复算代码。",
        "在源码根目录运行以下命令，可检查所有 BF16 位型、对照标量整数消元并从原权重重算四个矩阵。",
        "\x60\x60\x60bash\n/home/czy/miniconda3/envs/reasoner/bin/python -B -m unittest -v tests.checkpoints.Heads.test_0binary tests.checkpoints.Heads.test_0matrix tests.checkpoints.Heads.test_3recompute\n\x60\x60\x60",
        "[检验记录](checkpoint/summary.json) · [混合 KL 证明](kl_orientation.md) · [冻结头通用证明](frozen_head.md)"])+"\n"
