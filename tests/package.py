"""Make a local, self-verifying copy with results and scripts but no datasets or weights."""
from pathlib import Path
import hashlib
import json
import os
import unittest
import zipfile

from opd import runtime
from opd.study_check import check


NOTE="""# OPD 双卡研究包

先看 next/START_HERE.md、next/research_brief.md 或用浏览器打开 next/report.html。后者可离线阅读和调整图上的参数。英文研究草稿在 next/paper_draft.pdf 和 next/paper_draft.md，实际梯度累积训练在 next/accum_training.md，两两独立的计划上限与步时见 next/cap_training.md，96 次独立复验见 next/replication_training.md，LoRA 重放与双块累加在 next/atomic_replay.md，数学细节在 next/proof.md，原始配对与训练摘要在 next 下。固定检查点的冻结头检验见 next/checkpoint_ranks.md。可训练输出头的独立通信研究在 next/head_draft.pdf、next/head_communication.md 、next/precision.md、next/kl_orientation.md、next/kl_experiments.md、next/repeated.md、next/directional.md、next/mirrored.md、next/replica_training.md、next/contraction_training.md、next/tilt.md、next/length_sensitivity.md、next/head_experiments.md、next/stream_training.md、next/dual_training.md、next/width_training.md 和 next/forward_training.md。第一轮投影审计报告位于 report.md。

在解压目录运行 python -B verify.py 可以检查包内文件的 SHA-256，独立复算逐位一致的训练步数、各组速度、逐种子验证损失、答题计数、分支 MSE 和九组 22 项符号检验的分组与合并校正，以及 KL 方向的 8 项检验、分层累积步时的 4 项检验、有上限的配对实验中的 8 项检验、复验的 4 项准确率和 8 项计时检验、按位置分工的 8 项检验、提前计算正向 KL 的 8 项检验和延长生成的 6 项检验。只依赖 Python 3.11 标准库。核验读取数值记录，包括行交换和主元。复算实际输出头的整张乘积矩阵或重新推理均需要本地权重。

目录 source 包含实验代码、命令、第三方源码和对应许可证。完整 GPU 复跑需要自备本地模型与数据，并根据机器修改路径。此包保留结果文件中的本机路径、版本信息和设备描述，省略数据集原文文件、模型权重、LoRA 权重和缓存。next/audit.json 中包含原服务器文件的校验值，MANIFEST.json 只覆盖打包后的内容。
"""


def inventory():
    result={}
    for name in ("opd","paper","tests","docs","third_party"):
        for src in (runtime.PROJECT/name).rglob("*"):
            if src.is_file() and (src.suffix in (".py",".md",".json") or src.name=="LICENSE"):
                result["source/"+str(src.relative_to(runtime.PROJECT))]=src
    result["source/README.md"]=runtime.PROJECT/"README.md"
    result["verify.py"]=runtime.PROJECT/"opd/study_check.py"
    for src in runtime.ROOT.glob("*"):
        if src.is_file() and src.suffix in (".json",".md"):
            result[src.name]=src
    for src in (runtime.ROOT/"next").rglob("*"):
        if not src.is_file() or src.suffix not in (".py",".json",".md",".pdf",".png",".csv",".tex",".html"):
            continue
        path=src.relative_to(runtime.ROOT)
        if "adapters" in path.parts or "__pycache__" in path.parts:
            continue
        result[str(path)]=src
    return result


class Bundle(unittest.TestCase):
    def test_export(self):
        runtime.check_space()
        root=runtime.ROOT
        audit=json.loads((root/"next/audit.json").read_bytes())
        members=inventory()
        self.assertIn("next/research_brief.md",members)
        self.assertIn("next/START_HERE.md",members)
        self.assertIn("next/length_sensitivity.md",members)
        self.assertIn("next/answer_length/summary.json",members)
        self.assertIn("next/report.html",members)
        self.assertIn("next/paper_draft.pdf",members)
        self.assertIn("next/head_draft.pdf",members)
        self.assertIn("next/precision.json",members)
        self.assertIn("next/precision.md",members)
        self.assertIn("next/kl_orientation.md",members)
        self.assertIn("next/checkpoint_ranks.md",members)
        self.assertIn("next/checkpoint/summary.json",members)
        self.assertIn("next/kl_orientation.json",members)
        self.assertIn("next/repeated.json",members)
        self.assertIn("next/repeated.md",members)
        self.assertIn("next/head_communication.md",members)
        self.assertIn("next/head_experiments.md",members)
        self.assertIn("next/stream_training.md",members)
        self.assertIn("next/dual_training.md",members)
        self.assertIn("next/width_training.md",members)
        self.assertIn("next/widths/summary.json",members)
        self.assertIn("next/forward_training.md",members)
        self.assertIn("next/targets/summary.json",members)
        self.assertIn("next/directional.md",members)
        self.assertIn("next/tilt.md",members)
        self.assertIn("next/mirrored.md",members)
        self.assertIn("next/replica_training.md",members)
        self.assertIn("next/replica/summary.json",members)
        self.assertIn("next/contraction_training.md",members)
        self.assertIn("next/contraction/summary.json",members)
        self.assertIn("next/dual/summary.json",members)
        self.assertIn("next/stream/summary.json",members)
        self.assertIn("next/stream/seeds.csv",members)
        self.assertIn("next/kl_experiments.md",members)
        self.assertIn("next/directions/summary.json",members)
        self.assertIn("next/accum_train/summary.json",members)
        self.assertIn("next/accum_training.md",members)
        self.assertIn("next/caps/summary.json",members)
        self.assertIn("next/atomic/summary.json",members)
        self.assertIn("next/atomic_replay.md",members)
        self.assertIn("next/cap_training.md",members)
        self.assertIn("next/replication_training.md",members)
        self.assertIn("next/replication/summary.json",members)
        self.assertIn("next/paper_draft.md",members)
        self.assertIn("next/audit.json",members)
        self.assertFalse(any("../" in k or k.startswith("/") for k in members))
        self.assertFalse(any(x.is_symlink() for x in members.values()))
        for key,h in audit["source_sha256"].items():
            self.assertEqual(runtime.digest(members["source/"+key]),h)
        for key,h in audit["output_sha256"].items():
            if "next/"+key in members:
                self.assertEqual(runtime.digest(members["next/"+key]),h)
        self.assertLess(runtime.bytes_used()+sum(x.stat().st_size for x in members.values())+10000000,
                        runtime.LIMIT)
        prefix="OPD-study/"
        out=root/"OPD-study.zip"
        tmp=out.with_suffix(f".{os.getpid()}.tmp")
        index={}
        try:
            with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
                for key in sorted([*members,"START.md"]):
                    data=NOTE.encode() if key=="START.md" else members[key].read_bytes()
                    index[key]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
                    z.writestr(prefix+key,data)
                z.writestr(prefix+"MANIFEST.json",json.dumps(index,sort_keys=True,indent=1))
            with zipfile.ZipFile(tmp) as z:
                def get(path):
                    return z.read(prefix+path)
                self.assertEqual(len(z.infolist()),len(index)+1)
                lines=check(get,json.loads(get("MANIFEST.json")))
                print("\n".join(lines),flush=True)
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)
        runtime.save_text("OPD-study.zip.sha256",runtime.digest(out)+"  "+out.name+"\n")
        print(f"Verified {out}  {len(index)} files  {out.stat().st_size:,} bytes",flush=True)
