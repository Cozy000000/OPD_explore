"""Verify the student-input Jacobian and the bidirectional bounds for public replicas."""
import unittest

from opd import runtime, mirrored


class Copies(unittest.TestCase):
    def test_ranks(self):
        from opd.study_check import check_mirrored
        result=mirrored.run()
        self.assertEqual(result["ranks"],2208)
        self.assertLess(result["decode_error"],1.e-11)
        self.assertGreater(result["min_gap"],1.e-9)
        d=1024
        for n in range(1,1500):
            args=n,d,4096,151936,8
            first,last=mirrored.limits(*args)
            self.assertEqual(sum(first)>sum(last),n>=395)
            self.assertEqual(sum(last)<4096*n,n>=592)
            self.assertEqual(first[0]==d*n,n<=1194)
            self.assertIsNone(mirrored.reply(*args,limit=first[0]-1))
        print(check_mirrored(lambda tag:result))
        print({k:v for k,v in result.items() if k not in ("records","examples")})
        intro=(runtime.PROJECT/"docs/mirrored.md").read_text()
        report=(f"\n## 5. 数值核查\n\n"
                f"对 {result['shapes']} 组小尺寸分别使用反向权重 0、1/8、1/2 和 1。"
                f"共核对 {result['jacobians']} 组学生状态到输出头梯度的雅可比，四类导数合计 {result['ranks']:,} 个秩。"
                f"解析矩阵与 FP64 自动微分的最大绝对差为 {result['jacobian_error']:.3g}。最小的非零奇异值与当例最大值的比值为 {result['min_gap']:.3g}。"
                f"从 B 梯度和 A 梯度的核空间坐标复原 A 梯度，最大绝对差为 {result['decode_error']:.3g}。"
                f"枚举位置个数后，核对了 {result['budgets']:,} 个硬发送限额与 {result['prices']:,} 个加权成本。"
                "这些检查仅验证有限样例中的代数与公式。详见[数值记录](mirrored.json)和源码 opd/mirrored.py。\n")
        runtime.save("next/mirrored.json",result)
        runtime.save_text("next/mirrored.md",intro+report)
