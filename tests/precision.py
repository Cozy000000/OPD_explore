"""Small independent checks of the randomized lower bound argument."""
import unittest

from opd import runtime,precision as p
from opd.head_theory import cost


class Bounds(unittest.TestCase):
    def test_precision(self):
        record=p.summarize()
        predicted=[cost(1,2,5,16,1,"frozen",bool(k)) for k in (0,1)]
        self.assertEqual(predicted,[4,5])
        for row in record["records"]:
            self.assertEqual(row["rank"],predicted)
            self.assertGreater(row["min_singular"],1.e-6)
            for g in row["grids"]:
                self.assertEqual(g["points"],g["side"]**2)
                self.assertAlmostEqual(g["tests"][-1]["correlation"],1.,places=11)
                self.assertLess(g["max_error"],1.e-12)
        self.assertEqual(record["grids"],15)
        self.assertEqual(record["tests"],105)
        self.assertLess(record["max_auto"],1.e-12)
        self.assertLess(record["max_gram"],1.e-7)
        self.assertLess(record["max_bound_excess"],1.e-7)
        text=(runtime.PROJECT/"docs/precision.md").read_text()
        text+=("\n## 4. 有限网格复核\n\n"
            "用 3 个固定种子的实际 softmax 验证。设 n 为 1、学生宽 2、教师宽 5、词表 16，冻结头。"
            "以隐状态、隐层梯度乘子、可选的 KL 乘子为学生变量，混合矩阵秩从 4 增为 5。"
            f"与独立自动微分的最大差为 {record['max_auto']:.3g}。"
            "再固定隐状态，取第一个 G 分量与 KL 构成局部二维教师坐标。通过牛顿迭代把目标坐标网格映射回真实教师隐状态。"
            f"恢复坐标的最大误差为 {record['max_chart']:.3g}。\n\n"
            "在这张局部坐标图上，两个学生乘子与两个坐标的内积给出二维傅里叶矩阵。"
            "设每边有 q 个点，N = q²。归一化矩阵 K 的元素是相位的复指数除以 N，理论上 N K* K = I。"
            f"共 {record['grids']} 个网格，q 从 2 到 32，归一化 Gram 矩阵与单位阵逐元素最大差为 {record['max_gram']:.3g}。"
            f"另测 {record['tests']} 组仅返回教师索引前 b 比特的协议，学生按记录自由选取最有利相位。"
            f"相位相关性超出理论上限 √(2^b/N) 的最大正量为 {record['max_bound_excess']:.3g}。"
            "这是特制的有限维代数核对。它不能检验任意协议、任意切片或固定误差下的真实链路开销。"
            "见[数值记录](precision.json)与源码 opd/precision.py。\n")
        runtime.save(p.PATH,record)
        runtime.save_text("next/precision.md",text)
        print({k:v for k,v in record.items() if k!="records"})
