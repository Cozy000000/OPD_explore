"""Return-link dimensions and a direct sum with changing parameters."""
import unittest

from opd import runtime,repeated


class Repeated(unittest.TestCase):
    def test_return_and_history(self):
        d=repeated.run()
        nr,ns=len(d["rows"]),len(d["sequence"])
        self.assertEqual((nr,ns),(1485,38))
        self.assertEqual(d["thresholds"][1]["first_return"],395)
        self.assertEqual(d["thresholds"][1]["first_total"],592)
        self.assertEqual(d["thresholds"][1]["cases"]["512"],[2097152,1735608,2097152])
        self.assertEqual({row["mode"] for row in d["sequence"]},{"frozen","A","B","both","dense"})
        self.assertTrue(all(x["upper"]==0. and x["lower"]>0 for x in d["sequence"] if x["mode"]!="frozen"))
        runtime.save("next/repeated.json",d)
        print(nr,ns,[(x["rank"],x["first_return"],x["first_total"]) for x in d["thresholds"]])
        doc=(runtime.PROJECT/"docs/repeated.md").read_text()
        doc+=("\n## 3. 数值复核\n\n"
            f"回传方向在 {nr:,} 组小矩阵和输出要求下各检验一次带批量 KL 和一次不带 KL 的雅可比秩，"
            f"共 {2*nr:,} 项均与解析式相同。覆盖最窄的充分条件 M=d+r。\n\n"
            f"另对 {ns} 组三步调用，通过自动微分计算整个连续状态递推的混合矩阵及逐步输出对教师输入的雅可比。"
            "各步输入不同。所有可训练头按当前梯度和指数二阶矩更新，平方根内加 0.01 保持光滑。"
            "实测两种秩分别等于相应三个单次代价的和。输出对未来输入的导数全为零，训练头时过去输入对以后输出均有非零影响。"
            "这项检查只覆盖给定小矩阵和三步更新。源码见 opd/repeated.py 和 tests/repeated.py，"
            "数据见[逐例记录](repeated.json)。\n")
        runtime.save_text("next/repeated.md",doc)
