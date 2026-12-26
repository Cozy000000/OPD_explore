"""Subsets and two independent communication budgets."""
import unittest

from opd import runtime,directional as dp


class Directional(unittest.TestCase):
    def test_frontier(self):
        out=dp.run()
        self.assertEqual(out["autodiff"],100)
        self.assertEqual(dp.cost(512,1024,4096,151936,8,limit=395*1024-1),2097152)
        self.assertEqual(dp.cost(512,1024,4096,151936,8,limit=395*1024),2094096)
        self.assertEqual(dp.cost(512,1024,4096,151936,8),1735608)
        self.assertEqual(dp.price(512,1024,4096,151936,8),2097152)
        self.assertEqual(dp.price(512,1024,4096,151936,8,gamma=.5),1997752)
        self.assertEqual(dp.price(8192,1024,4096,151936,8),17992632)
        print({k:v for k,v in out.items() if k!="records"})
        doc=(runtime.PROJECT/"docs/directional.md").read_text()
        doc+="\n## 6. 数值复核\n\n"
        doc+=(f"使用 FP64 检验 {out['autodiff']} 组完整 softmax 的自动微分雅可比，并对各组位置的全部非空子集进行限制。"
              f"损失汇总取零行、单一和、全部位置、分组且含冗余行、仅第一位置这五种矩阵。"
              f"共 {out['checks']:,} 项秩符合公式，雅可比与解析式的最大绝对差为 {out['max_jacobian']:.3g}。"
              f"可节省回传时的正交复原最大相对误差为 {out['max_protocol']:.3g}。"
              f"在无损失和单一全批损失下，另把 {out['budgets']:,} 项发送限额、{out['prices']:,} 项价格的闭式解与全部子集枚举核对。\n\n"
              f"第 2 节反例的直线上取 65 点，最大梯度绝对值为 {out['stationary_line']:.3g}。"
              f"将第三行第二分量增加 0.0101 后，这些点的最小梯度二范数为 {out['perturbed']:.3g}。"
              "数值结果只核查雅可比、计算与反例，孤立性和通信下界仍需数学证明。详见[逐例记录](directional.json)和源码 opd/directional.py。\n")
        runtime.save("next/directional.json",out)
        runtime.save_text("next/directional.md",doc)
