"""CPU algebra checks for the fixed-head comparison between KL directions."""
import unittest

from opd import runtime
from opd.kl_orientation import cases,dimensions,experiment,leading_bits


class Orientation(unittest.TestCase):
    def test_endpoints(self):
        n=8192
        self.assertEqual(dimensions(n,1024,4096,0),(n*1024,2*n*1024))
        self.assertEqual(dimensions(n,1024,4096,n),(n*1025,n*2049))
        for batch,d,t,v,ell in cases():
            x,y=dimensions(batch,d,t,ell)
            self.assertEqual(x,min(t*batch,d*batch+ell))
            self.assertEqual(y,min(t*batch,2*d*batch+ell))
            self.assertLessEqual(x,y)
            eps=2.**-14
            for a in (0,1,eps,eps**.5,.125):
                high=leading_bits(batch,d,t,ell,a,eps)
                import math
                c=math.log2(max(eps,a)/eps)
                if t<=d:
                    sent=batch*t*14
                elif t<=2*d:
                    sent=batch*t*c+(batch*d+ell)*(14-c)
                else:
                    sent=(batch*d+ell)*14+batch*d*c
                self.assertAlmostEqual(sent,high)
                self.assertLessEqual(14*x,high)
                self.assertLessEqual(high,14*y)

    def test_experiment(self):
        import torch
        torch.set_num_threads(1)
        record=experiment()
        from opd.teacher_only import evaluate
        one=record["oneway"]=evaluate()
        self.assertEqual(len(one["stack"]),len(list(cases())))
        self.assertEqual(len(one["tests"]),432)
        self.assertLess(one["max_error"],1.e-11)
        self.assertLess(one["max_ratio"],100.)
        for item in one["tests"]:
            n,d,t,_,k=item["case"]
            import math
            levels=-math.log2(item["eps"])
            coarse=math.log2(max(1.,item["alpha"]/item["eps"]))
            self.assertAlmostEqual(item["bits"],n*t*coarse+min(n*t,n*d+k)*(levels-coarse))
        print("One-way",len(one["stack"]),len(one["tests"]),one["max_error"],one["max_ratio"])
        self.assertEqual(len(record["ranks"]),4*len(list(cases())))
        self.assertEqual(len(record["coarse"]),432)
        self.assertLess(record["max_auto"],1.e-11)
        self.assertLess(record["exact"],1.e-11)
        self.assertLess(record["max_ratio"],100.)
        counts=[len(record[x]) for x in ("ranks","auto","coarse")]
        print(counts,record["exact"],record["max_auto"],record["max_ratio"])
        runtime.save("next/kl_orientation.json",record)
        doc=(runtime.PROJECT/"docs/kl_orientation.md").read_text().replace("](proof.md)","](frozen_head.md)")
        doc+=("\n## 6. 数值复核\n\n"
           f"对 {counts[0]:,} 个小矩阵与系数组合，原始和按比例还原的混合矩阵均得到预测秩。"
           "系数取 0、1/256、1/8 和 1，内容包括空聚合、单组及多组损失和逐位置可逆聚合。"
           f"FP64 通信协议同直接 KL 梯度和损失的最大绝对差为 {record['exact']:.3g}。"
           f"{counts[1]} 组独立自动微分基准直接从两个 KL 的定义建立标量，混合导数最大差为 {record['max_auto']:.3g}。\n\n"
           f"另对 {counts[2]} 组联合变化的系数和网格做了粗细量化实验。名义细步长取二的负 6、10、14、18、22、26 次幂，"
           "反向权重分别取其 0、1/2、1、2 次幂，三个维度区间均覆盖。"
           f"所求全部输出的最大逐元素误差除以名义步长，实测最大为 {record['max_ratio']:.4g}。"
           "这是对 O(ε) 近似的数值检查。若要求误差严格小于 ε，还应按具体权重和输入范围减小步长。"
           "JSON 中的 bits 是理论主项，程序没有对离散消息做实际熵编码。"
           "见[逐例数据](kl_orientation.json)和源码 opd/kl_orientation.py。\n\n"
           f"对单向协议，{len(one['stack']):,} 组独立小矩阵中，多个学生查询堆叠得到的评价矩阵均满列秩。"
           f"直接计算、分解重建和精确解码的最大绝对差为 {one['max_error']:.3g}。"
           f"另取 {len(one['tests']):,} 条量化后的单向消息，每条重用在三个学生输入上。"
           f"最大绝对差与细网格标称步长之比至多 {one['max_ratio']:.4g}。"
           "见 opd/teacher_only.py。这里的有限查询没有验证任意随机协议的下界。\n")
        runtime.save_text("next/kl_orientation.md",doc)
