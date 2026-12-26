"""Trainable output heads with a forward component."""
import unittest

from opd import runtime,tilt


class Costs(unittest.TestCase):
    def test_costs(self):
        x=tilt.run()
        self.assertEqual(x["autodiff"],620)
        self.assertEqual(x["ranks"],3100)
        self.assertEqual(x["branch_checks"],106260)
        examples=[]
        for n,tgt in ((395,1617920),(396,1619001),(512,1739641),(8192,9726841)):
            args=n,1024,4096,151936,8
            f=tilt.forward(*args)
            one=tilt.forward(*args,oneway=True)
            r=tilt.rev.price(*args,kl=True)
            self.assertEqual(f,tgt)
            self.assertEqual(one,n*4096)
            examples.append(dict(n=n,forward=f,positive=r,oneway=one))
        x["examples"]=examples
        from opd.study_check import check_tilt
        print(check_tilt(lambda k:x))
        print({k:v for k,v in x.items() if k not in ("records","charts")})
        doc=(runtime.PROJECT/"docs/tilt.md").read_text()+"\n## 6. 数值核查\n\n"
        doc+=(f"FP64 使用 {x['shapes']} 组尺寸、5 类输出、4 个反向权重 0、1/8、1/2、7/8。"
              f"共 {x['autodiff']} 组自动微分。正向比较标量化混合导数，其余比较给定位置组的教师雅可比。"
              f"每组检查无损失、求和、逐位置、含冗余的分组、仅首位置五种汇总。{x['ranks']:,} 项秩均吻合，"
              f"解析与自动微分的最大绝对差为 {x['max_matrix']:.3g}。另对 {x['branch_checks']:,} 个维数与输出组合核对分支最小值。\n\n"
              f"四种正向协议在一般 H、重复行和全零三类输入上共做 {len(x['charts'])} 次复原，两因子与隐梯度的最大绝对差为 {x['max_chart']:.3g}，"
              f"归一化基最大元素绝对值为 {x['max_coefficient']:.16g}。这些是小矩阵算术和秩验证，不能代替通信下界证明。"
              "源码为 opd/tilt.py，见[逐例记录](tilt.json)。\n")
        runtime.save("next/tilt.json",x)
        runtime.save_text("next/tilt.md",doc)
