"""Equal transient-memory ceilings and out-of-band CUDA launch counts."""
from collections import Counter
import unittest

import torch
from torch.profiler import profile, ProfilerActivity

from opd import runtime
from opd.loss import evaluate
from opd.measure import op_profile
from opd.models import GraphSampler, Questions, hidden, load_model


def count_launches(inputs, name, chunk):
    # Do not time profiler-instrumented runs. Keep only aggregates, not traces.
    evaluate(*inputs, method=name, chunk=chunk)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        evaluate(*inputs, method=name, chunk=chunk)
        torch.cuda.synchronize()
    cuda = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return dict(launch_count=len(cuda), top=Counter(e.name for e in cuda).most_common(12))


class MemoryControls(unittest.TestCase):
    @torch.no_grad()
    def test_equal_budgets(self):
        runtime.check_space()
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        q = Questions()
        student, teacher = load_model(runtime.STUDENT, True), load_model(runtime.TEACHER)
        sampler = GraphSampler(student, 32, q.max_prompt)
        sampler.capture()
        xs, xt = [], []
        order = q.order(7, 160)
        for i in range(5):
            batch = q.batch(order[32*i:32*(i+1)])
            inputs = sampler.generate(*batch, 2718+i).inputs()
            xs.append(hidden(student, inputs))
            xt.append(hidden(teacher, inputs))
            if sum(map(len, xs)) >= 8192:
                break
        data = (torch.cat(xs)[:8192], torch.cat(xt)[:8192],
                student.lm_head.weight, teacher.lm_head.weight)
        self.assertEqual(len(data[0]), 8192)
        rows = []
        for budget, token, vocab in [(420, 256, 2048), (1740, 1152, 16384)]:
            for method, chunk in [("fused_tokens", token), ("fused_cov", vocab)]:
                rec = op_profile(data, method, chunk, warmup=20, steps=100)
                rec["budget_mib"] = budget
                rows.append(rec)
                print(method, chunk, rec["ms"], rec["peak_mib"], flush=True)
                runtime.save("memory_controls.json", rows)
                self.assertLessEqual(rec["peak_mib"], budget)
                self.assertLess(abs(rec["mean_kl"] - rows[0]["mean_kl"]), 1.e-4)
        counts = {method: count_launches(data, method, chunk)
                  for method, chunk in [("fused_tokens", 2048), ("fused_cov", 16384),
                                        ("fused_recompute", 16384)]}
        runtime.save("launch_counts.json", counts)
