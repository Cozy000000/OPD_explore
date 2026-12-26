"""Numerical checks on every live token and all LoRA parameters, not timing."""
import os
import unittest

import torch

from opd import runtime
from opd.loss import evaluate
from opd.measure import deviation
from opd.models import GraphSampler, Questions, hidden, load_model, lora_parameters


def autograd_reference(xs, xt, ws, wt):
    # The dense FP32 graph is independent across tokens. Limit its scratch
    # space by processing 512 rows, always retaining all V classes per row.
    s_head, t_head = ws.float(), wt.float()
    losses, dx = [], []
    for x, y in zip(xs.split(512), xt.split(512)):
        x = x.detach().float().requires_grad_()
        logp = (x @ s_head.T).log_softmax(-1)
        logq = (y.float() @ t_head.T).log_softmax(-1)
        loss = torch.nn.functional.kl_div(logq, logp, log_target=True, reduction="sum")
        dx.append(torch.autograd.grad(loss, x)[0])
        losses.append(loss.detach())
    return torch.stack(losses).sum(), torch.cat(dx)


class FullBatch(unittest.TestCase):
    def test_full_real_batches(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.cuda.set_device(0)
        runtime.check_space()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        deterministic = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, deterministic)
        torch.use_deterministic_algorithms(True)
        q = Questions()
        teacher = load_model(runtime.TEACHER)
        results = []
        for seed in (7, 13, 37):
            student = load_model(runtime.STUDENT, True, seed)
            sampler = GraphSampler(student, 32, q.max_prompt)
            sampler.capture()
            batch = q.batch(q.order(seed, 32))
            traj = sampler.generate(*batch, 10000*seed)
            inputs = traj.inputs()
            params = lora_parameters(student)
            xs = hidden(student, inputs)
            with torch.no_grad():
                xt = hidden(teacher, inputs)
            ws, wt = student.lm_head.weight, teacher.lm_head.weight
            ref_loss, ref = autograd_reference(xs, xt, ws, wt)
            n = len(xs)
            def pullback(dx):
                grad = torch.autograd.grad(xs, params, (dx/n).bfloat16(), retain_graph=True)
                return torch.cat([g.reshape(-1) for g in grad])
            ref_lora = pullback(ref)
            repeat = deviation(pullback(ref), ref_lora)
            for method, c in [("fused_tokens", 2048), ("fused_cov", 16384),
                              ("fused_cov_comp", 16384), ("fused_recompute", 16384),
                              ("liger_fp32", 1)]:
                loss, dx = evaluate(xs, xt, ws, wt, method=method, chunk=c)
                rec = dict(seed=seed, method=method, n=n, chunk=c,
                           mean_kl=loss.item()/n, mean_abs_delta=abs((loss-ref_loss).item())/n,
                           hidden=deviation(dx, ref), lora=deviation(pullback(dx), ref_lora),
                           repeat_reference=repeat)
                results.append(rec)
                print(seed, n, method, rec["hidden"]["rel_l2"], rec["lora"]["rel_l2"],
                      "repeat", repeat["rel_l2"], flush=True)
            runtime.save("full_batch_accuracy.json", results)
            del sampler, student, xs, xt, params
        for r in results:
            with self.subTest(seed=r["seed"], method=r["method"]):
                self.assertLess(r["mean_abs_delta"], 1e-4)
                for metric in ("hidden", "lora"):
                    self.assertLess(r[metric]["rel_l2"], .01)
                    self.assertGreater(r[metric]["cosine"], .9999)
