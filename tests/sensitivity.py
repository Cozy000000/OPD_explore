"""Isolate how a shadow FP32 backbone propagates the same BF16 adjoints."""
import os
import unittest

import torch

from opd import runtime
from opd.models import GraphSampler, Questions, hidden, load_model, lora_parameters
from opd.loss import evaluate
from opd.measure import deviation
from tests.full_batch import autograd_reference


class BackwardSensitivity(unittest.TestCase):
    def test_shadow_vjp(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        runtime.check_space()
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        torch.use_deterministic_algorithms(True)
        seed = 13
        q = Questions()
        t = load_model(runtime.TEACHER)
        s = load_model(runtime.STUDENT, True, seed)
        sampler = GraphSampler(s, 32, q.max_prompt)
        sampler.capture()
        traj = sampler.generate(*q.batch(q.order(seed, 32)), seed * 10000)
        inputs = traj.inputs()
        with torch.no_grad():
            x = hidden(s, inputs)
            y = hidden(t, inputs)
        self.assertEqual(len(x), 4815)
        _, ref = autograd_reference(x, y, s.lm_head.weight, t.lm_head.weight)
        grads = dict(reference=ref)
        for method, size in [("fused_tokens", 2048), ("fused_cov", 16384),
                             ("fused_cov_comp", 16384), ("liger_fp32", 1)]:
            _, grads[method] = evaluate(x, y, s.lm_head.weight, t.lm_head.weight,
                                        method=method, chunk=size)
        wire = {k: (g/len(g)).bfloat16() for k, g in grads.items()}
        del sampler, t, y
        # Same input IDs, same trained values, different precision in the
        # student's computation. Do not call this a method speed measurement.
        s.float()
        params = lora_parameters(s)
        h = hidden(s, inputs)
        self.assertEqual(h.dtype, torch.float32)
        def vjp(dx):
            grad = torch.autograd.grad(h, params, dx.float(), retain_graph=True)
            return torch.cat([g.flatten() for g in grad])
        lora = vjp(wire["reference"])
        rows = {}
        for method, grad in list(wire.items())[1:]:
            rows[method] = dict(
                gradient_delta=deviation(grads[method], ref),
                wire_delta=deviation(grad, wire["reference"]),
                changed_coordinates=int((grad != wire["reference"]).sum()),
                all_coordinates=grad.numel(),
                shadow_lora=deviation(vjp(grad), lora))
            print(method, rows[method]["shadow_lora"], flush=True)
        runtime.save("shadow_vjp.json", dict(seed=seed, tokens=len(h), comparisons=rows))
        for row in rows.values():
            self.assertLess(row["shadow_lora"]["rel_l2"], .01)
            self.assertGreater(row["shadow_lora"]["cosine"], .9999)
