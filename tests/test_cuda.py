"""Actual cuBLAS, Triton and upstream integration checks on the two A800s."""
import unittest

import torch

from opd import runtime
from opd.gemm import product
from opd.loss import evaluate, reverse_kl


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime.check_space()
        torch.manual_seed(207)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def test_gemm(self):
        for i in range(min(2, torch.cuda.device_count())):
            with torch.cuda.device(i):
                for transposed in (True, False):
                    stream = torch.cuda.Stream()
                    with torch.cuda.stream(stream):
                        x = torch.randn(131, 353, device="cuda", dtype=torch.bfloat16)
                        w = torch.randn(353, 59, device="cuda", dtype=torch.bfloat16)
                        y = product(x, w.T.contiguous() if transposed else w,
                                    transpose=transposed)
                        z = x.float() @ w.float()
                        torch.testing.assert_close(y, z, atol=3e-5, rtol=2e-5)

    def test_fused(self):
        stats = []
        for v, c, d, n in [(19, 7, 13, 21), (8333, 4096, 256, 119),
                            (151936, 16384, 1024, 23)]:
            for dtype in (torch.bfloat16, torch.float32):
                dev = dict(dtype=dtype, device="cuda")
                x = torch.randn(n, d, **dev)
                y = torch.randn(n, 2 * d, **dev)
                w = torch.randn(v, d, **dev) * d**-.5
                wt = torch.randn(v, 2 * d, **dev) * (2*d)**-.5
                tau = .73
                ref, dx = evaluate(x, y, w, wt, tau, "dense")
                for method in ("fused_cov", "fused_tokens", "fused_recompute", "liger_fp32"):
                    z, g = evaluate(x, y, w, wt, tau, method, c)
                    kl_err = abs(float(z - ref)) / n
                    rel = ((g - dx).norm() / dx.norm()).item()
                    cos = torch.nn.functional.cosine_similarity(g.flatten(), dx.flatten(), dim=0).item()
                    stats.append(dict(v=v, n=n, dtype=str(dtype), method=method,
                                      kl_err=kl_err, rel=rel, cos=cos))
                    self.assertLess(kl_err, 2e-5, stats[-1])
                    self.assertLess(rel, .01 if dtype == torch.bfloat16 else 1e-4, stats[-1])
                    self.assertGreater(cos, .9999, stats[-1])
        runtime.save("cuda_numerics.json", stats)
        print("Worst gradient relL2", max(r["rel"] for r in stats))

    def test_scaled_mask(self):
        for mode in ("fused_cov", "fused_tokens"):
            x, y, ws, wt = [torch.randn(*s, device="cuda") for s in
                            ((3, 11, 4), (3, 11, 7), (127, 4), (127, 7))]
            mask = torch.rand(3, 11, device="cuda") < .7
            x.requires_grad_()
            args = (x, y, ws, wt, mask, .91)
            grads = []
            for method in ("dense", mode):
                obj = reverse_kl(*args, method=method, chunk=43)
                grads.append(torch.autograd.grad(-.4 * obj, x)[0])
            torch.testing.assert_close(*grads, rtol=4e-5, atol=1e-6)
