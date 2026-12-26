import os
import unittest
import torch

from opd import audit, runtime
from opd.loss import reverse_kl, evaluate


class MathematicalAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fp64(self):
        results = dict(kl=audit.kl_grad_suite(), lora=audit.lora_suite(),
                       mixed=audit.rank_suite(), merge=audit.merge_suite())
        print(results, flush=True)
        if os.access(runtime.ROOT.parent, os.W_OK) or os.access(runtime.ROOT, os.W_OK):
            runtime.save("math.json", results)
        for errors in results["kl"]["errors"].values():
            self.assertLess(max(errors.values()), 1e-10)
        for err in (results["merge"], results["lora"], results["mixed"]["max_err"]):
            self.assertLess(err, 1e-10)
        self.assertFalse(results["mixed"]["failures"])

    def test_degenerate_and_masks(self):
        x = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
        y = torch.randn(4, 2, dtype=torch.float64)
        w = torch.randn(17, 3, dtype=torch.float64)
        v = torch.randn(17, 2, dtype=torch.float64)
        mask = torch.zeros(4, dtype=torch.bool)
        loss = reverse_kl(x, y, w, v, mask)
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.)
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
        # A constant teacher head is a counterexample to a universal lower bound.
        mat = audit.mixed_matrix(x.detach(), y, w, v[:1].expand_as(v), x.detach(), True)
        self.assertLess(mat.abs().max().item(), 1e-12)
        for tau in (0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                reverse_kl(x, y, w, v, temperature=tau)
        with self.assertRaises(ValueError):
            reverse_kl(x, y, w, v, mask.float())
        with self.assertRaises(ValueError):
            reverse_kl(x, y, w.requires_grad_(), v)
        w.requires_grad_(False)
        for method in ("tokens", "recompute", "cov"):
            for size in (1, 5, 33):
                loss, grad = evaluate(x, x, w, w, 1., method, size)
                self.assertLess(abs(loss.item()) + grad.abs().max().item(), 1e-12)

    def test_gradcheck(self):
        x, y, w, v = [torch.randn(*shape, dtype=torch.float64)
                      for shape in ((5, 3), (5, 7), (11, 3), (11, 7))]
        mask = torch.tensor([True, False, False, True, True])
        self.assertTrue(torch.autograd.gradcheck(
            lambda h: reverse_kl(h, y, w, v, mask, .7, chunk=4),
            (x.requires_grad_(),)))
