"""Small CPU tests of the trainable-head communication extension."""
import unittest

from opd import runtime,head_theory as h


class Head(unittest.TestCase):
    def test_0boundaries(self):
        for r in (1,8,64,128,1024):
            for n in (128,512,592,1024,8192):
                for mode in h.MODES:
                    def cost(flag):
                        return h.cost(n,1024,4096,151936,r,mode,flag)
                    self.assertTrue(cost(False)<=cost(True)<=min(4096*n,cost(False)+1))
                    self.assertGreaterEqual(cost(False),2048*n)
        self.assertEqual(h.cost(8192,1024,4096,151936,8,"dense"),4096*8192)
        self.assertEqual(h.cost(8192,1024,4096,151936,8),2*8192*1024+8*(151935-8))
        with self.assertRaises(ValueError):
            h.cost(2,2,7,8,1,"both")

    def test_1numeric(self):
        d=h.verify()
        print({k:v for k,v in d.items() if k not in ("details","qwen","failures","autodiff")},flush=True)
        if d["failures"]:
            print("failed",len(d["failures"]),d["failures"][:4],flush=True)
        runtime.save(h.OUT,d)
        self.assertFalse(d["failures"][:2])
        self.assertLess(d["max_auto"],1.e-11)
        self.assertLess(d["max_reconstruction"],1.e-10)
        self.assertEqual(len(d["autodiff"]),20)
        self.assertEqual(set(d["strata"]),set(h.MODES))
        self.assertGreater(d["cases"],500)
        print("Threshold",[(x["r"],x["first_saving"]) for x in d["qwen"] if x["n"]==8192],flush=True)
