"""Two-GPU contract used by the distributed integration tests."""

import os
import unittest

import torch
from opd import runtime


class Devices(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2, "two accessible CUDA devices required")
    def test_bf16_peer_copy(self):
        print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))
        for rank in (0, 1):
            props = torch.cuda.get_device_properties(rank)
            print(rank, props.name, props.total_memory // 2**20, "MiB", props.uuid)
            self.assertGreaterEqual(props.major, 8)
            self.assertTrue(torch.cuda.can_device_access_peer(rank, 1 - rank))
        x = torch.arange(32, device="cuda:0", dtype=torch.bfloat16)
        y = x.to("cuda:1")
        torch.testing.assert_close(y.to("cuda:0"), x)
        self.assertTrue(torch.distributed.is_nccl_available())
        self.assertEqual(runtime.digest(runtime.STUDENT / "tokenizer.json"),
                         runtime.digest(runtime.TEACHER / "tokenizer.json"))
        runtime.save("device_test.json", runtime.manifest())


if __name__ == "__main__":
    unittest.main()
