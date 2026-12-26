"""Record an immutable identifier for each physical pair before parallel timing."""
import os
import unittest
import torch
from opd import runtime


class Hardware(unittest.TestCase):
    def test_pair(self):
        pair=os.environ["OPD_PAIR"]
        self.assertEqual(pair,os.environ["CUDA_VISIBLE_DEVICES"])
        self.assertIn(pair,("2,3","4,5"))
        self.assertEqual(torch.cuda.device_count(),2)
        for j in (0,1):
            self.assertTrue(torch.cuda.can_device_access_peer(j,1-j))
            self.assertEqual(torch.cuda.get_device_name(j),"NVIDIA A800-SXM4-80GB")
            self.assertGreater(torch.cuda.mem_get_info(j)[0],70*2**30)
        v=torch.arange(128,device="cuda:0",dtype=torch.bfloat16)
        torch.testing.assert_close(v.to("cuda:1").to("cuda:0"),v)
        spec=runtime.manifest()
        self.assertEqual(spec["physical_devices"],[int(i) for i in pair.split(",")])
        self.assertEqual(len({x["uuid"] for x in spec["gpus"]}),2)
        print(pair,spec["gpus"],flush=True)
        name="next/pair"+pair.replace(",","")+"_environment.json"
        if (runtime.ROOT/name).is_file():
            from opd.analysis import read
            self.assertEqual([g["uuid"] for g in spec["gpus"]],[g["uuid"] for g in read(name)["gpus"]])
        else:
            runtime.save(name,spec)
