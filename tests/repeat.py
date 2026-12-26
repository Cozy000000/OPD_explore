"""Check seed repeatability across independent optimizer initialization on the GPU."""
import os
import unittest

import torch

from opd import runtime
from opd.analysis import read
from opd.distributed import launch
from opd.online import Online
from opd.online_run import draw_id
from opd.long_run import checksum_state


def repeat(rank):
    torch.use_deterministic_algorithms(True)
    t=Online(rank,"fast","packed")
    rows=[]
    for seed in (7,401,7,401):
        t.reset(seed)
        order=t.data.order(seed,32*3)
        trial=[]
        for j in range(3):
            rec,_=t.update("full",order[32*j:32*j+32],draw_id(seed,j))
            trial.append(dict(seed=seed,state=checksum_state(t),tokens=rec["tokens"],
                              ids=[g["ids_sha256"] for g in rec["gpus"]]))
        t.check_replica()
        rows.append(trial)
    if rank==1:
        runtime.save("next/determinism.json",rows)


class Checks(unittest.TestCase):
    def test_reinit(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        launch(repeat)
        records=read("next/determinism.json")
        self.assertEqual(records[:2],records[2:])
        self.assertNotEqual(records[0],records[1])
