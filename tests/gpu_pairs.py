"""Read-only device telemetry for the three two-rank jobs, saved once."""
from datetime import datetime, timezone
import subprocess
import time
import unittest

from opd import gpu_pairs as g, runtime


class Concurrent(unittest.TestCase):
    def test_observe(self):
        mapping=g.mapping()
        if not (g.ROOT/"parallel_observation.json").exists():
            samples=[]
            for i in range(3):
                if i:
                    time.sleep(1.)
                now=datetime.now(timezone.utc).isoformat(timespec="seconds")
                cmd=["nvidia-smi","-i","0,1,2,3,4,5",
                     "--query-gpu=index,uuid,pci.bus_id,memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"]
                out=subprocess.check_output(cmd,timeout=15,text=True)
                rows=[]
                for line in out.strip().splitlines():
                    j,u,b,m,v=[x.strip() for x in line.split(",")]
                    rows.append(dict(physical=int(j),uuid=u.removeprefix("GPU-"),
                                     pci=b,mib=int(m),utilization=int(v)))
                self.assertEqual([x["physical"] for x in rows],list(range(6)))
                self.assertEqual([x["uuid"] for x in rows],sum(mapping.values(),[]))
                samples.append(dict(utc=now,cards=rows))
                print(now,[(x["mib"],x["utilization"]) for x in rows],flush=True)
            self.assertTrue(any(all(x["mib"]>8192 for x in t["cards"]) for t in samples))
            runtime.save("next/parallel_observation.json",dict(mapping=mapping,samples=samples,
                         note="Three snapshots only, not time-averaged utilization. Each job uses two GPUs."))
        print(g.verify()["environments"],flush=True)
