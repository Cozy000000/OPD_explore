"""Record the prompt-release correction made before the first calibration or trial."""
import hashlib
import unittest

from opd import runtime,stream_plan as p
from opd.analysis import read


class Review(unittest.TestCase):
    def test_prompt_release(self):
        entry="opd/stream_model.py"
        source=(runtime.PROJECT/entry).read_text()
        prior=source.replace(
            "        # Cut zero is the prompt prefill. Withhold it in the replay control.\n"
            "        handle=None if delayed else dist.isend(header,0)\n",
            "        handle=dist.isend(header,0)\n").replace(
            "        if delayed:\n            handle=dist.isend(header,0)\n        cb.close(tr)\n",
            "        cb.close(tr)\n")
        self.assertNotEqual(source,prior)
        current=p.protocol()
        old_hash=hashlib.sha256(prior.encode()).hexdigest()
        self.assertEqual(old_hash,"4d63c1b4fc40b11e9bba9024e6a11cf93fa07170f07f2c1342cb0b89060eb906")
        original={**current,"code":{**current["code"],entry:old_hash}}
        info=dict(when="Before pilots and held-out measurements",file=entry,
            original=old_hash,corrected=current["code"][entry],
            change="The replay control must also withhold the prompt until generation completes if cut zero is selected.",
            verification="tests.stream_cpu.Prefix.test_release checks the send order and identical bytes.")
        initial="next/stream/protocol_initial.json"
        revision="next/stream/prompt_correction.json"
        if read(p.PROTO)!=current:
            self.assertEqual(read(p.PROTO),original)
            self.assertFalse(any(p.ROOT.glob("pilot_*.json")))
            self.assertFalse(any(p.ROOT.glob("run_*.json")))
            self.assertFalse((runtime.ROOT/p.DESIGN).exists())
            runtime.save(initial,original)
            runtime.save(revision,info)
            runtime.save(p.PROTO,current)
        if (runtime.ROOT/initial).exists():
            self.assertEqual(read(initial),original)
            self.assertEqual(read(revision),info)
        self.assertEqual(read(p.PROTO),current)
