"""Check the theory, typesetting, evidence and export of the communication manuscript."""
import re
import unittest

from opd import runtime
from opd.analysis import read
from paper import communication as article,press
from paper import style as c


class Draft(unittest.TestCase):
    def test_layout(self):
        results=runtime.ROOT/"next/headprobe_summary.json"
        if results.is_file() and (runtime.ROOT/"next/stream/summary.json").is_file() and (runtime.ROOT/"next/directions/summary.json").is_file() and (runtime.ROOT/"next/dual/summary.json").is_file() and (runtime.ROOT/"next/targets/summary.json").is_file() and (runtime.ROOT/"next/answer_length/summary.json").is_file() and (runtime.ROOT/"next/widths/summary.json").is_file() and (runtime.ROOT/"next/replica/summary.json").is_file() and (runtime.ROOT/"next/contraction/summary.json").is_file() and (runtime.ROOT/"next/checkpoint/summary.json").is_file():
            pages=list(enumerate(article.pages(read(results)),1))
        else:
            a,b=article.head_proof,article.head_evidence
            pages=list(enumerate([article.intro(None),article.statement(),article.protocols(),
                    a.mixed(),a.rank(),article.head_bits.probability(),article.head_bits.length(),a.encoding(),b.design(None)],1))
            pages.extend([(12,article.head_training.method(None)),(15,article.discussion(None)),(16,a.precision()),
                          (17,article.head_orientation.costs()),(18,article.head_orientation.limits()),(19,article.head_orientation.teacher()),(20,article.head_repeated.returns()),
                          (21,article.head_repeated.history()),(24,article.head_directional.budget()),
                          (25,article.head_directional.isolation()),(26,article.head_directional.fibers()),
                          (27,article.head_directional.partition(None)),(28,article.head_tilt.forward()),
                          (29,article.head_tilt.coding()),(30,article.head_tilt.positive()),
                          (31,article.head_tilt.targets(None)),(32,article.head_widths.controls(None)),(33,article.head_mirrored.theorem()),
                          (34,article.head_mirrored.jacobian()),(35,article.head_mirrored.experiments(None)),(36,article.head_contraction.paired(None)),
                          (37,article.head_contraction.endpoints(None)),(38,article.head_checkpoint.proof()),(39,article.head_checkpoint.result(None)),(40,article.references())])
        path=runtime.ROOT/"cache/article"
        path.mkdir(parents=True,exist_ok=True)
        for j,page in pages:
            with self.subTest(page=j):
                surface=c.image(0,press.W,press.H)
                ctx=c.context(surface)
                try:
                    for k in range(13):
                        factor=1.-k/100
                        try:
                            out=press.Typesetter(ctx,factor,True).page(page,j,40)
                        except ArithmeticError:
                            if k==12:
                                raise
                            continue
                        if out["end"]<=press.STOP:
                            break
                    print(j,page.label,factor,round(out["end"],1),flush=True)
                    self.assertLessEqual(out["end"],press.STOP)
                    press.Typesetter(ctx,factor).page(page,j,40)
                    self.assertEqual(c.png(surface,str(path/f"hc{j:02}.png").encode()),0)
                finally:
                    c.done(ctx)
                    c.release(surface)

    def test_render(self):
        from opd import head_results
        d=head_results.snapshot()
        self.assertEqual(d["cases"],72)
        pages=article.pages(d)
        self.assertEqual(len(pages),40)
        notes=press.render(pages,name="head",preview="h")
        root=runtime.ROOT/"next"
        spec=read("next/head_layout.json")
        self.assertEqual(spec["pages"],notes)
        self.assertEqual(runtime.digest(root/"head_draft.pdf"),spec["sha256"])
        self.assertEqual([f for p in notes for f in p["figures"]],["fig12_head","fig13_overlap"])
        self.assertTrue(all(x["end"]<=press.STOP+1 for x in notes))
        tables=[v for p in pages for tag,v in p.items if tag=="tab"]
        self.assertEqual(len(tables),19)
        for k,_,columns,rows,note in tables:
            tab=(root/"figures"/("TABLE_"+k+".tex")).read_text()
            self.assertEqual(tab.count("&"),(len(rows)+1)*(len(columns)-1))
            self.assertIn(r"\end{tabular}",tab)
            self.assertEqual(tab.count("{"),tab.count("}"))
            self.assertTrue(tab.isascii(),k)
        doc=(root/"head_draft.md").read_text()
        for path in re.findall(r"\]\((figures/[^)]+)\)",doc):
            self.assertTrue((root/path).is_file())
        for i in range(1,25):
            self.assertGreaterEqual(doc.count(f"[{i}]")+doc.count(f"[{i},")+doc.count(f", {i}]"),2)
        self.assertIn(f"{d['head']:,} complete calls",doc)
        self.assertIn(f"{d['link']:,} exchanges",doc)
        self.assertLess(runtime.bytes_used(),runtime.LIMIT)
