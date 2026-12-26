"""Rebuild publication assets and verify that all reported panels are renderable."""
import unittest

from opd import runtime
from opd.frontier_notes import THEOREM
from paper.plan import PLAN


class Report(unittest.TestCase):
    def test_training(self):
        from paper import gen_fig2,gen_fig4
        for module,name in ((gen_fig2,"fig2_training"),(gen_fig4,"fig4_accuracy")):
            module.generate()
            self.assertTrue((runtime.ROOT/("next/figures/"+name+".pdf")).read_bytes().startswith(b"%PDF-"))

    def test_estimation(self):
        runtime.save_text("next/PAPER_PLAN.md",PLAN)
        runtime.save_text("next/proof.md",THEOREM)
        self.assertIn("paired_fast.json",(runtime.ROOT/"next/PAPER_PLAN.md").read_text())
        from paper.gen_fig1 import generate
        generate()
        self.assertGreater((runtime.ROOT/"next/figures/fig1_estimation.pdf").stat().st_size,1000)

    def test_communication(self):
        from paper import gen_fig12
        gen_fig12.generate()
        self.assertTrue((runtime.ROOT/"next/figures/fig12_head.pdf").read_bytes().startswith(b"%PDF-"))

    def test_complete(self):
        from paper import gen_fig1,gen_fig2,gen_fig3,gen_fig4,gen_fig5,gen_fig6,gen_fig7,gen_fig8,gen_fig9,gen_fig10,gen_fig11,gen_fig12,gen_fig13,style,latex
        from pathlib import Path
        from opd.analysis import read
        from opd.offline import save
        d=read("next/summary.json")
        self.assertTrue(d["complete"])
        self.test_estimation()
        for mod in (gen_fig2,gen_fig3,gen_fig4,gen_fig5,gen_fig6,gen_fig7,gen_fig8,gen_fig9,gen_fig10,gen_fig11,gen_fig12,gen_fig13):
            mod.generate()
        latex.generate()
        for name in latex.CAPTIONS:
            for fmt,header in (("pdf",b"%PDF-"),("png",b"\x89PNG")):
                contents=(style.DIR/(name+"."+fmt)).read_bytes()
                self.assertTrue(contents.startswith(header))
                self.assertGreater(len(contents),1024)
        for mod in (gen_fig1,gen_fig2,gen_fig3,gen_fig4,gen_fig5,gen_fig6,gen_fig7,gen_fig8,gen_fig9,gen_fig10,gen_fig11,gen_fig12,gen_fig13,style,latex):
            src=Path(mod.__file__)
            runtime.save_text("next/figures/"+src.name,src.read_text())
        runtime.save_text("next/figures/__init__.py","")
        runtime.save_text("next/figures/README.md",
            "Regenerate from /home/czy/OPD using the reasoner environment.\n\n"
            "Run `python -B -m unittest -v tests.next_results.Results.test_final tests.paper` "
            "to refresh the summaries, plots, table and offline reader. "
            "The local script copies match the paper package at export time. "
            "LaTeX paths in latex_includes.tex assume the working directory contains figures/.\n")
        save()
        html=(runtime.ROOT/"next/report.html").read_text()
        self.assertEqual(html.count('<img src="data:image/png;base64,'),len(latex.CAPTIONS))

    def test_coverage(self):
        from paper import gen_fig6
        gen_fig6.generate()
        self.assertTrue((runtime.ROOT/"next/figures/fig6_coverage.pdf").read_bytes().startswith(b"%PDF-"))

    def test_frontier(self):
        from paper import gen_fig5
        gen_fig5.generate()
        self.assertTrue((runtime.ROOT/"next/figures/fig5_frontier.pdf").read_bytes().startswith(b"%PDF-"))

    def test_workloads(self):
        from paper import gen_fig3
        gen_fig3.generate()
        self.assertTrue((runtime.ROOT/"next/figures/fig3_workloads.pdf").read_bytes().startswith(b"%PDF-"))
