"""Page fit, data linkage and export for the English working draft."""
from pathlib import Path
import re
import unittest

from opd import runtime
from opd.analysis import read
from paper import article,press
from paper import style as c


class Draft(unittest.TestCase):
    def test_layout(self):
        study=read("next/summary.json")
        pages=[(2,article.results()),(3,article.project(study)),(17,article.conclusion.scope(study)),
               (18,article.conclusion.references())]
        if study.get('shrink'):
            pages.append((16,article.conclusion.stability(study)))
        if study.get("longmath",{}).get("complete"):
            pages.append((15,article.conclusion.longmath(study)))
        if study.get("deployment",{}).get("complete"):
            pages.append((14,article.conclusion.deployment(study)))
        if study.get("accumulation",{}).get("complete"):
            pages.append((13,article.conclusion.stratify(study)))
        if study.get("accum_train"):
            pages.append((19,article.accumulation.appendix(study)))
        if study.get("caps"):
            pages.extend([(20,article.caps.theory(study)),(21,article.caps.clocks(study))])
        if study.get("replication"):
            pages.extend([(22,article.replication.quality(study)),(23,article.replication.timing(study))])
        if "trace_regret" in study:
            pages.append((10,article.conclusion.minimax(study)))
        if study.get("positive",{}).get("complete"):
            pages.append((11,article.conclusion.positive(study)))
        if study.get("service",{}).get("complete"):
            pages.append((12,article.conclusion.service(study)))
        if len(study.get("cross_speed",{}))==5:
            pages.extend([(1,article.intro(study)),(4,article.empirical.setup(study)),
                          (5,article.empirical.gradient(study)),(6,article.empirical.routing(study))])
        if study.get("rescale"):
            pages.append((7,article.empirical.horizons(study)))
        if study.get("repeat",{}).get("complete"):
            pages.append((8,article.outcomes.accuracy(study)))
        if study.get("extension"):
            pages.append((9,article.outcomes.outside(study)))
        path=runtime.ROOT/"cache/article"
        path.mkdir(parents=True,exist_ok=True)
        for j,page in sorted(pages):
            canvas=c.image(0,press.W,press.H)
            ctx=c.context(canvas)
            try:
                factor=None
                for value in [1.-k/100 for k in range(13)]:
                    r=press.Typesetter(ctx,value,True).page(page,j,23)
                    if r["end"]<=press.STOP:
                        factor=value
                        break
                print(j,page.label,factor,round(r["end"],1),flush=True)
                if factor is not None:
                    press.Typesetter(ctx,factor).page(page,j,23)
                    self.assertEqual(c.png(canvas,str(path/f"check{j:02}.png").encode()),0)
                with self.subTest(page=j):
                    self.assertIsNotNone(factor)
            finally:
                c.done(ctx)
                c.release(canvas)

    def test_render(self):
        d=read("next/summary.json")
        self.assertTrue(d["complete"] and d["extension"] and d["ordered"] and d["rescale"])
        pages=article.pages(d)
        self.assertEqual(len(pages),23)
        layout=press.render(pages)
        self.assertTrue(all(x["end"]<=press.STOP+1. for x in layout))
        src=runtime.ROOT/"next"
        content=(src/"paper_draft.md").read_text()
        for path in re.findall(r"\]\((figures/[^)]+)\)",content):
            self.assertTrue((src/path).is_file())
        tables=[v for page in pages for tag,v in page.items if tag=="tab"]
        self.assertEqual(len(tables),23)
        for k,_,columns,rows,note in tables:
            tab=(src/"figures"/("TABLE_"+k+".tex")).read_text()
            self.assertEqual(tab.count("&"),(len(rows)+1)*(len(columns)-1))
            self.assertIn(r"\end{tabular}",tab)
            self.assertEqual(tab.count("{"),tab.count("}"))
        self.assertGreater((src/"paper_draft.pdf").stat().st_size,25000)
        self.assertLess(runtime.bytes_used(),runtime.LIMIT)
