"""Final integrity checks. This reads only completed result artifacts and source files."""
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from opd import runtime
from opd.analysis import read
from opd.next_report import PANELS,ROOT
from opd.quality import TEST


class LocalReport(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.links=[]
        self.images=0
        self.tabs=0
        self.points=[]
        self.visible=[]
        self.curves=[]
        self.floor=[]

    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if "id" in a:
            assert a["id"] not in self.ids
            self.ids.add(a["id"])
        if tag=="a":
            self.links.append(a["href"])
        if tag=="img":
            assert a["src"].startswith("data:image/png;base64,") and a["alt"]
            self.images+=1
        if tag=="table":
            self.tabs+=1
        if tag=="script":
            assert "src" not in a
        if "data-point" in a:
            self.points.append(int(a["data-point"]))
            if "hidden" not in a:
                self.visible.append(self.points[-1])
        if "data-curve" in a:
            self.curves.append(json.loads(a["data-curve"]))
        if "data-floor" in a:
            self.floor.append((int(a["data-floor"]),"hidden" not in a))


class Audit(unittest.TestCase):
    def test_design_checks(self):
        from opd.minimax import check_lower,verify_guard,spectrum
        from opd.bias_tradeoff import assess
        from opd.guard_trial import protocol as guard_protocol
        from opd.time_trial import protocol as time_protocol
        from opd.math_tasks import protocol as math_protocol
        from .compact_speed import protocol as speed_protocol
        from opd.unit_trial import protocol as unit_protocol
        from opd.coverage import token_plans
        import numpy as np
        self.assertEqual(read("next/guard_protocol.json"),json.loads(json.dumps(guard_protocol())))
        self.assertEqual(read("next/budget_protocol.json"),json.loads(json.dumps(time_protocol())))
        self.assertEqual(read("next/math_protocol.json"),json.loads(json.dumps(math_protocol())))
        self.assertEqual(read("next/challenge_protocol.json"),json.loads(json.dumps(speed_protocol())))
        self.assertEqual(read("next/unit_protocol.json"),json.loads(json.dumps(unit_protocol())))
        self.assertEqual(read("next/token_plans.json"),token_plans())
        self.assertLess(read("next/coverage_checks.json")["max_lp_error"],1.e-7)
        self.assertLess(read("next/unit_results.json")["max_mean"],1.e-10)
        r=read("next/minimax.json")
        fit=[x for x in read("next/pilot.json") if x["seed"] in (19,29)]
        self.assertLess(abs(r["minimax"]["lower"]-check_lower(r["minimax"])),1.e-8)
        self.assertLess(abs(r["robust"]["lower"]-verify_guard(r["robust"],fit)),1.e-8)
        for tag,d in r.items():
            self.assertLess(d["gap"],3.e-6)
            self.assertAlmostEqual(d["worst"],spectrum(d["prob"],d["rows"])[0][-1],places=8)
        for point in read("next/minimax_curve.json"):
            p,z=np.array(point["prob"]),np.array(point["rows"])
            self.assertLess(abs(p@z-1./len(p)).max(),1.e-7)
            self.assertLessEqual(spectrum(p,z)[0][-1],point["cap"]+1.e-7)
            self.assertLess(point["gap"],3.e-5)
            self.assertLess(np.max(np.triu(z,1)),1.e-9)
        for item in read("next/bias_laws.json").values():
            b=assess(item)
            for k,v in b.items():
                self.assertAlmostEqual(v,item["bounds"][k],places=8)
        self.assertTrue((ROOT/"proof.md").read_text().count("**定理五。**")==1)
        self.assertTrue((ROOT/"proof.md").read_text().count("**定理六。**")==1)
        self.assertTrue((ROOT/"proof.md").read_text().count("**定理七。**")==1)
        self.assertTrue((ROOT/"proof.md").read_text().count("**定理八。**")==1)
        self.assertTrue((ROOT/"proof.md").read_text().count("**定理九。**")==1)
        self.assertTrue((ROOT/"proof.md").read_text().count("**定理十。**")==1)
        self.assertTrue((ROOT/"proof.md").read_text().count("**定理十一。**")==1)
        self.assertLess(read("next/accumulation_checks.json")["max_error"],1.e-10)

    def test_offline(self):
        reader=LocalReport()
        reader.feed((ROOT/"report.html").read_text())
        reader.close()
        for h in reader.links:
            if h.startswith("https://"):
                continue
            if h.startswith("#"):
                self.assertIn(h[1:],reader.ids)
            else:
                self.assertTrue((ROOT/h).is_file(),h)
        if (ROOT/"directional.json").is_file():
            self.assertTrue({"direction-panel","reply-readout","price-decision"}<=reader.ids)
        self.assertGreaterEqual(reader.images,1)
        self.assertGreater(reader.tabs,5)
        if (ROOT/"unit_results.json").is_file():
            self.assertEqual(len(reader.curves),5)
            for v in reader.curves:
                self.assertEqual(len(v),257)
                self.assertTrue(all(-1.e-7<=x<=i+1.e-7 for i,x in enumerate(v)))
                self.assertAlmostEqual(v[256],178.20525122407508,places=6)
            for power,risk,pilot,unit,near in zip(*reader.curves):
                self.assertLessEqual(max(power,risk,pilot),unit+1.e-6)
                self.assertLessEqual(unit,near+1.e-6)
        if (ROOT/"minimax_curve.json").is_file():
            curve=read("next/minimax_curve.json")
            self.assertEqual(reader.points,list(range(len(curve))))
            self.assertEqual(len(reader.visible),1)
            self.assertEqual(curve[reader.visible[0]]["cap"],read("next/minimax.json")["robust"]["cap_risk"])
        if (ROOT/"positive_curve.json").is_file():
            from opd.positive_curve import curve as get_curve
            settings=read("next/positive_curve.json")
            self.assertEqual(settings,get_curve())
            self.assertEqual(reader.floor,[(i,i==settings["default"]) for i in range(42)])

    def test_interaction(self):
        if not shutil.which("node"):
            self.skipTest("Standalone JS interpreter is optional")
        code=(ROOT/"report.html").read_text().split("<script>")[-1].split("</script>")[0]
        # Only the fixed, repository-owned script is evaluated.
        from opd.offline import FOOTER
        self.assertEqual(code,FOOTER.split("<script>")[-1].split("</script>")[0])
        fixture="""
const assert=require("node:assert/strict")
const rows=[{textContent:"One"},{textContent:"Two"}]
const cards=Array.from({length:16},(_,i)=>({dataset:{point:String(i)}}))
const bar={dataset:{curve:JSON.stringify(Array.from({length:257},(_,i)=>Math.min(150,i)))},
 children:[null,{firstElementChild:{style:{}}}],lastElementChild:{}}
const document={getElementById: id=>id==='length-bars'? {children:[bar]}:
   id==='risk-cards'? {children:cards}:{tBodies:[{rows}]}}
const output={}
for(const n of [1,133,200,256]){
  showLength({value:String(n),getAttribute:()=>'length-bars',parentElement:{querySelector:()=>output}})
  assert.equal(bar.lastElementChild.textContent,Math.min(150,n).toFixed(2))
  assert.equal(output.textContent,n+' token')
  assert.equal(bar.children[1].firstElementChild.style.width,(Math.min(n,150)*100/n).toFixed(4)+'%')
}
const input={getAttribute:()=> 'risk-cards',value:''}
for(let i=0;i<16;i++){
  input.value=String(i)
  showPolicy(input)
  assert.deepEqual(cards.filter(e=>!e.hidden),[cards[i]])
}
const button={closest:()=>({querySelector:()=>input})}
Object.defineProperty(input,'value',{set(v){this.x=String(v)},get(){return this.x}})
restorePolicy(button,7)
assert.deepEqual(cards.filter(e=>!e.hidden),[cards[7]])
for (let i=0;i<cards.length;i++) cards[i].dataset={floor:String(i)}
for (const i of [0,9,4,15]) {
  restorePolicy(button,i)
  assert.deepEqual(cards.filter(e=>!e.hidden),[cards[i]])
}
filterRows({value:' ONE ',getAttribute:()=>'table'})
assert.equal(rows[0].hidden,false)
assert.equal(rows[1].hidden,true)
filterRows({value:'',getAttribute:()=>'table'})
assert.ok(rows.every(x=>!x.hidden))
"""
        from opd.directional import cost
        from opd import mirrored as replica_cost
        tests=[]
        for width in (1024,2048,2560,4096):
            for n in (128,394,395,512,592,1024,4096,8192,16384):
                for r in (1,8,64,128):
                    for head in ("frozen","A","B","both","dense"):
                        for c in {0,n//2,394,395,n}:
                            q=cost(n,width,4096,151936,r,head,limit=c*width)
                            mirrored=[replica_cost.reply(n,width,t,151936,r,c*width,head,head,False) for t in (4096,5120)]
                            tests.append([n,width,r,head,c,q,mirrored])
        fixture+="\nconst cases="+json.dumps(tests)+"""
for (const [n,d,r,head,cap,q,mirrored] of cases){
 for(const [i,t] of [4096,5120].entries()){
  const z=directionLaw(n,d,r,head,cap,.25,true,t)
  assert.equal(z.valid,mirrored[i]!==null)
  assert.equal(z.q,mirrored[i])
  if(z.valid) {
    assert.ok(z.up<=cap*d)
    assert.equal(z.priceCost,Math.min(n*t+.25*z.fee,z.q+.25*z.up))
  }
 }
 const a=directionLaw(n,d,r,head,cap,.25)
 assert.equal(a.q,q)
 assert.equal(a.direct,n*4096)
 assert.equal(a.total,q+(q<n*4096?Math.min(cap,n)*d:0))
 assert.equal(a.priceCost,Math.min(a.direct,q+.25*a.up))
}
const controls={n:512,width:1024,rank:8,cap:394,head:'both',price:1}
const labels={}
const section={querySelector: sel=>labels[sel]??(labels[sel]={style:{}})}
for(const [k,v] of Object.entries(controls))section.querySelector('[name="'+k+'"]').value=String(v)
function change(key,v) {
 section.querySelector('[name="'+key+'"]').value=String(v)
 directionShow({closest:()=>section,name:key})
}
change('cap',394)
assert.equal(labels['[data-count="q"]'].textContent,'2,097,152')
change('cap',395)
assert.equal(labels['[data-count="q"]'].textContent,'2,094,096')
change('n',8192)
assert.equal(labels['[data-count="q"]'].textContent,'9,604,024')
assert.ok(labels['#price-decision'].textContent.includes('8,192'))
change('n',512)
change('sync',1)
assert.equal(labels['[data-count="up"]'].textContent,'524,288')
assert.equal(labels['[data-count="total"]'].textContent,'2,259,896')
change('cap',511)
assert.equal(labels['[data-count="q"]'].textContent,'—')
assert.ok(labels['[data-note]'].textContent.includes('524,288'))
change('teacher',5120)
change('head','frozen')
assert.equal(labels['[data-count="direct"]'].textContent,'2,621,440')
change('teacher',4096)
change('sync',0)
change('n',8192)
change('head','dense')
assert.ok(labels['[name="rank"]'].disabled)
assert.equal(labels['[data-count="up"]'].textContent,'0')
change('head','frozen')
assert.equal(labels['[data-count="q"]'].textContent,'8,388,608')
"""
        subprocess.run(["node","-"],input=code+fixture,text=True,check=True,timeout=8)

    def test_final(self):
        from opd.math_tasks import ARMS,SEEDS,PREFIX,partition
        from opd.math_report import EVAL_TAGS,UNIT_TAGS,validate_item
        from opd.online_stats import all_endpoints
        from opd.risk_report import comparisons
        report=read("next/summary.json")
        self.assertTrue(report["complete"])
        from opd.brief import render
        from opd.next_report import mdtable,ci
        brief=(ROOT/"research_brief.md").read_text()
        self.assertEqual(brief,render(report,mdtable,ci))
        self.assertIn("487 次",brief)
        self.assertIn("811 次",brief)
        self.assertIn("MATH",brief)
        from opd import families
        self.assertEqual(report["sign_tests"],families.collect(report))
        self.assertEqual(report["sign_tests"]["tests"],20)
        with (ROOT/"sign_tests.csv").open() as fp:
            self.assertEqual(list(csv.DictReader(fp)),
                [{k:str(v) for k,v in row.items()} for row in report["sign_tests"]["rows"]])
        from opd import tail_effect
        self.assertEqual(read("next/tail_protocol.json"),tail_effect.protocol())
        self.assertEqual(set(report["tails"]),set(tail_effect.TAGS))
        self.assertEqual(report["tails"],tail_effect.snapshot(report))
        with (ROOT/"tail_effect.csv").open() as f:
            drops=list(csv.DictReader(f))
        self.assertEqual(len(drops),3*3+5*3+6*2)
        self.assertEqual(len({(x["panel"],x["candidate"],x["control"],x["seed"]) for x in drops}),len(drops))
        for k in ("unit","math_unit"):
            self.assertGreaterEqual(report["tails"][k][0]["sign"]["holm"],.0625)
        from opd import balance
        self.assertEqual(read("next/balance_protocol.json"),balance.protocol())
        for task in balance.TASKS:
            self.assertEqual(read(f"next/balance_{task}_environment.json")["spec"],balance.protocol())
        self.assertEqual(report["balance"],balance.snapshot())
        self.assertTrue(report["balance"]["complete"])
        self.assertEqual(report["balance"]["speed"]["all"]["l2"]["pairs"],48)
        self.assertLess(max(read("next/balance_autograd.json")["max_abs"]),5.e-12)
        self.assertEqual(report["balance"]["cpu"]["replay"],balance.length_replay())
        from opd import cross_speed
        self.assertEqual(report["cross_speed"],cross_speed.snapshot())
        self.assertEqual(set(report["cross_speed"]),set(cross_speed.LABELS))
        self.assertEqual(report["balance"]["speed"]["direct"],report["cross_speed"]["gsm"]["direct"])
        from opd import route
        self.assertEqual(read("next/route_protocol.json"),route.protocol())
        self.assertEqual(report["route"],route.snapshot(report["cross_speed"]))
        self.assertEqual(set(report["route"]),set(cross_speed.LABELS))
        from opd import regime
        self.assertEqual(report["regimes"],regime.snapshot(report))
        self.assertEqual(set(report["regimes"]),set(regime.GROUPS))
        self.assertEqual(len(report["integrated"]),5)
        self.assertTrue("cone" in report["hardware"])
        self.assertTrue("trim_long" in report["hardware"])
        self.assertTrue("test" in report["reference"])
        self.assertEqual(set(report["reference"]["panels"]),set(PANELS))
        self.assertEqual(set(report["extended"]["panels"]),set(PANELS))
        self.assertEqual(report["hardware"]["replica"]["updates"],300)
        self.assertEqual(report["hardware"]["replica"]["states"],30)
        self.assertEqual(len(report["guard_audit"]),10)
        self.assertEqual(set(report["risk_transfer"]),{"math","code","large_teacher","large_student"})
        for scenario,summary in report["risk_transfer"].items():
            rows=read(f"next/conditional_guard_{scenario}.json")
            self.assertEqual(len(rows),18)
            self.assertEqual(len(summary["methods"]),10)
            self.assertEqual(all_endpoints(rows),summary["methods"])
            self.assertEqual(comparisons(rows),summary["comparisons"])
        for k in ("minimax","robust","spectral","transport"):
            self.assertLessEqual(report["guard_audit"][k]["max_leverage"],4.00001)
        self.assertEqual(read("next/compact_summary.json")["pairs"],48)
        self.assertEqual(len(read("next/compact_pairs.json")),48)
        self.assertEqual(set(report["hardware"]["ladder"]),{"gsm","math"})
        for k,v in report["hardware"]["ladder"].items():
            self.assertEqual(len(v),6)
            self.assertTrue(all(x["pairs"]==36 for x in v.values()))
            self.assertEqual(read(f"next/ladder_{k}_environment.json")["spec"],
                             read("next/ladder_protocol.json"))
        from .compact_speed import choose
        self.assertEqual(report["challenge"],choose())
        self.assertEqual(report["paired"]["pairs_challenge"]["full"]["pairs"],72)
        self.assertEqual(report["paired"]["pairs_unit"]["full"]["pairs"],64)
        self.assertEqual(len(report["unit"]["integrals"]),2)
        for key in ("gsm","math"):
            raw=read(f"next/unit_integral_{key}.json")
            self.assertEqual(len(raw),18)
            self.assertEqual(report["unit"]["integrals"][key]["methods"],all_endpoints(raw))
        for tag in ("unit","unitmath"):
            meta=read(f"next/{tag}-environment.json")
            self.assertEqual(meta["protocol"],read("next/unit_protocol.json"))
            self.assertEqual(meta["decoder"],report["challenge"])
        if read("next/compact_summary.json")["ci95_pct"][0]>=5.:
            self.assertEqual(report["hardware"]["compact_long"]["updates"],300)
        result=dict(training_runs=0,training_updates=0,test_inferences=0,unique_lora=set())
        for name,(prefix,methods,seeds) in PANELS.items():
            for m in methods:
                for s in seeds:
                    tag=f"{prefix}{m}-{s}"
                    raw=read(f"next/train/{tag}.json")
                    model=runtime.ROOT/raw["adapter"]["path"]
                    self.assertEqual(runtime.digest(model),raw["adapter"]["sha256"])
                    self.assertEqual(model.stat().st_size,raw["adapter"]["bytes"])
                    self.assertTrue(raw["complete"])
                    self.assertEqual(raw["steps"],len(raw["updates"]))
                    test=read(f"next/test/{tag}-256.json")
                    self.assertEqual(test["source"],runtime.digest(TEST))
                    self.assertEqual(test["adapter"],raw["adapter"])
                    self.assertEqual(test["n"],1319)
                    self.assertEqual(len(test["rows"]),test["n"])
                    self.assertEqual(test["correct"],sum(row[2] for row in test["rows"]))
                    self.assertEqual(test["truncated"],sum(1-row[4] for row in test["rows"]))
                    self.assertEqual(test["tokens"],sum(row[3] for row in test["rows"]))
                    self.assertAlmostEqual(test["accuracy"],test["correct"]/test["n"])
                    self.assertAlmostEqual(test["strict_eos"],sum(row[2]*row[4] for row in test["rows"])/test["n"])
                    extended=read(f"next/test/{tag}-512.json")
                    self.assertEqual(extended["source"],test["source"])
                    self.assertEqual(extended["adapter"],raw["adapter"])
                    self.assertEqual(extended["n"],1319)
                    self.assertEqual(len(extended["prefix256"]),1319)
                    self.assertEqual(extended["tokens"],sum(row[3] for row in extended["rows"]))
                    self.assertEqual(extended["correct"],sum(row[2] for row in extended["rows"]))
                    self.assertEqual(extended["truncated"],sum(1-row[4] for row in extended["rows"]))
                    self.assertAlmostEqual(extended["strict_eos"],sum(row[2]*row[4] for row in extended["rows"])/1319)
                    result["unique_lora"].add(raw["adapter"]["sha256"])
                    result["training_runs"]+=1
                    result["training_updates"]+=raw["steps"]
                    result["test_inferences"]+=test["n"]+extended["n"]
        result["gsm_training_runs"]=result["training_runs"]
        result["gsm_test_inferences"]=result["test_inferences"]
        self.assertEqual(result["training_runs"],sum(len(m)*len(s) for _,m,s in PANELS.values()))
        result["anchor_inferences"]=sum(read(f"next/test/{name}-{i}.json")["n"]
                                         for name in ("initial","teacher") for i in (256,512))
        self.assertTrue(report["math_transfer"]["complete"])
        self.assertTrue(report["math_unit"]["complete"])
        self.assertEqual(report["math_transfer"]["trained"],len(ARMS)*len(SEEDS))
        cfg=read("next/math_protocol.json")
        self.assertEqual(read("next/math_environment.json")["task"],cfg)
        labels=[x["label"] for x in partition()[0]["test"]]
        for tag in EVAL_TAGS+UNIT_TAGS:
            test=validate_item(tag,cfg,labels)
            if tag in ("initial","teacher"):
                result["anchor_inferences"]+=test["n"]
                continue
            raw=read(f"next/train/{tag}.json")
            model=runtime.ROOT/raw["adapter"]["path"]
            self.assertEqual(runtime.digest(model),raw["adapter"]["sha256"])
            self.assertEqual(model.stat().st_size,raw["adapter"]["bytes"])
            self.assertEqual(raw["steps"],len(raw["updates"]))
            self.assertTrue(raw["complete"])
            self.assertEqual(raw["engine"],"flash")
            self.assertEqual(raw["budget"],150.)
            dt=sum(x["seconds"] for x in raw["updates"])
            self.assertTrue(dt<=150.<dt+raw["lookahead"]["seconds"])
            result["unique_lora"].add(raw["adapter"]["sha256"])
            result["training_runs"]+=1
            result["training_updates"]+=raw["steps"]
            result["test_inferences"]+=test["n"]
        result["math_training_runs"]=result["training_runs"]-result["gsm_training_runs"]
        result["math_test_inferences"]=result["test_inferences"]-result["gsm_test_inferences"]
        self.assertEqual(result["math_training_runs"],len(ARMS)*len(SEEDS)+len(UNIT_TAGS))
        self.assertEqual(result["math_test_inferences"],result["math_training_runs"]*1024)
        from opd import repeat_trial,repeat_report
        self.assertTrue(report["repeat"]["complete"])
        self.assertEqual(read("next/confirm_protocol.json"),repeat_trial.protocol())
        self.assertEqual(report["repeat"],repeat_report.snapshot())
        result["first_stage_runs"]=result["training_runs"]
        self.assertEqual(result["first_stage_runs"],259)
        for task,group in report["repeat"]["groups"].items():
            names=repeat_trial.tags(task)
            self.assertEqual(len(names),len(set(names)))
            with (ROOT/repeat_report.FILE[task]).open() as f:
                check=list(csv.DictReader(f))
            self.assertEqual(len(check),len(group["rows"]))
            self.assertEqual(len(check),48)
            for x,y in zip(check,group["rows"]):
                self.assertEqual(x,{k:str(v) for k,v in y.items()})
            for tag in names:
                raw=read(f"next/train/{tag}.json")
                model=runtime.ROOT/raw["adapter"]["path"]
                self.assertEqual(runtime.digest(model),raw["adapter"]["sha256"])
                self.assertEqual(model.stat().st_size,raw["adapter"]["bytes"])
                result["unique_lora"].add(raw["adapter"]["sha256"])
                result["training_updates"]+=raw["steps"]
                result["training_runs"]+=1
                result[task+"_training_runs"]+=1
                count=1319*2 if task=="gsm" else 1024
                result["test_inferences"]+=count
                result[task+"_test_inferences"]+=count
        self.assertEqual(result["training_runs"],355)
        result["repeat_runs"]=result["training_runs"]-result["first_stage_runs"]
        from opd import floor_fit
        self.assertTrue(report["floor_fit"]["complete"])
        self.assertEqual(report["floor_fit"],floor_fit.snapshot())
        self.assertEqual(report["floor_fit"],read("next/positive_fit_summary.json"))
        self.assertEqual(read("next/positive_autograd.json")["branches"],324)
        for task,group in report["floor_fit"]["groups"].items():
            names=floor_fit.names(task)
            self.assertEqual(len(names),24)
            with (ROOT/floor_fit.FILE[task]).open() as f:
                check=list(csv.DictReader(f))
            self.assertEqual(check,[{k:str(v) for k,v in r.items()} for r in group["rows"]])
            for tag in names:
                raw=read(f"next/train/{tag}.json")
                model=runtime.ROOT/raw["adapter"]["path"]
                self.assertEqual(runtime.digest(model),raw["adapter"]["sha256"])
                self.assertEqual(model.stat().st_size,raw["adapter"]["bytes"])
                result["unique_lora"].add(raw["adapter"]["sha256"])
                result["training_updates"]+=raw["steps"]
                result["training_runs"]+=1
                result[task+"_training_runs"]+=1
                count=1319*2 if task=="gsm" else 1024
                result["test_inferences"]+=count
                result[task+"_test_inferences"]+=count
        result["floor_runs"]=result["training_runs"]-355
        result["paired_sign_tests"]=report["sign_tests"]["tests"]
        self.assertEqual(result["floor_runs"],48)
        self.assertEqual(result["training_runs"],403)
        from opd import deployment,deployment_report
        y=report["deployment"]
        self.assertTrue(y["complete"])
        self.assertEqual(y,deployment_report.snapshot())
        self.assertEqual(y,read("next/deployment_summary.json"))
        for dep in y["tasks"].values():
            self.assertEqual(dep["common"],sum(dep["common_per_seed"]["per_seed"]))
            self.assertEqual(dep["common_per_seed"]["delta_per_seed"],[0.]*12)
        result["isolated_identical_steps"]=sum(v["common"] for v in y["tasks"].values())
        for task,group in y["tasks"].items():
            with (ROOT/("deployment_"+task+".csv")).open() as fp:
                self.assertEqual(list(csv.DictReader(fp)),[{k:str(v) for k,v in row.items()} for row in group["rows"]])
            for s,k in deployment.schedule(task):
                raw=read(deployment.file(task,k,s))
                result["unique_lora"].add(raw["adapter"]["sha256"])
                result["training_updates"]+=raw["steps"]
                result["training_runs"]+=1
                result[task+"_training_runs"]+=1
                result["test_inferences"]+=2638 if task=="gsm" else 1024
                result[task+"_test_inferences"]+=2638 if task=="gsm" else 1024
        result["isolated_training_runs"]=result["training_runs"]-403
        self.assertEqual(result["isolated_training_runs"],48)
        self.assertEqual(result["training_runs"],451)
        from opd import long_math, long_math_report
        q=long_math_report.snapshot()
        self.assertTrue(q["complete"])
        self.assertEqual(q,report["longmath"])
        self.assertEqual(q,read("next/longmath_summary.json"))
        self.assertEqual(report["extended_signs"],long_math_report.combined(report["sign_tests"],q))
        for name,rows in (("longmath",q["rows"]),("sign_tests_extended",report["extended_signs"]["rows"])):
            with (ROOT/(name+".csv")).open() as fp:
                self.assertEqual(list(csv.DictReader(fp)),[{k:str(v) for k,v in r.items()} for r in rows])
        for s in long_math.SEEDS:
            for r in long_math.verify(s):
                result["unique_lora"].add(r["adapter"]["sha256"])
                result["training_runs"]+=1
                result["math_training_runs"]+=1
                result["training_updates"]+=r["steps"]
                result["test_inferences"]+=1024
                result["math_test_inferences"]+=1024
        result["anchor_inferences"]+=2048
        result["longmath_training_runs"]=result["training_runs"]-451
        result["extended_paired_sign_tests"]=len(report["extended_signs"]["rows"])
        self.assertEqual(result["longmath_training_runs"],36)
        self.assertEqual(result["training_runs"],487)
        result["unique_lora"]=len(result["unique_lora"])
        from opd import extension_report,order_report
        self.assertEqual(report["extension"],extension_report.compute())
        self.assertEqual(report["ordered"],order_report.snapshot())
        from opd import direct_trial
        self.assertEqual(report["decoder_confirmation"],direct_trial.snapshot())
        self.assertEqual(report["decoder_confirmation"],read("next/direct_summary.json"))
        self.assertTrue(report["decoder_confirmation"]["complete"])
        result["direct_update_pairs"]=sum(v["identical"] for v in report["decoder_confirmation"]["tasks"].values())
        self.assertEqual(result["direct_update_pairs"],1200)
        self.assertEqual(report["trace_regret"]["paths"],read("next/trace_regret_checks.json")["paths"])
        self.assertIn("cross_math",report["trace_regret"]["replay"])
        self.assertEqual(report["extension"]["questions"],2*(1319+1024))
        from opd import common_prefix
        self.assertEqual(report["common_prefix"],common_prefix.compute())
        self.assertEqual(report["common_prefix"],read("next/common_prefix_summary.json"))
        with (ROOT/"common_prefix.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))),24)
        result["common_positions"]=sum(v["tokens"] for v in report["common_prefix"].values())
        self.assertEqual(len(report["ordered"]["matrix"]),5)
        book=read("next/paper_layout.json")
        self.assertTrue(book["vector"])
        self.assertEqual(len(book["pages"]),23)
        from opd import strata_report
        self.assertEqual(strata_report.snapshot(),report["accumulation"])
        self.assertEqual(read("next/accumulation_summary.json"),report["accumulation"])
        self.assertTrue(report["accumulation"]["complete"])
        groups=report["accumulation"]["tasks"].values()
        result["accumulation_microbatches"]=sum(task["micro"] for task in groups)
        self.assertEqual(result["accumulation_microbatches"],192)
        with (ROOT/"accumulation.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)),
                   [{k:str(v) for k,v in row.items()} for task in groups for row in task["rows"]])
        from opd import head_results
        self.assertEqual(report["head_probe"],head_results.snapshot())
        from opd import stream_results
        self.assertEqual(report["stream"],stream_results.snapshot())
        from opd import direction_results,direction_notes
        secondary=direction_results.aggregate()
        self.assertEqual(report["directions"],secondary)
        self.assertEqual((ROOT/"kl_experiments.md").read_text(),direction_notes.article(secondary))
        result["direction_trials"]={k:secondary[k] for k in ("fits","training_steps","answers","exchanges")}
        self.assertEqual(secondary["answers"],84348)
        from opd import accum_results,accum_notes
        windows,detail=accum_results.aggregate()
        self.assertEqual(report["accum_train"],windows)
        self.assertEqual(len(detail),4800)
        self.assertEqual((ROOT/"accum_training.md").read_text(),accum_notes.article(windows))
        self.assertEqual((windows["runs"],windows["micro"],windows["answers"]),(48,19200,56232))
        result["accumulation_fits"]={k:windows[k] for k in ("runs","updates","micro","answers")}
        from opd import retake_results,retake_notes
        follow,times=retake_results.aggregate()
        self.assertEqual(report["replication"],follow)
        self.assertEqual((ROOT/"replication_training.md").read_text(),retake_notes.article(follow))
        self.assertEqual([follow[k] for k in ("runs","updates","micro","answers")],[96,9600,38400,112464])
        result["replication_fits"]=follow["runs"]
        for tag,rows in (("seeds",[z for x in follow["tasks"].values() for z in x["seeds"]]),("updates",times)):
            with (ROOT/"replication"/(tag+".csv")).open() as file:
                self.assertEqual(list(csv.DictReader(file)),[{k:str(v) for k,v in row.items()} for row in rows])
        from opd import cap_results,cap_notes,moment_design
        caps,cap_times=cap_results.aggregate()
        self.assertEqual(caps,report["caps"])
        self.assertEqual((ROOT/"cap_training.md").read_text(),cap_notes.article(caps))
        self.assertEqual((caps["states"],caps["trials"],caps["micro"]),(1440,4320,17280))
        self.assertEqual(moment_design.audit(),read("next/caps/certificates.json"))
        result["bounded_calls"]={k:caps[k] for k in ("states","trials","micro","agreements")}
        for tag,rows in (("seeds",[z for x in caps["tasks"].values() for z in x["seeds"]]),("updates",cap_times)):
            with (ROOT/"caps"/(tag+".csv")).open() as file:
                self.assertEqual(list(csv.DictReader(file)),[{k:str(v) for k,v in row.items()} for row in rows])
        for tag,rows in (("seeds",[z for x in windows["tasks"].values() for z in x["seeds"]]),("updates",detail)):
            with (ROOT/"accum_train"/(tag+".csv")).open() as file:
                self.assertEqual(list(csv.DictReader(file)),[{k:str(v) for k,v in row.items()} for row in rows])
        from opd import answer_results,answer_notes
        by_length=answer_results.analyze()
        self.assertEqual(by_length,report["answer_length"])
        self.assertEqual(answer_notes.article(by_length),(ROOT/"length_sensitivity.md").read_text())
        self.assertEqual((by_length["pairs"],by_length["new_answers"]),(84348,73728))
        result["new_length_answers"]=by_length["new_answers"]
        with (ROOT/"answer_length/seeds.csv").open() as file:
            self.assertEqual(list(csv.DictReader(file)),[{k:str(v) for k,v in row.items()}
                      for group in by_length["tasks"].values() for row in group["seeds"]])
        from opd import guide,target_results,target_notes
        from opd.next_report import mdtable as guide_table,ci as guide_ci
        self.assertEqual(guide.page(report,guide_table,guide_ci),(ROOT/"START_HERE.md").read_text())
        forward,forward_rows=target_results.analyze()
        self.assertEqual(forward,report["targets"])
        self.assertEqual((forward["states"],forward["calls"]),(1152,6912))
        self.assertEqual(target_notes.article(forward),(ROOT/"forward_training.md").read_text())
        result["forward_comparisons"]=forward["calls"]
        for tag,rows in (("seeds",[z for x in forward["groups"].values() for z in x["seeds"]]),("calls",forward_rows)):
            with (ROOT/"targets"/(tag+".csv")).open() as file:
                self.assertEqual(list(csv.DictReader(file)),[{k:str(v) for k,v in row.items()} for row in rows])
        from opd import contract_results,contract_notes
        con,con_rows=contract_results.analyze()
        self.assertEqual(con,report["contraction"])
        self.assertEqual(tuple(con[k] for k in ("states","calls","fits","updates","answers")),
                         (576,3456,72,7200,84348))
        self.assertEqual(contract_notes.article(con),(ROOT/"contraction_training.md").read_text())
        result["contraction_fits"]=con["fits"]
        for tag,rows in con_rows.items():
            with (ROOT/"contraction"/(tag+".csv")).open() as file:
                self.assertEqual(list(csv.DictReader(file)),[{k:str(v) for k,v in row.items()} for row in rows])
        from opd import replica_results,replica_notes
        rep,rep_rows=replica_results.analyze()
        self.assertEqual(rep,report["replica"])
        self.assertEqual((rep["cases"],rep["calls"],rep["expected"]),(192,6912,5760))
        self.assertEqual(replica_notes.article(rep),(ROOT/"replica_training.md").read_text())
        result["replica_calls"]=rep["calls"]
        for tag,rows in (("calls",rep_rows),("seeds",rep["seeds"])):
            with (ROOT/"replica"/(tag+".csv")).open() as file:
                self.assertEqual(list(csv.DictReader(file)),[{k:str(v) for k,v in row.items()} for row in rows])
        from opd import width_results,width_notes
        widths,width_traces=width_results.analyze()
        self.assertEqual(widths,report["widths"])
        self.assertEqual(tuple(widths[k] for k in ("states","calls","probes","link_calls")),
                         (1152,6912,3456,17280))
        result["width_calls"]=widths["calls"]
        self.assertEqual(width_notes.article(widths),(ROOT/"width_training.md").read_text())
        for tag,rows in width_traces.items():
            with (ROOT/"widths"/(tag+".csv")).open() as file:
                self.assertEqual(list(csv.DictReader(file)),[{k:str(v) for k,v in row.items()} for row in rows])
        from opd import dual_results,dual_notes
        from opd.study_check import check_directional,check_tilt,check_mirrored
        result["mirrored"]=check_mirrored(lambda tag:read("next/"+tag+".json"))
        self.assertIn((runtime.PROJECT/"docs/mirrored.md").read_text(),(ROOT/"mirrored.md").read_text())
        result["tilt"]=check_tilt(lambda tag:read("next/"+tag+".json"))
        self.assertIn((runtime.PROJECT/"docs/tilt.md").read_text(),(ROOT/"tilt.md").read_text())
        result["directional"]=check_directional(lambda tag:read("next/"+tag+".json"))
        self.assertIn((runtime.PROJECT/"docs/directional.md").read_text(),(ROOT/"directional.md").read_text())
        dual,trace=dual_results.analyze()
        self.assertEqual(dual,report["dual"])
        self.assertEqual((dual["states"],dual["calls"]),(576,3456))
        result["distributed_projection_calls"]=dual["calls"]
        self.assertEqual(dual_notes.article(dual),(ROOT/"dual_training.md").read_text())
        for tag,rows in (("seeds",[x for g in dual["tasks"].values() for x in g["seeds"]]),("calls",trace)):
            with (ROOT/"dual"/(tag+".csv")).open() as file:
                self.assertEqual(list(csv.DictReader(file)),[{k:str(v) for k,v in row.items()} for row in rows])
        records=report["stream"]
        self.assertEqual((records["matched"],records["verified"],records["mirror"]),(1200,288,2064))
        result["live_head_calls"]=records["calls"]
        result["live_head_fits"]=records["fits"]
        self.assertEqual((records["calls"],records["fits"]),(5040,36))
        self.assertTrue((ROOT/"stream_training.md").is_file())
        from opd import checkpoint,checkpoint_notes
        from opd.study_check import check_checkpoints
        checks=checkpoint.snapshot()
        self.assertEqual(checks,report["checkpoints"])
        self.assertEqual((ROOT/"checkpoint_ranks.md").read_text(),checkpoint_notes.article(checks))
        self.assertEqual(len(checks),4)
        check_checkpoints(lambda tag:read("next/"+tag+".json"),report)
        result["checkpoint_pairs"]=len(checks)
        result["trainable_head_benchmarks"]=report["head_probe"]["cases"]
        result["head_communication_ranks"]=report["head_probe"]["theory"]["cases"]
        self.assertEqual(result["trainable_head_benchmarks"],72)
        self.assertEqual(result["head_communication_ranks"],1424)
        self.assertEqual((ROOT/"frozen_head.md").read_bytes(),(runtime.PROJECT/"docs/proof.md").read_bytes())
        self.assertIn((runtime.PROJECT/"docs/head_communication.md").read_text().replace("](proof.md)","](frozen_head.md)"),
                      (ROOT/"head_communication.md").read_text())
        self.assertIn("8,192",(ROOT/"head_experiments.md").read_text())
        from opd.study_check import check_precision,check_orientation,check_repeated
        result["repeated"]=check_repeated(lambda tag:read("next/"+tag+".json"))
        self.assertIn((runtime.PROJECT/"docs/repeated.md").read_text(),(ROOT/"repeated.md").read_text())
        result["mixed_directions"]=check_orientation(lambda tag:read("next/"+tag+".json"))
        self.assertIn((runtime.PROJECT/"docs/kl_orientation.md").read_text().replace("](proof.md)","](frozen_head.md)"),
                      (ROOT/"kl_orientation.md").read_text())
        result["randomized_bits"]=check_precision(lambda tag:read("next/"+tag+".json"))
        self.assertIn((runtime.PROJECT/"docs/precision.md").read_text(),(ROOT/"precision.md").read_text())
        note=read("next/head_layout.json")
        self.assertTrue(note["vector"] and len(note["pages"])>=8)
        self.assertEqual(runtime.digest(ROOT/"head_draft.pdf"),note["sha256"])
        for filename,key in (("headprobe","rows"),("headprobe_pairs","trace")):
            with (ROOT/(filename+".csv")).open() as file:
                self.assertEqual(list(csv.DictReader(file)),
                   [{k:str(v) for k,v in row.items()} for row in report["head_probe"][key]])
        from opd import atomic_report
        a=atomic_report.snapshot()
        self.assertEqual(report["atomic"],a)
        self.assertEqual((a["benchmarks"],a["updates"]),(1176,1536))
        self.assertEqual((ROOT/"atomic_replay.md").read_text(),atomic_report.article(a))
        result["vllm_calibrated_updates"]=a["updates"]
        with (ROOT/"atomic"/"replay.csv").open() as file:
            self.assertEqual(list(csv.DictReader(file)),
                    [{k:str(v) for k,v in row.items()} for row in atomic_report.rows(a)])
        from opd import shrink_report
        self.assertEqual(report["shrink"],shrink_report.snapshot())
        self.assertEqual(report["shrink"],read("next/shrink_summary.json"))
        result["vllm_stability_updates"]=report["shrink"]["updates"]
        self.assertEqual(result["vllm_stability_updates"],1152)
        with (ROOT/"shrink.csv").open() as file:
            self.assertEqual(list(csv.DictReader(file)),
                    [{k:str(v) for k,v in x.items()} for x in shrink_report.rows(report["shrink"])])
        from opd import service_repeat
        self.assertEqual(report["service_repeat"],service_repeat.snapshot())
        self.assertTrue(report["service_repeat"])
        result["external_response_disagreements"]=sum(
            x["arms"]["vllm-"+m]["divergences"] for x in report["service"]["tasks"].values()
            for m in ("l2","positive"))
        from opd.service_report import snapshot as engine_snapshot
        self.assertEqual(report["service"],engine_snapshot())
        self.assertEqual(report["service"],read("next/service_summary.json"))
        self.assertTrue(report["service"]["complete"])
        self.assertEqual(report["service"]["tasks"]["gsm"]["unique_adapters"],72)
        self.assertEqual(report["service"]["tasks"]["math"]["unique_adapters"],72)
        from opd.positive_report import snapshot as floor_snapshot
        self.assertEqual(report["positive"],floor_snapshot())
        self.assertEqual(report["positive"],read("next/positive_summary.json"))
        self.assertTrue(report["positive"]["complete"])
        self.assertEqual(report["positive"]["branch"]["math"]["states"],36)
        self.assertEqual(report["positive"]["branch"]["gsm"]["states"],36)
        from opd.rescale_report import summary as scaled_results
        self.assertEqual(report["rescale"],scaled_results())
        self.assertEqual(report["rescale"]["gsm"]["blocks"],72)
        self.assertEqual(report["rescale"]["math"]["blocks"],72)
        self.assertEqual(runtime.digest(ROOT/"paper_draft.pdf"),book["sha256"])
        self.assertEqual(result["test_inferences"],283*2*1319+204*1024)
        for name,n in (("seed_results.csv",result["gsm_training_runs"]-96),
                       ("math_seed_results.csv",len(ARMS)*len(SEEDS)),
                       ("unitmath_seed_results.csv",len(UNIT_TAGS))):
            with (ROOT/name).open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),n)
            self.assertEqual(len({(x.get("panel"),x["method"],x["seed"]) for x in rows}),n)
        result["strict_comparisons"]=sum(report["hardware"][k]["updates"] for k in
                                     ("trim_long","compact_long") if k in report["hardware"])
        result["inputs"]={str(p):runtime.digest(p) for p in (runtime.DATASET,TEST)}
        result["inputs"].update(cfg["source_sha256"])
        from opd import host_load
        self.assertEqual(host_load.snapshot(),report["host_load"])
        self.assertEqual(read("next/host_load_protocol.json"),host_load.protocol())
        result["host_load_updates"]=sum(t["updates"] for t in report["host_load"].values())
        self.assertEqual(result["host_load_updates"],864)
        from opd import gpu_pairs
        result["physical_pairs"]=gpu_pairs.verify()
        self.assertEqual(len(result["physical_pairs"]["mapping"]),3)
        for src in sorted(ROOT.rglob("*environment*.json")):
            r=read(src)
            self.assertEqual([g["name"] for g in r["gpus"]],["NVIDIA A800-SXM4-80GB"]*2)
            self.assertEqual([g["uuid"] for g in r["gpus"]],
                             result["physical_pairs"]["mapping"][gpu_pairs.assigned(src.name)])
        self.assertLess(runtime.bytes_used(),runtime.LIMIT)
        print(result,flush=True)
        files=[x for x in ROOT.rglob("*") if x.is_file() and x.name!="audit.json"]
        result["source_sha256"]={str(f.relative_to(runtime.PROJECT)):runtime.digest(f)
             for folder in ("opd","tests","paper") for f in sorted((runtime.PROJECT/folder).glob("*.py"))}
        for p in [runtime.PROJECT/"README.md",*(runtime.PROJECT/"docs").glob("*.md")]:
            result["source_sha256"][str(p.relative_to(runtime.PROJECT))]=runtime.digest(p)
        result["output_sha256"]={str(f.relative_to(ROOT)):runtime.digest(f) for f in sorted(files)}
        result["next_bytes"]=sum(f.stat().st_size for f in files)
        result["all_bytes_before_manifest"]=runtime.bytes_used()
        runtime.save("next/audit.json",result)
