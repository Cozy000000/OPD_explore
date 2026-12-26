"""Build the independent horizon study from complete raw panels, never partial means."""
from datetime import datetime, timezone
from statistics import mean
import csv
import io

from . import runtime
from .analysis import read
from .online_stats import (paired,conditional,all_endpoints,training,testset,
                           serialize_records,scalar_panel,exact_draws,contrasts)
from .long_run import PRIMARY,EXTRA,SEEDS,CONTROLLED_PREFIX,verify_warmup
from .time_trial import SEEDS as TIME_SEEDS,METHODS as TIME_METHODS,SUPPLEMENT
from .guard_trial import SEEDS as GUARD_SEEDS,METHODS as GUARD_METHODS
from .length_audit import snapshot as extended_snapshot,section as extended_section
from .hardware_report import snapshot as hardware
from .diagnostics import integrate_checks,references,extra_text
from .risk_report import comparisons as risk_comparisons,section as risk_section
from . import math_report,unit_report,tail_effect,balance,repeat_report,cross_speed,route,regime
from . import extension_report,order_report,rescale_report,positive_report,service_report,floor_fit,head_results
from . import families,strata_report,direct_trial,common_prefix,deployment_report,long_math_report,host_load,service_repeat,shrink_report,atomic_report
from .unit_trial import METHODS as UNIT_METHODS,SEEDS as UNIT_SEEDS,PAIRS as UNIT_CONTRASTS

ROOT=runtime.ROOT/"next"
PANELS={
    "exploratory":("",PRIMARY,SEEDS),
    "controlled":(CONTROLLED_PREFIX,PRIMARY+EXTRA,SEEDS),
    "budget":("budget-",TIME_METHODS+SUPPLEMENT,TIME_SEEDS),
    "guard":("guard-",GUARD_METHODS,GUARD_SEEDS),
    "unit":("unit-",UNIT_METHODS,UNIT_SEEDS),
}
WORK={
    "paired_fast":("GSM8K，优化解码与打包，256",48),
    "paired_original":("GSM8K，原解码与填充，256",12),
    "pairs_grid":("GSM8K，网格对照，256",18),
    "pairs_allocation":("GSM8K，分配方案，256",36),
    "pairs_adaptive":("GSM8K，方差约束，256",36),
    "pairs_longer":("GSM8K，最长 512",12),
    "pairs_code":("MBPP+，最长 256",12),
    "pairs_large_teacher":("14B 教师，最长 256",12),
    "pairs_large_student":("4B 学生，原解码，最长 256",12),
    "pairs_live":("变长注意力解码，256",36),
    "pairs_risk":("变长解码，最坏方差对照，256",36),
    "pairs_challenge":("优化后变长解码，六种方法，256",72),
    "pairs_unit":("同一预算，按位置选终点，256",64),
}
TITLE={
    "full":"完整生成","exact_160":"校正 160","exact_128":"校正 128",
    "fixed_160":"固定 160","selfnorm_160":"自归一化 160",
    "lagged_160":"滞后分母 160","iid_128":"独立锚点 128","power":"共享幂律",
    "transport":"优化分配 178","matched":"同分布直接平均",
    "lowvar":"优化分配 192","quick":"优化分配 168",
    "grid2":"均匀两段","grid4":"均匀四段","fitted":"拟合网格",
    "shared_128":"共享锚点 128","spectral":"固定网格方差界",
    "adaptive":"自适应 178","guarded":"自适应 192",
    "exact_256":"校正 256","exact_320":"校正 320","initial":"初始学生",
    "adam_160":"AdamW 状态校正 160","cone_160":"AdamW 可达矩 160",
    "minimax":"最小最坏方差","robust":"方差受限分配",
    "unrestricted":"允许偏差，λ=0","penalty1":"偏差惩罚 λ=1",
    "penalty4":"偏差惩罚 λ=4","penalty19":"偏差惩罚 λ=19","analytic":"四块无偏极限",
    "unit":"最大覆盖，逐位置","cover32":"最大覆盖，32 分块","unitmean":"同终点直接平均",
    "l2":"相同终点，最小平方和",
    "adjacent":"相邻终点 178 / 179"
}
CONTRASTS=(("full","initial"),("exact_160","initial"),("exact_160","selfnorm_160"),("exact_160","fixed_160"),
           ("robust","spectral"),("robust","minimax"),("robust","power"),("robust","transport"),
           ("transport","matched"),("transport","power"),("adaptive","power"),
           ("exact_160","iid_128"),("exact_160","power"),("adam_160","exact_160"),
           ("cone_160","exact_160"),("cone_160","adam_160"))+tuple(UNIT_CONTRASTS)


def _exists(file):
    return (ROOT/(file+".json")).is_file()


def _load(file):
    return read("next/"+file+".json")


def _gate(x):
    return x["gain_pct"]>=5 and x["ci95_pct"][0]>=5


def _train_panel(name,values):
    prefix,methods,seeds=PANELS[name]
    files=[f"train/{prefix}{m}-{s}" for m in methods for s in seeds]
    exists=[f for f in files if _exists(f)]
    count=sum(_load(f)["complete"] for f in exists)
    status=dict(total=len(files),trained=count,evaluated=0)
    if count<len(files):
        return status
    if name!="exploratory":
        for s in seeds:
            verify_warmup(methods,s,prefix)
    panel=training(methods,seeds,prefix)
    comparisons=[(m,b) for m,b in CONTRASTS if m in methods and (b in methods or b=="initial")]
    draws=exact_draws(len(seeds))
    panel["contrasts"]={}
    for m,b in comparisons:
        if b=="initial":
            continue
        def last(a,k):
            return panel["arms"][a]["evaluations"][-1][k]["per_seed"]
        panel["contrasts"][m+"-vs-"+b]={k:scalar_panel(last(b,k),last(m,k),draws)
                                            for k in ("kl","fixed_kl","tail_kl","answer_nll")}
    if name=="exploratory":
        panel["distinct_warmup"]={}
        for s in seeds:
            runs=[_load(f"train/{m}-{s}") for m in methods]
            panel["distinct_warmup"][s]=[len(set(tuple(g["ids_sha256"] for g in r["updates"][j]["gpus"])
                                                for r in runs)) for j in range(10)]
    status["evaluated"]=sum(_exists(f"test/{prefix}{m}-{s}-256") for m in methods for s in seeds)
    if status["evaluated"]==len(files):
        panel["questions"]=testset(methods,seeds,prefix=prefix,compare=comparisons)
    values[name]=panel
    return status


def _pilot():
    pilot=_load("pilot")
    assert len(pilot)==24
    grid=_load("grid")
    proofs=_load("optimality_lp")
    return dict(batches=len(pilot),tokens=sum(x["tokens"] for x in pilot),
                gram_max_rel=max(x["additivity_error"] for x in pilot),
                grid_count=grid["choices"],grid_best=grid["best"],lp_checks=len(proofs),
                lp_error=max(x["abs_error"] for x in proofs),
                transport=_load("transport"),spectral=_load("spectral"))


def snapshot():
    profiles=[x for x in _load("probe") if x["batch"]==16]
    assert profiles and profiles[0]["limit"]==256
    data=dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
              source=str(runtime.PROJECT),results=str(ROOT),versions=_load("paired_fast_environment")["versions"],
              conditional=conditional(_load("conditional")),pilot=_pilot(),paired={},panels={},direct={},
              theory=_load("theory"),deficits=_load("deficits"),risk_checks=_load("spectral_checks"),
              decoder=dict(original={k:profiles[0][k] for k in ("decode_ms","kernel_count")},
                           fast={k:_load("fast_profile")[k] for k in ("decode_ms","kernel_count")},
                           fast_logits=_load("fast_logits"),packed=_load("packed_check")))
    for key,(_,n) in WORK.items():
        if not _exists(key):
            continue
        rows=_load(key)
        if len(rows)==n:
            assert len({(r["seed"],r["group"]) for r in rows})==n
            data["paired"][key]=paired(rows)
            data["direct"][key]=contrasts(rows)
    if _exists("conditional_transport") and len(_load("conditional_transport"))==6:
        data["endpoints"]=all_endpoints(_load("conditional_transport"))
    if _exists("minimax_small") and _exists("minimax_checks"):
        data["minimax"]=dict(plans=_load("minimax"),tests=_load("minimax_checks"),
                            checks=_load("minimax_small"))
    if _exists("bias_laws") and _exists("bias_checks"):
        data["bias"]=dict(rules=_load("bias_laws"),tests=_load("bias_checks"))
    if _exists("conditional_guard") and len(_load("conditional_guard"))==18:
        data["guard_audit"]=all_endpoints(_load("conditional_guard"))
        data["guard_comparisons"]=risk_comparisons(_load("conditional_guard"))
    data["hardware"]=hardware()
    data["ordered"]=order_report.snapshot()
    data["decoder_confirmation"]=direct_trial.snapshot()
    data["deployment"]=deployment_report.snapshot()
    data["longmath"]=long_math_report.snapshot()
    data["host_load"]=host_load.snapshot()
    data["extension"]=extension_report.snapshot()
    data["common_prefix"]=common_prefix.snapshot()
    data["rescale"]=rescale_report.snapshot()
    data["positive"]=positive_report.snapshot()
    data["floor_fit"]=floor_fit.snapshot()
    data["accumulation"]=strata_report.snapshot()
    data["service"]=service_report.snapshot()
    data["service_repeat"]=service_repeat.snapshot()
    data["shrink"]=shrink_report.snapshot()
    data["atomic"]=atomic_report.snapshot()
    from . import stream_results,direction_results,accum_results,cap_results,dual_results,retake_results
    data["dual"]=dual_results.snapshot()
    from . import width_results,replica_results,contract_results
    data["contraction"]=contract_results.snapshot()
    data["replica"]=replica_results.snapshot()
    data["widths"]=width_results.snapshot()
    from . import target_results
    data["targets"]=target_results.snapshot()
    data["caps"]=cap_results.snapshot()
    data["replication"]=retake_results.snapshot()
    data["accum_train"]=accum_results.snapshot()
    from . import checkpoint
    data["checkpoints"]=checkpoint.snapshot()
    data["head_probe"]=head_results.snapshot()
    data["stream"]=stream_results.snapshot()
    data["directions"]=direction_results.snapshot()
    from . import answer_results
    data["answer_length"]=answer_results.snapshot()
    data["math_transfer"]=math_report.snapshot()
    data["math_unit"]=math_report.snapshot(unit=True)
    data["unit"]=unit_report.snapshot()
    data["balance"]=balance.snapshot()
    if _exists("trace_regret_checks") and _exists("trace_regret_replay"):
        data["trace_regret"]=dict(**_load("trace_regret_checks"),**_load("trace_regret_replay"))
    data["cross_speed"]=cross_speed.snapshot()
    data["route"]=route.snapshot(data["cross_speed"])
    data["repeat"]=repeat_report.snapshot()
    data["risk_transfer"]=_load("risk_transfer") if _exists("risk_transfer") else {}
    if "pairs_challenge" in data["paired"] and _exists("challenge_selection"):
        data["challenge"]=_load("challenge_selection")
    data["integrated"]=integrate_checks()
    data["reference"]=references(PANELS)
    data["status"]={name:_train_panel(name,data["panels"]) for name in PANELS}
    data["tails"]=tail_effect.snapshot(data)
    data["regimes"]=regime.snapshot(data)
    data["extended"]=extended_snapshot(PANELS,CONTRASTS)
    data["complete"]=(all(v["total"]==v["evaluated"] for v in data["status"].values())
                      and len(WORK)==len(data["paired"]) and "endpoints" in data
                      and len(data["integrated"])==5 and "trim_long" in data["hardware"]
                      and "guard_audit" in data and set(data["extended"]["panels"])==set(PANELS)
                      and "teacher" in data["extended"]
                      and data["math_transfer"].get("complete",False)
                      and data["math_unit"].get("complete",False)
                      and len(data["unit"].get("integrals",{}))==2 and "measured" in data["unit"]
                      and set(data["risk_transfer"])=={"math","code","large_teacher","large_student"}
                      and set(data["reference"].get("panels",{}))==set(PANELS)
                      and set(data["tails"])==set(tail_effect.TAGS)
                      and data["balance"].get("complete",False)
                      and set(data["cross_speed"])==set(cross_speed.LABELS)
                      and data["repeat"].get("complete",False)
                      and data["extension"] and data["ordered"] and data["rescale"]
                      and data["positive"].get("complete",False)
                      and data["floor_fit"].get("complete",False)
                      and data["accumulation"].get("complete",False) and data["accum_train"] and data["caps"] and data["replication"]
                      and data["decoder_confirmation"].get("complete",False)
                      and data["deployment"].get("complete",False)
                      and data["service_repeat"] and data["shrink"] and data["atomic"] and data["head_probe"] and data["checkpoints"] and data["stream"] and data["directions"] and data["dual"] and data["widths"] and data["replica"] and data["contraction"] and data["targets"] and data["answer_length"]
                      and data["longmath"].get("complete",False)
                      and set(data["host_load"])=={"gsm","math"}
                      and set(data["common_prefix"])=={"gsm","math"}
                      and data["service"].get("complete",False)
                      and set(data["hardware"].get("ladder",{}))=={"gsm","math"})
    data["complete"]=bool(data["complete"])
    data["sign_tests"]=families.collect(data) if data["complete"] else {}
    data["extended_signs"]=long_math_report.combined(data["sign_tests"],data["longmath"]) if data["complete"] else {}
    return serialize_records(data)


def mdtable(headers,rows):
    def join(v):
        return "| "+" | ".join(map(str,v))+" |"
    return "\n".join([join(headers),join(["---"]*len(headers)),*map(join,rows)])


def ci(x,factor=1.,prec=2):
    return "["+", ".join(f"{k*factor:+.{prec}f}" for k in x)+"]"


def _panel_report(name,p):
    arms=p["arms"]
    initial=p["initial"]
    fixed=name not in ("budget","guard","unit")
    questions=p.get("questions")
    rows=[]
    for k,r in arms.items():
        z=r["evaluations"][-1]
        n=len(p["seeds"])
        rows.append([TITLE[k],str(z["step"]) if fixed else f"{r['mean_steps']:.1f}",
                     f"{r['time_s']/n:.2f}",f"{r['tokens']/n:,.0f}",f"{r['candidate_tps']:,.0f}",
                     f"{r['gain_pct']:+.2f}",f"{z['kl']['mean']:.4f}",f"{z['fixed_kl']['mean']:.4f}",
                     f"{z['tail_kl']['mean']:.4f}",f"{z['answer_nll']['mean']:.4f}"])
    parts=[f"种子 {', '.join(map(str,p['seeds']))}。初始新轨迹 KL 为 {initial['kl']:.4f}，固定尾部 KL 为 {initial['tail_kl']:.4f}，参考答案 NLL 为 {initial['answer_nll']:.4f}。各列是种子均值，速度用全部有效位置之和除以时间之和。",
           mdtable(["方法","步","训练秒","有效位置","token/s","增幅 %","新轨迹 KL","固定 KL","尾部 KL","答案 NLL"],rows)]
    if name=="exploratory":
        parts.append("第 1 步生成相同，反传后微小数值差异已足以使第 2 步轨迹不同。所有方法都做 10 个完整预热步，不能视作相同预热状态。保留这一轮以检查实际训练的波动。")
    else:
        parts.append("已核对同种子前 10 步的完整轨迹、LoRA 梯度、参数、Adam 一阶与二阶状态的 SHA-256，全部逐步相同。各方法之后独立更新。")
    if not fixed:
        if name=="unit":
            parts.append("本组测试不需拟合的逐位置方案，用六个新种子，每次 300 秒。六种方法采用相同的优化后变长注意力解码器，按平衡拉丁方轮换。相邻终点和同终点直接平均都是允许偏差的强对照。测试题和前几组相同。见 [对照协议](unit_protocol.json)。")
        elif name=="guard":
            parts.append("这组补充实验使用变长注意力解码器，六个新种子采用平衡拉丁方执行六种方法，每种方法在每个顺序位置出现一次。解码和训练设置见 [补充协议](guard_protocol.json)。答题评测使用其他组相同的静态解码器。测试题在各轮实验中复用。")
        else:
            parts.append("九种方法的 150 秒协议先于该面板确定。两种 AdamW 方案来自后续单步实验，作为补充对照，在每个种子的九种主要对照之后交替顺序执行，可能受测量顺序影响。")
        gap=max(r["max_gap"] for r in arms.values())
        budget=arms["full"]["budget"][0]
        parts.append(f"每个种子每种方法均取 {budget:g} 秒内最后一个完整更新，最长未用预算 {gap:.3f} 秒。额外试算下一步仅用于确认已超预算，评测恢复此前的学生参数。试算、校验、加载和评测时间均未计入训练预算。")
    if name!="exploratory":
        details=[]
        for m,r in arms.items():
            if m=="full":
                continue
            z=r["evaluations"][-1]
            details.append([TITLE[m],ci(r["ci95_pct"]),f"{z['kl']['delta']:+.4f}",
                            ci(z["kl"]["ci95"],1,4),f"{z['fixed_kl']['delta']:+.4f}",
                            ci(z["fixed_kl"]["ci95"],1,4),f"{z['tail_kl']['delta']:+.4f}"])
        parts.append(mdtable(["相对完整生成","速度增幅 95%","Δ 新 KL","95%","Δ 固定 KL","95%","Δ 尾部 KL"],details))
    if questions:
        q=questions
        base=q["initial"]
        parts.append(f"独立测试集共 {base['n']} 题。未训练学生答对 {base['correct']} 题，准确率 {100*base['accuracy']:.2f}%。下表的差值单位为百分点，置信区间对模型种子和题号同时配对重采样。")
        parts.append(mdtable(["方法","逐种子答对数","准确率 %","Δ 对完整生成","配对 95%","只计 EOS 正确 %","未结束题数"],
                    [[TITLE[k],", ".join(map(str,r["correct"])),f"{100*r['accuracy']:.2f}",
                      f"{100*r['vs_full']['delta']:+.2f}",ci(r["vs_full"]["ci95"],100),
                      f"{100*r['strict_eos']:.2f}",f"{r['truncated']:.1f}"] for k,r in q["arms"].items()]))
        if name!="exploratory":
            ctr=[]
            for key,r in q["contrasts"].items():
                m,b=key.split("-vs-")
                rec=p["contrasts"].get(key)
                ctr.append([TITLE[m]+" − "+TITLE[b],f"{100*r['delta']:+.2f}",ci(r["ci95"],100),
                            f"{r['wins']} / {r['losses']}",
                            (f"{rec['fixed_kl']['delta']:+.4f}" if rec else "—"),
                            ci(rec["fixed_kl"]["ci95"],1,4) if rec else "—"])
            parts.append(mdtable(["配对差值","Δ 正确率","95%","答对变化 + / −","Δ 固定 KL","95%"],ctr))
    return "\n\n".join(parts)


def _speed(d):
    rows=[]
    for name,v in d["paired"].items():
        for k,x in sorted(v.items(),key=lambda p:p[0]):
            if k=="full":
                continue
            rows.append([WORK[name][0],TITLE[k],f"{x['seeds']} × {x['pairs']//x['seeds']}",
                         f"{x['base_tps']:.0f}",f"{x['candidate_tps']:.0f}",f"{x['gain_pct']:+.2f}",
                         ci(x["ci95_pct"]),f"{x['time_reduction_pct']:+.2f}",
                         f"{x['token_reduction_pct']:+.2f}","是" if _gate(x) else "否"])
    return mdtable(["配对实验","方法","种子 × 批","基准 token/s","实测","增幅 %","配对 95%","省时 %","位置减少 %","速度过线"],rows)


def _direct(d):
    rows=[]
    for label,values in d["direct"].items():
        for k,q in values.items():
            candidate,base=k.split("-vs-")
            rows.append([WORK[label][0],TITLE[candidate]+" − "+TITLE[base],f"{q['gain_pct']:+.2f}",
                         ci(q["ci95_pct"]),f"{-q['time_reduction_pct']:+.2f}",
                         f"{-q['token_reduction_pct']:+.2f}"])
    return mdtable(["实验","候选相对对照","吞吐增幅 %","配对 95%","时间变化 %","监督位置变化 %"],rows)


def _risk(d):
    lines=[]
    for k,x in d["conditional"].items():
        r=x["mean_lora"]
        lines.append([TITLE["exact_"+k],x["batches"],f"{100*r['avg_rel']:.3f}",
                      f"{100*r['max_rel']:.3f}",f"{r['min_cos']:.6f}",
                      f"{100*x['mean_hidden']['max_rel']:.3f}",f"{x['max_kl']:.2e}",
                      f"{x['mean_relative_variance']:.5f}†"])
    for k,x in d.get("endpoints",{}).items():
        r=x["mean_lora"]
        lines.append([TITLE[k],x["batches"],f"{100*r['avg_rel']:.3f}",
                      f"{100*r['max_rel']:.3f}",f"{r['min_cos']:.6f}",
                      f"{100*x['mean_hidden']['max_rel']:.3f}",f"{x['kl_error']:.2e}",
                      f"{x['mse']:.5f}"])
    return mdtable(["估计器","批","平均相对误差 %","最大相对误差 %","最小余弦","最大 dH 误差 %","最大 KL 误差","相对 MSE"],lines)


def _design(d):
    rows=[]
    for k,x in {**d["pilot"]["transport"],**d["pilot"]["spectral"]}.items():
        valid=x["validation"]
        gap=x.get("certificate",{}).get("gap")
        rows.append([TITLE[k],f"{x['fit']['rounds']:.2f}",f"{valid['rounds']:.2f}",
                     f"{valid['tokens']:.0f}",f"{x['fit']['mse']:.5f}",f"{valid['mse']:.5f}",
                     "—" if gap is None else f"{gap:.2e}"])
    return mdtable(["方案","拟合轮数","验证轮数","验证 token","拟合 MSE","验证 MSE","拟合原对偶差"],rows)


def _export(d):
    math_report.export(d["math_transfer"])
    math_report.export(d["math_unit"])
    tail_effect.export(d["tails"])
    repeat_report.export(d["repeat"])
    table=io.StringIO()
    w=csv.writer(table)
    w.writerow(["panel","method","seed","updates","tokens","seconds","tps","fresh_kl",
                "fixed_kl","tail_kl","answer_nll","n_test","correct","accuracy",
                "correct_512","accuracy_512","strict_512","truncated_512"])
    for name,p in d["panels"].items():
        prefix,methods,seeds=PANELS[name]
        for m in methods:
            for s in seeds:
                r=_load(f"train/{prefix}{m}-{s}")
                e=r["evals"][-1]
                tokens=sum(t["tokens"] for t in r["updates"])
                seconds=sum(t["seconds"] for t in r["updates"])
                testing=[]
                if "questions" in p:
                    q=_load(f"test/{prefix}{m}-{s}-256")
                    testing=[q["n"],q["correct"],q["accuracy"]]
                extended=[]
                if name in d["extended"]["panels"]:
                    q=_load(f"test/{prefix}{m}-{s}-512")
                    extended=[q["correct"],q["accuracy"],q["strict_eos"],q["truncated"]]
                w.writerow([name,m,s,r["steps"],tokens,seconds,tokens/seconds,e["kl"],
                            e["fixed_kl"],e["tail_kl"],e["answer_nll"],*(testing or ["","",""]),
                            *(extended or [""]*4)])
    runtime.save_text("next/seed_results.csv",table.getvalue())
    table=io.StringIO()
    w=csv.writer(table)
    w.writerow(["panel","method","n","seeds","total_tokens","total_seconds","tokens_per_second",
                "relative_gain_pct","ci95_lower","ci95_upper","time_reduction_pct","mean_step_rel_l2"])
    for label,v in d["paired"].items():
        for k,x in v.items():
            w.writerow([label,k,x["pairs"],x["seeds"],x["tokens"],x["time_s"],x["candidate_tps"],
                        x["gain_pct"],*x["ci95_pct"],x["time_reduction_pct"],x["gradient_rel_mean"]])
    runtime.save_text("next/speed.csv",table.getvalue())


def _front(d):
    parts=["# A800 全词表 OPD，师生通信、生成与梯度误差",
           f"生成时间 {d['created_utc']}。{'全部核心面板完成。' if d['complete'] else '阶段报告，只汇总已完整结束的对照组。'}",
           "## 先看结论",
           "每次训练使用两张 A800 80 GB。后期启用物理 0 至 5 号卡并行运行三组实验。主训练实验用 Qwen3-8B 教师、0.6B 学生，冻结嵌入和输出头，更新 Q、V 的 LoRA。每个监督位置计算 151,936 词的反向 KL。整步计时包含生成、师生前向、损失、反向、梯度通信和优化器。另行报告训练输出头的师生分卡实验及改变 KL 方向的对照，各组计时和样本分开统计。"]
    if d["complete"]:
        parts+=["建议先看[研究导读](START_HERE.md)和[中文摘要](research_brief.md)。主稿讨论[可训练头通信](head_draft.pdf)，另有[生成预算草稿](paper_draft.pdf)、[完整推导](proof.md)和[逐种子结果](seed_results.csv)。"]
    h=d["hardware"]
    if d["decoder_confirmation"].get("complete"):
        parts.append(direct_trial.headline(d["decoder_confirmation"],ci))
    elif "timing" in d["ordered"]:
        a,b=[d["ordered"]["timing"][k]["ordered_vs_flash"] for k in ("gsm","math")]
        parts.append(f"**新一轮完整生成对照。** 同一后端的原版和最终版各测 48 个配对起点。GSM8K 实际监督吞吐增加 {a['gain_pct']:.2f}%，MATH 整数增加 {b['gain_pct']:.2f}%。每步都核对两卡生成、KL、梯度、参数和优化器状态。")
    if "compact_long" in h:
        r=h["compact_long"]
        parts.append(f"**第一版完整生成优化。** 相对同一变长注意力后端的原解码器，三个种子各配对训练 100 步。实际吞吐从 {r['base_tps']:,.0f} 提到 {r['candidate_tps']:,.0f} token/s，"
             f"增幅 **{r['gain_pct']:.2f}%**，按种子重采样的 95% 区间 {ci(r['ci95_pct'])}%。"
             "逐步核对生成 token、KL、LoRA 梯度、参数和 AdamW 状态，全部一致。三个种子的区间只描述本次观测波动。")
    if "long" in d["ordered"]:
        v=d["ordered"]["long"]
        parts.append(f"**额外的完整轨迹加速。** 在上述组合上继续替换算子。另测三个种子各 100 步，逐步校验一致。相对第一版组合的吞吐增量为 {v['gain_pct']:+.2f}%（95% 区间 {ci(v['ci95_pct'])}%）。不把来自不同配对的增幅相加。")
    if d.get("head_probe"):
        parts.append("**输出头解冻会改变最少通信量。** 在连续实数的独立输入模型下，同时训练秩 8 输出适配器的两个因子时，双向协议从 592 个位置起才比直接传教师隐状态节省坐标。在 8,192 个位置上，若返回完整头梯度，直接传教师状态已达到下界。这是与以下生成实验分开的[定理](head_communication.md)和[实测](head_experiments.md)。")
    if "pairs_unit" in d["paired"]:
        x=d["paired"]["pairs_unit"]["unit"]
        ctr=d["direct"]["pairs_unit"]
        parts.append(f"**随机生成终点的速度与偏差。** 在同一个优化解码器上，以 64 个同起点批次比较完整生成和四终点方案。"
             f"实际监督吞吐从 {x['base_tps']:,.0f} 提到 {x['candidate_tps']:,.0f} token/s，增幅 **{x['gain_pct']:.2f}%**，95% 区间 {ci(x['ci95_pct'])}%。"
             f"时间少 {x['time_reduction_pct']:.2f}%，实际监督位置也少 {x['token_reduction_pct']:.2f}%。"
             f"同计划预算下，相对幂律 {ctr['unit-vs-power']['gain_pct']:+.2f}%，相对同终点直接平均 {ctr['unit-vs-unitmean']['gain_pct']:+.2f}%，相对有偏的 178 / 179 轮 {ctr['unit-vs-adjacent']['gain_pct']:+.2f}%。"
             "截断提供主要速度收益，校正改变梯度估计。两条路线的百分比来自不同试验，不应相加。")
        r=d["unit"]["integrals"]
        if len(r)==2:
            a,b=[r[k]["methods"]["unit"]["mean_lora"]["max_rel"] for k in ("gsm","math")]
            parts.append(f"**精度边界。** 逐分支按概率加权后，GSM8K 与 MATH 整数子集各 18 个新起点的最大 LoRA 梯度相对误差为 {100*a:.3f}% 和 {100*b:.3f}%。"
                f"在实际抽样测速时，单次更新的平均相对误差达到 **{100*x['gradient_rel_mean']:.1f}%**。"
                "保证针对完整潜在轨迹上的梯度条件均值。若要求每个实际更新的误差都低于 1%，该随机方案不通过。")
    if d["balance"].get("complete"):
        r=d["balance"]["tasks"]
        q=[r[k]["contrasts"]["l2-vs-unit"] for k in ("gsm","math")]
        parts.append(f"**在相同终点上重新分配权重。** 相对原四终点校正，利用观测到的回答长度最小化后两行的期望权重平方和。"
              f"在各 24 个新起点上，GSM8K 与 MATH 整数子集的实际 LoRA 相对 MSE 降幅为 {q[0]['reduction']:+.2f}% 与 {q[1]['reduction']:+.2f}%。正数表示降低。"
              "系数平方和的理论保证只适用于规定的目标，不能据此推出答题质量提高。")
    if len(d["route"])==5:
        names=cross_speed.LABELS
        decision=d["route"]
        selected=[names[k] for k,v in decision.items() if v["candidate"]]
        matching=sum(x["candidate"]==x["passes_gate"] for x in decision.values())
        parts.append(f"**哪些任务值得缩短生成。** 每项先用 12 次完整更新预测，再用 48 组独立起点对照。"
          f"规则选择缩短生成的场景包括{'、'.join(selected)}。五项中有 {matching} 项与后续实测门槛一致。"
          "判定只关乎监督位置吞吐。规则利用了前期训练现象，五个工作负载的验证不能证明普遍有效。")
    if d["rescale"]:
        gs,ms=[d["rescale"][k]["groups"] for k in ("gsm","math")]
        parts.append(f"**生成上限会影响实测收益。** 在相同潜在轨迹上，将训练上限从 256 改成 1,024。相对各自上限的完整生成，四终点投影在 GSM8K 的吞吐增幅由 {gs['256']['gain']:+.2f}% 变为 {gs['1024']['gain']:+.2f}%，MATH 整数由 {ms['256']['gain']:+.2f}% 变为 {ms['1024']['gain']:+.2f}%。这组测试比较同起点更新。另设 1,024 上限的独立训练检验。")
    if d["service"].get("complete"):
        a,b=[d["service"]["tasks"][k]["arms"]["vllm-l2"]["rate"] for k in ("gsm","math")]
        parts.append(f"**换用 vLLM 后。** 四终点投影相对 vLLM 完整生成的实际位置吞吐，GSM8K 变化 {a['gain_pct']:+.2f}%（95% 区间 {ci(a['ci95_pct'])}%），MATH 整数变化 {b['gain_pct']:+.2f}%（{ci(b['ci95_pct'])}%）。每卡 16 条请求，按步更新 LoRA，计入导出和读取耗时。外部引擎的严格前缀检验曾失败，吞吐汇总保留所有分叉。")
    if d["positive"].get("complete"):
        a,b=[d["positive"]["branch"][k] for k in ("gsm","math")]
        parts.append(f"**最坏方差和平均梯度误差要分开看。** 六终点方案要求每个已见位置至少获得均匀权重的 4/17。最坏均方误差降至全批位置梯度方差的 13/17 以内。在各 36 个真实起点上，LoRA 相对 MSE 比四终点投影在 GSM8K 高 {-a['reduction']:.2f}%，在 MATH 整数高 {-b['reduction']:.2f}%。")
    results=[]
    for label,key,m in (("GSM8K 100 步","controlled","exact_160"),
                        ("GSM8K 150 秒","budget","exact_160"),
                        ("GSM8K 150 秒","guard","robust"),
                        ("GSM8K 300 秒","unit","unit"),
                        ("MATH 整数 150 秒","math_transfer","robust"),
                        ("MATH 整数 150 秒","math_unit","unit")):
        group=d["panels"].get(key,d.get(key,{}))
        if "questions" not in group:
            continue
        panel=group.get("panel",group)
        if m not in panel["arms"]:
            continue
        y=panel["arms"][m]
        z=y["evaluations"][-1]
        q=group["questions"]["arms"]
        r=q[m]["vs_full"]
        results.append([label,TITLE[m],len(panel["seeds"]),f"{y['gain_pct']:+.2f}",
            f"{z['kl']['delta']:+.4f}",f"{z['fixed_kl']['delta']:+.4f}",f"{z['tail_kl']['delta']:+.4f}",
            f"{100*q['full']['accuracy']:.2f}",f"{100*q[m]['accuracy']:.2f}",
            f"{100*r['delta']:+.2f}",ci(r["ci95"],100)])
    if results:
        parts+=["**独立训练的结果。** 各组列出主要候选相对组内完整生成的差异，其他方法保留在下文。KL 差越负越好，准确率差越正越好。GSM8K 用 256 上限，MATH 本地整数留出集用 512 上限。区间跨零不足以断言等效。不同解码器、任务和预算的绝对速度不能直接横比。",
             mdtable(["实验","候选","种子","吞吐 Δ%","Δ 新 KL","Δ 固定 KL","Δ 尾部 KL",
                      "完整准确率 %","候选准确率 %","差值 pp","95% pp"],results)]
    if d["math_unit"].get("complete") and "unit" in d["panels"]:
        g,m=d["panels"]["unit"],d["math_unit"]
        x=g["arms"]["unit"]
        y=m["panel"]["arms"]["unit"]
        z=m["questions"]["contrasts"]["unit-vs-unitmean"]
        parts.append(f"**任务差异。** 独立等时训练时，四终点校正的实际监督吞吐在 GSM8K 上变化 {x['gain_pct']:+.2f}%，"
             f"在 MATH 整数子集上变化 {y['gain_pct']:+.2f}%。后者每步节省的时间抵不过少生成的有效位置。"
             f"在该组内，相对同终点直接平均，校正后答题准确率变化 {100*z['delta']:+.2f} 个百分点，配对 95% 区间 {ci(z['ci95'],100)}。"
             "不能把单步耗时或 KL 下降解读为普遍的吞吐或准确率优势。")
    if d["repeat"].get("complete"):
        rows=[]
        for k,name in repeat_report.NAMES.items():
            a=d["repeat"]["groups"][k]["comparisons"]
            for method,desc in (("unit","四终点原校正"),("l2","四终点投影"),("positive","六终点保底")):
                if method=="positive":
                    if not d["floor_fit"].get("complete"):
                        continue
                    x=d["floor_fit"]["groups"][k]["comparisons"]["posmean"]
                    z=x["sign"]
                else:
                    x=a[method+"-vs-unitmean"]
                    z=x["tail_sign"]
                rows.append([name,desc,f"{x['early_kl']['delta']:+.5f}",f"{x['tail_kl']['delta']:+.5f}",
                             f"{z['lower']}/12",f"{z['holm']:.5f}",f"{x['accuracy']['delta']*100:+.2f}",
                             ci(x["accuracy"]["ci95"],100)])
        parts.extend(["**固定训练 100 步。** 每项任务 12 对种子，比较校正与各自相同终点的直接平均。主检验为固定轨迹的 161 至 256 位 KL，按种子做双侧符号检验。四终点的四次比较统一校正。六终点试验另行设计，复用种子，两次比较单独校正。准确率是描述性结果。",
          mdtable(["任务","方案","Δ 前段 KL","Δ 尾部 KL","尾部更低","校正 p","Δ 准确率 pp","95% pp"],rows)])
    parts.append("生成预算方向的稿件聚焦自然结束长度未知、当前批 token 均值、非负有界权重和解码预算之间的可达边界。固定停止分布的对照能分开检查时间收益与条件偏差。")
    counts=[
        [title,f"{d['status'][k]['trained']} / {d['status'][k]['total']}",
         f"{d['status'][k]['evaluated']} / {d['status'][k]['total']}"]
        for k,title in (("exploratory","非确定性敏感性"),("controlled","确定性 100 步"),("budget","独立 150 秒"),
                        ("guard","变长解码与方差约束，150 秒"),("unit","逐位置覆盖，300 秒"))]
    for k,label in (("math_transfer","MATH 整数，分配迁移，150 秒"),
                    ("math_unit","MATH 整数，逐位置覆盖，150 秒")):
        if d[k]:
            a=d[k]
            anchors=sum(_exists("math/"+m+"-512") for m in ("teacher","initial"))
            counts.append([label,f"{a['trained']} / {a['total']}",f"{a['evaluated']-anchors} / {a['total']}"])
    for k,r in d["repeat"].get("status",{}).items():
        counts.append([repeat_report.NAMES[k]+"，固定 100 步同终点复验",
                       f"{r['trained']} / {r['total']}",f"{r['evaluated']} / {r['total']}"])
    for k,r in d["floor_fit"].get("status",{}).items():
        counts.append([repeat_report.NAMES[k]+"，六终点后续训练",
                       f"{r['trained']} / {r['total']}",f"{r['evaluated']} / {r['total']}"])
    for k,r in d["deployment"].get("status",{}).items():
        counts.append([repeat_report.NAMES[k]+"，完整生成分别训练 300 秒",
                       f"{r['trained']} / {r['total']}",f"{r['tested']} / {r['total']}"])
    if d.get("longmath"):
        x=d["longmath"]
        counts.append(["MATH 整数，1,024 上限 450 秒",f"{x['trained']} / 36",f"{x['tested']} / 36"])
    parts.append(mdtable(["训练面板","训练完成数","评测完成数"],counts))
    parts.append("GSM8K 主评测上限 256，另用 512 检查长度敏感性。MATH 使用训练题的本地整数留出集，主评测上限 512。两项任务的初始学生和教师分别单独计数。固定步数的四终点复验每项使用 12 个新种子，六终点后续训练沿用同一批种子。")
    return "\n\n".join(parts)


def _research(d):
    t=d["pilot"]
    v=d["deficits"]
    s=d["risk_checks"]
    x=d["paired"]["paired_fast"]["exact_160"]
    c=d["conditional"]["160"]
    return f"""## 为什么换优化方向

[上一轮报告](../report.md) 单独测试了精确投影、显存和通信。全步骤中生成占比高，需要把生成开销纳入优化。这一轮的生成预算研究继续在所有已见位置计算 151,936 词的 Reverse KL，优化哪些位置需要生成。本地解码器在同一起点和采样流下通过了前缀检查。外部引擎的分叉单独列出。没有用冻结轨迹进行训练。

### 两个终点的可运行版本

在第 160 轮观察两卡累计的有效位置数 n 和仍未遇到 EOS 的回答数 a。完整批最多有 U = n + 96a 个位置。如果没有活跃回答就返回已见均值。否则以 f = min(n/U, 0.75) 的概率停下并使用均值 P。继续到自然结束或 256 轮的分支用 (G − fP)/(1 − f)，G 是这次完整生成的均值。两个分支加权相加恰好是 G，各位置系数非负、每次和为 1，最多为完整批等权系数的 4 倍。采样、计数、权重全部停止梯度。

在主测速中，48 个批次有 {x['stop_count']} 个在提前终点停下，{x['cap_binding_count']} 个触及 0.75 的概率上限。限定为支持当前批均值、非负归一化系数的两终点方案时，这个早停概率达到可行上界。单步的条件协方差为 f/(1−f) 乘以 (P−G) 的外积。对 AdamW，保持梯度均值依然会改变二阶矩和最终模型。

### 可投稿的理论问题

1. 给定共享随机终点分布，什么条件下存在总和为 1、无偏且有单 token 权重上限的在线规则？[定理一](proof.md) 用最大流最小割给出所有后缀质量缺口的最大值，并构造可处理任意 EOS 的因果权重。无偏性等价于缺口为零。{v['programs']} 个独立 L1 线性规划检验，最大差 {v['max_gap']:.2e}，另做 {v['variable_or_full_checks']} 次长度映射检查。
2. 给定逐批方差上限，最早能以多大概率停止？[定理二与递推](proof.md) 给出闭式解。再限制 4 倍权重后，推导出前缀均值增量类内的三项递推。{s['paths']:,} 个小序列与策略组合，{s['lp']} 次独立逆概率线性规划核查，最坏误差 {max(s['maxima'].values()):.2e}。方差是相对 token 总体方差的比例，不能直接解释为相对完整梯度的误差。
3. 怎样在指定平均深度内减小实际 LoRA 梯度噪声？联合优化停止分布和各分支对前缀增量的分配，得到凸二次透视目标与数值对偶下界。该最优性只覆盖指定的网格、权重表示、先导数据和约束。可行边界另有 {t['lp_checks']} 个无前缀均匀假设的有限线性规划作为交叉验证，最大差 {t['lp_error']:.2e}。

两终点的自归一化逆概率权重对照使用相同停止决策。其 LoRA 条件均值误差平均为 {100*c['self_normalized']['avg_rel']:.2f}%，固定截断为 {100*c['fixed']['avg_rel']:.2f}%，校正方案为 {100*c['mean_lora']['avg_rel']:.2f}%。这验证了消除条件偏差的作用。对真实训练，偏差较小的规则仍可能有更高的方差。

### 相关工作和创新边界

- [Cui 等人](https://arxiv.org/abs/1804.04215) 已对无限期折扣累计量推导最优随机终点，并与固定截断比较偏差及方差。[最大相关系数](https://arxiv.org/abs/1510.02330) 也有标准的条件期望算子表示。这里可研究的是带 EOS 的同步生成、当前批均值、单 token 权重上限和最坏风险共同施加的限制。仅以“找到了最优截断分布”作为贡献容易与已有结果重叠。
- [STOPD](https://arxiv.org/pdf/2610.21337) 已做逐回答随机锚点、分块取整、逆概率加权和滞后分母。这里的独立锚点 128 采用两段版本，分母使用上一批估计长度，不能直接套用原文速度。共享锚点 128 是把同一随机锚点用于整批的消融。
- [SH-OPD](https://arxiv.org/pdf/2611.20687) 已提出同批共享的幂律随机终点。共享幂律对照用 4 段、每段 64、指数 0.5，监督按已见 token 平均。其目标允许偏向前缀。文中方法的实验规模与这里的本地适配不同。
- [POPD 与 TOPD](https://arxiv.org/abs/2605.31490) 已在数学推理和代码生成中研究缩短生成范围。截短本身已有先例。本实验增加相同平均计划轮数下只选 178 和 179 两个相邻位置的对照，并单独检查它在完整批目标下的偏差。
- [Flash-OPD](https://arxiv.org/abs/2610.06105) 交替生成和教师验证以确定轨迹的终止时机。[DWC](https://arxiv.org/abs/2612.07748) 研究窗口化生成和候选词监督。本文只依赖学生端计数来决定是否继续，所有已见位置保留全词表目标。
- [随机望远镜求和](https://proceedings.mlr.press/v97/beatson19a.html)、[单调耦合](https://web.vu.lt/mif/s.jukna/EC_Book_2nd/Strassens-theorem.html) 和[最大流最小割](https://galton.uchicago.edu/~lalley/Courses/Columbia/HWA.pdf) 是现有数学工具。以上是针对性查重，不能证明首创或保证录用。"""


def _protocol(d):
    e=d["decoder"]
    orig=e["original"]
    fast=e["fast"]
    packed=e["packed"]
    p=d["pilot"]
    x=d["paired"]["paired_fast"]
    versions="、".join(f"{k} {v}" for k,v in d["versions"].items())
    return f"""## 实验协议和限制

- 每组两张 NVIDIA A800-SXM4-80GB。初始实验在 0、1 号卡上运行。12 月 25 日 21:04 UTC 起，2、3 号卡并行执行解码器独立等时训练，4、5 号卡并行执行 MATH 长回答训练，原队列继续使用 0、1 号卡。各组只有两个进程参与梯度归约，共享主机资源。计时只在同组的对照间比较。三组的设备标识、并发观测和对应实验见[硬件记录](parallel_observation.json)。数据并行主实验中每卡各放一份师生模型，16 条问题，合计 32 条。教师 Qwen3-8B，学生 Qwen3-0.6B，冻结输出头和绑定嵌入。LoRA 只作用于 Q/V，rank 8、alpha 16。AdamW 学习率 1e−5，BF16 主干，学生残差与 LoRA 参数 FP32。软件版本为 {versions}。师生分卡实验则每组 16 条回答，主干外还训练学生输出头的两个低秩因子，见下方的通信与训练分项。
- 学生使用关闭思考模板的完整 softmax，温度 1，无 top-k 或 top-p。自然 EOS 参与监督。每位置 LM Head 使用 BF16 操作数和 FP32 logits 分块归约。所有方案均用相同的学生梯度通信和分块损失。上限默认 256。
- 快速解码采用预打包冻结投影、每轮生成前刷新 LoRA、融合归一化和 RoPE，训练阶段用变长 FlashAttention。批量 16 的单卡解码微测从 {orig['decode_ms']:.3f} 降到 {fast['decode_ms']:.3f} ms/轮，单步 kernel 数从 {orig['kernel_count']} 降到 {fast['kernel_count']}。同一强制前缀下，两个适配器状态的平均 logits 相对差最大 {max(a['rel']['mean'] for a in e['fast_logits'])*100:.3f}%，平均 KL 最大 {max(a['kl']['mean'] for a in e['fast_logits']):.2e}。引擎之间并非逐位等价。单批打包前后 LoRA 相对差 {100*packed['comparison']['lora']['rel_l2']:.3f}%。这里是本地解码器内部对照。vLLM 的单独配对不采用跨引擎逐位比较。所有试验都使用封闭同步批次。
- 先导阶段固定种子 19、29 共 16 批拟合，种子 41 的 8 批验证，合计 {p['tokens']:,} 个真实位置。先导批用原解码和填充。32-token 分块 VJP 的可加性相对误差最大 {100*p['gram_max_rel']:.3f}%。验证指新批次与新随机流，仍来自同一训练问题池。初筛包括 {p['grid_count']:,} 个网格配置。速度和训练使用独立于拟合的种子。
- 主测速按共同状态交叉配对。每批切换方法前恢复 LoRA 和优化器，只提交完整生成的更新。题目、随机流、解码器、训练计算保持一致，每个方法都重新采样并进行真实反传，逐 token 检查共同前缀及 EOS。每个方法恰好在四种顺序上各出现 {x['full']['position_counts'][0]} 次。时间含在线生成、师生前向、KL、反传、计数与梯度通信和优化器，采用两卡同步后较慢端的墙钟，不含加载、预编译和结果记录。
- 配对速度是监督位置总量除以总秒数，再相对该实验的完整生成基线计算增幅。按种子和种子内配对批次分层重采样 20,000 次，报告百分位 95% 区间。速度门槛为点估计和区间下界都至少 5%。跨工作负载只对各自的本地基线解释。MBPP+ 用本地 378 条提示中的训练部分做吞吐迁移检查，没有评测代码正确性。大模型对照使用本地 Qwen3-14B 教师或 Qwen3-4B-Instruct-2507 学生。
- 独立训练用本地 GSM8K 训练文件的 1,319 道题，前 1,191 道循环洗牌，末尾 128 道留出。每轮训练从相同模型初始化，前 10 个完整更新计入预算，之后各方法在自己的学生上重新采样。新轨迹 KL 每次从当前学生生成到 EOS 或 256，固定 KL 将各模型放在同一种子的初始学生轨迹上比较，尾部为固定轨迹第 161 个及以后的位置。参考答案 NLL 只计算给定问题后原始标签文本，不附加 EOS。所有验证均计算全词表反向 KL。
- 原七组独立训练的 KL 差值按配对种子枚举所有有放回的重采样。固定 100 步复验每任务 12 个种子，改用 20,000 组随机配对重采样。小样本区间只描述本次观测波动。GSM8K 测试用另一个本地文件的 1,319 道题，逐字比对与训练文件无交集。贪心生成最多 256 个新 token，优先提取四个井号后的数字，否则取最后一个数字，绝对容差 1e−6。未结束回答也按此判分并另报只计 EOS 正确率。正确率差值按种子和题号双向配对重采样 10,000 次。多个次要对照未做多重比较校正，区间包含零不证明等价或无损。"""


def compose(d):
    pieces=[_front(d),*direct_trial.section(d["decoder_confirmation"],mdtable,ci),
            *deployment_report.section(d["deployment"],mdtable,ci),
            *host_load.section(d["host_load"],mdtable,ci),
            _hardware(d["hardware"]),*order_report.section(d["ordered"],mdtable,ci),_research(d),
            "## 配对端到端速度",_speed(d),
            "### 直接对比相同起点的两个截断方法",
            "本表的时间和位置按候选值除以对照值再减 1。正值表示增加。吞吐上升时，每步耗时仍可能增加。",_direct(d),
            "## 分支积分与独立自动微分对照",
            "每个策略在三个种子各两批上逐分支计算真实 LoRA 反传，再按概率积分。前五项误差指标都针对条件均值。参考值使用相同完整轨迹的隐藏状态和独立 FP32 全词表自动微分。相对 MSE 除以完整 LoRA 梯度范数平方。† 标记两终点实验记录的相对条件方差，未叠加均值误差平方。",
            _risk(d),"## 先导数据上的设计与交叉验证",_design(d),
            "共享幂律与优化分配 178 的计划轮数相同。同分布直接平均与优化分配 178 使用完全相同的停止预算，前者按已见位置直接平均，用来分离截断带来的时间收益和权重选择的统计影响。先导误差由分段 Gram 计算，硬件速度和训练质量单独实测。"]
    if "challenge" in d:
        z=d["paired"]["pairs_challenge"]
        x=d["direct"]["pairs_challenge"]["exact_160-vs-fixed_160"]
        a=d["direct"]["pairs_challenge"]["robust-vs-power"]
        pieces+=["## 加快完整生成后，截断还剩多少收益",
            f"根据先前完整生成、逐位一致的配对结果，在跳过失活行与合并记账两个版本中选择吞吐增幅更高者（{d['challenge']['name']}）。"
            "本组采用 12 个新种子，每种子 6 个模型状态，每种方法在六个执行顺序位置各出现 12 次。截断策略与完整生成都用该解码器。本组只改变运行环境，不改变完整生成优化本身的验收规则。见 [对照协议](challenge_protocol.json)。",
            mdtable(["方法","实际 token/s","相对完整 %","95%","平均毫秒/步","单次梯度相对 L2 均值 %"],[
                [TITLE[k],f"{v['candidate_tps']:,.0f}",f"{v['gain_pct']:+.2f}",ci(v["ci95_pct"]),
                 f"{v['mean_seconds']*1000:.1f}",f"{v['gradient_rel_mean']*100:.2f}"] for k,v in z.items()]),
            f"校正 160 相对固定 160 的吞吐变化为 {x['gain_pct']:+.2f}% {ci(x['ci95_pct'])}，"
            f"每步用时变化 {-x['time_reduction_pct']:+.2f}%。方差受限分配相对共享幂律的吞吐变化为 {a['gain_pct']:+.2f}% {ci(a['ci95_pct'])}。"
            "固定截断始终丢弃超过 160 的部分，校正方案会继续一部分完整轨迹。单次梯度差包括随机方差和系统偏差，不能用它直接估计偏差。"]
    pieces+=risk_section(d,mdtable,ci,TITLE)
    pieces+=unit_report.section(d,mdtable,ci,TITLE)
    pieces+=balance.section(d["balance"],mdtable,ci,TITLE)
    if "trace_regret" in d:
        rv=d["trace_regret"]
        spec=rv["families"][0]
        p=rv["replay"]["pairs_unit"]
        m=rv["replay"].get("cross_math")
        suffix=(f"在 MATH 整数的 {m['count']} 个批次中，新系数有 {m['equalized_lower']} 批的 D 更低，"
                f"与逐批最优 D 的平均差距从 {m['average'][0]:.6f} 变为 {m['average'][1]:.6f}。") if m else ""
        pieces+=["### 能否在每种长度下都选到平方和最小的权重",
             "第 133 轮以前完全相同的两批回答，可能在第 134 轮全部结束，也可能一直生成到 256 轮。这两种延伸要求的最佳第二行权重不同。因此在第 18 节规定的观测条件下，不存在同时取得每种长度最小平方和的在线策略。原投影方案也无法在所有长度上同时得到改进。",
             f"用第 133 轮新位置贡献的均值增量平方归一化，最小最坏差距由系数 {spec['equalized']:.6f} 达到。在主配置，其 D 相对逐批最优值的差距上界为 {rv['max_d_gap']:.2e}。"
             f"在 {len(rv['families'])} 套参数、{rv['paths']:,} 种长度的二次规划核对中，界的最大数值违反量为 {rv['errors']['excess']:.2e}。"
             f"在 GSM8K 原有 {p['count']} 个完整批次的长度回放中，新系数有 {p['equalized_lower']} 批比原投影的 D 更低。{suffix}该结论关乎未知长度的最坏情况，剩余改进空间很小。GPU 对照保留原投影权重。",
             "[定理八和证明](proof.md) · [二次规划](trace_regret_checks.json) · [实测长度回放](trace_regret_replay.json)"]
    pieces+=positive_report.section(d["positive"],mdtable,ci)
    pieces+=cross_speed.section(d["cross_speed"],mdtable,ci)
    pieces+=route.section(d["route"],mdtable,ci)
    pieces+=rescale_report.section(d["rescale"],mdtable,ci)
    pieces+=long_math_report.section(d["longmath"],mdtable,ci)
    pieces+=service_report.section(d["service"],mdtable,ci)
    pieces+=service_repeat.section(d["service_repeat"],mdtable)
    pieces+=shrink_report.section(d["shrink"],mdtable,ci)
    pieces+=atomic_report.short(d["atomic"],mdtable)
    for name,title in [("controlled","独立 100 步训练"),("budget","等时间训练，五个新种子"),
                       ("guard","变长解码等时间训练，六个新种子"),
                       ("unit","最大覆盖策略，300 秒独立训练"),
                       ("exploratory","敏感性分析，非确定性反传")]:
        if name in d["panels"]:
            pieces+=["## "+title,_panel_report(name,d["panels"][name])]
    pieces+=extra_text(d,mdtable,ci,TITLE)
    pieces+=extended_section(d,mdtable,ci,TITLE)
    pieces+=math_report.section(d["math_transfer"],mdtable,ci,TITLE)
    pieces+=math_report.section(d["math_unit"],mdtable,ci,TITLE)
    pieces+=regime.section(d["regimes"],mdtable,TITLE)
    pieces+=tail_effect.section(d["tails"],mdtable,ci,TITLE)
    pieces+=repeat_report.section(d["repeat"],mdtable,ci,TITLE)
    pieces+=floor_fit.section(d["floor_fit"],mdtable,ci)
    pieces+=extension_report.section(d["extension"],mdtable,ci)
    pieces+=common_prefix.section(d["common_prefix"],mdtable,ci)
    pieces+=strata_report.section(d["accumulation"],mdtable,ci)
    from . import accum_notes,cap_notes,retake_notes
    pieces+=accum_notes.short(d["accum_train"],mdtable)
    pieces+=cap_notes.short(d["caps"],mdtable)
    pieces+=retake_notes.short(d["replication"],mdtable)
    from . import stream_notes,direction_notes,dual_notes
    from . import checkpoint_notes
    pieces+=head_results.section(d["head_probe"],mdtable)
    pieces+=checkpoint_notes.short(d["checkpoints"],mdtable)
    pieces+=stream_notes.section(d["stream"],mdtable,brief=True)
    pieces+=dual_notes.short(d["dual"],mdtable,ci)
    from . import width_notes,replica_notes,contract_notes
    pieces+=width_notes.short(d["widths"],mdtable,ci)
    pieces+=replica_notes.short(d["replica"],mdtable,ci)
    pieces+=contract_notes.short(d["contraction"],mdtable,ci)
    if (ROOT/"directional.md").is_file():
        pieces.append("精确连续通信还可以分开限制两个方向。对 512 个位置、秩 8，学生先发 395 个位置的状态才有机会节省回传。推导包括按位置的损失汇总、一个非一般位置的反例和 19,300 项受限雅可比检查，见[发送预算与回传下界](directional.md)。")
    if (ROOT/"tilt.md").is_file():
        pieces.append("对可训练输出头，含任意固定正反向权重的混合 KL 保留该双向边界。纯正向 KL 可利用低秩子空间进一步压缩，但会改变目标。秩 8、8,192 个位置、含一个损失标量时，局部最少实数坐标从 17,992,633 变为 9,726,841。假设当前权重公开，详见[正向与混合 KL 的可训练头推导](tilt.md)。")
    pieces+=direction_notes.short(d["directions"],mdtable)
    from . import answer_notes,target_notes
    pieces+=answer_notes.short(d["answer_length"],mdtable)
    pieces+=target_notes.short(d["targets"],mdtable)
    pieces+=families.section(d["sign_tests"],mdtable)
    if d.get("extended_signs"):
        z=d["extended_signs"]
        pieces.append(f"看到 MATH 在 1,024 长度下的速度增益后，追加两项长生成训练比较，见长回答训练一节。保留前 20 项的联合校正，再将九组 22 项一起校正。组内和合并后的显著项分别有 {z['local']} 和 {z['joint']} 项。方向及未校正的 p 值详见[22 项完整表](sign_tests_extended.csv)。")
    pieces+= [_protocol(d),f"""## 复核入口

- 主报告 {ROOT}/report.md
- 完整证明与反例 [proof.md](proof.md)
- 结构化汇总 [summary.json](summary.json)，速度 [speed.csv](speed.csv)，逐种子表 [seed_results.csv](seed_results.csv)
- 单批记录 [paired_fast.json](paired_fast.json)，分支积分 [conditional.json](conditional.json)，定时方案 [budget_protocol.json](budget_protocol.json)
- 原始训练、测试、适配器和图分别位于 {ROOT}/train、test、adapters、figures
- 源码与命令 {runtime.PROJECT}/README.md
"""]
    if str(runtime.ROOT)=="/data/czy-opd-20261223":
        pieces+=["## 本次运行的中断与复核",
            "2026 年 12 月 25 日 23 时 54 分 UTC，等时解码实验已保存 GSM8K 全部 24 个学生的两种上限评测。汇总函数把共同步数总计和逐种子分布都命名为 common，构造字典时报重名错误。总计保留原名，分布改为 common_per_seed。复用原评测文件核对每一步和全部判分，没有重选种子或追加样本。",
            "2026 年 12 月 25 日 21 时 22 分 UTC，vLLM 的 GSM8K 试验在写入 10 个状态后遇到 NCCL 超时。两卡同步记录诊断的复跑定位到种子 4337 的第 5 个计时状态。第 2 个进程中，1 条回答在第 98 个位置开始分叉，长度由 146 变为 145，早于两个短上限。保留[原始中断前部分记录](service_gsm_interrupted.json)与[失败状态](service_gsm_mismatch_4337_4.json)。按[后续方案](service_followup.json)完整重跑两任务，严格通过标准和性能比较分开，不将原始中断部分计入全量结果。",
            "早期发生两次进程终止，状态码为 143。一个未完成种子中的两组局部计时和一次训练的前 10 步没有单独计入样本，按相同种子重新运行。训练只汇总完整记录。",
            "2026 年 12 月 25 日 10 时 38 分 UTC，四终点复验在完成全部 48 个 GSM8K 学生的 256 上限评测后，启动 512 上限进程时因 0 号卡空闲显存低于 70 GiB 保护门槛而退出。15 时 38 分 UTC 复核两卡空闲后恢复。保留校验通过的 256 结果，单独完成 512，等待和重启均未计入训练时间。",
            "2026 年 12 月 25 日，GSM8K 150 秒组的 512 上限评测在 55 个适配器中完成 31 个后遇到一次 CUDA 启动错误。未完成的评测没有写入成绩。重新启动后复用已通过来源与适配器校验的完整记录，补测缺失项。中断后的首次设备查询显示两卡不可纠正 ECC 计数均为 0，无法由此确定根因。训练和主评测已在此前完成。"]
    return "\n\n".join(pieces)


def write():
    from .offline import save
    d=snapshot()
    _export(d)
    floor_fit.export(d["floor_fit"])
    if d["complete"]:
        from .brief import render
        families.export(d["sign_tests"])
        deployment_report.export(d["deployment"])
        long_math_report.export(d["longmath"],d["extended_signs"])
        strata_report.export(d["accumulation"])
        runtime.save_text("next/research_brief.md",render(d,mdtable,ci))
        from .guide import page
        runtime.save_text("next/START_HERE.md",page(d,mdtable,ci))
    else:
        from .guide import progress
        runtime.save_text("next/START_HERE.md",progress(d,ci))
    runtime.save("next/summary.json",d)
    runtime.save_text("next/report.md",compose(d))
    save()
    return d


def _hardware(h):
    rows=[]
    for m in ("fast","window64","flash"):
        if m not in h:
            continue
        d=h[m]
        rows.append([m,f"{d['decode_ms']:.3f}",d["kernels"],f"{d['worst_mean_kl']:.2e}",
                     f"{100*d['worst_mean_relative']:.3f}",f"{100*d['worst_mean_agreement']:.2f}"])
    parts=["## 保留完整生成的工程对照",
         "下表是批量 16 的单卡短测。使用相同输入前缀，将每种解码器分别与原始模型比较。列出初始化与非零 LoRA 两个状态下较差的均值。各解码器都计算完整词表，BF16 的计算顺序会影响采样，不能直接把跨引擎时间比称为相同轨迹的增益。",
         mdtable(["解码路径","毫秒/轮","单轮 kernel 数","平均 KL","相对误差 %","top-1 一致 %"],rows)]
    if "trim" in h:
        parts.append(f"**静态缓存分桶。** 每次根据已知的提示宽度和解码轮次选择一个 CUDA Graph。KV 不移动，只跳过全被掩码的右侧列。32、64、128 三种分桶共用 {h['trim_positions']:,} 个有效增量位置逐项检查 logits，合计发现 {sum(h['trim_mismatches'].values())} 处差异。")
    if "join_probe" in h:
        v=h["join_probe"]
        parts.append(f"**合并 LoRA 输入投影。** 将两个 rank-8 左因子追加到只读 QKV 行，生成前只刷新小矩阵。输出宽度 {v[0]['width']}。独立复核 {sum(x['active'] for x in v):,} 个有效解码位置，logits 差异数 {sum(x['mismatch'] for x in v):,}。具体可复现性依赖数据类型、矩阵形状及 cuBLAS 实现。")
    rows=[]
    if "join_diagnostics" in h:
        r=h["join_diagnostics"]
        counts=r["widths"]["4112"]
        parts.append(f"合并投影在随机矩阵初筛中通过，但换为实际权重与分层激活尺度后，宽度 4,112 的 QKV 部分有 {counts[0]} 处差异，LoRA 左因子乘积有 {counts[1]} 处差异。逐层隔离时，直接拼接原结果没有触发同样的偏差。该候选未进入逐位等价测速。")
    if "parallel_adapter_probe" in h:
        parts.append("并行方案保留原始矩阵乘法的形状，把独立的 LoRA 输入投影和基础 QKV 投影调度到不同 CUDA 流，在旋转位置编码前汇合。只对通过逐位校验的方案做配对测量。")
    if "thin_screen" in h:
        best=min(min(x["diff"].values()) for x in h["thin_screen"] if x["parts"]>1)
        parts.append(f"将 LoRA 左因子的内积沿输入维度拆成多块，检查不同的累加次序。在 256 组随机尺度测试的 65,536 个输出中，多块候选与原 BF16 实现至少有 {best} 个不同。保留串行顺序的实现另测时间。")
    if "ordered" in h:
        valid=[r for r in h["ordered"] if not r["mismatch"]]
        if valid:
            parts.append(f"串行累加的 {len(h['ordered'])} 组实现中，{len(valid)} 组通过逐位测试。最快的单次 CUDA Graph 内乘法为 {min(r['us'] for r in valid):.2f} µs，原实现为 {valid[0]['reference_us']:.2f} µs。该小矩阵测量复用缓存，仅作候选筛选。")
    if "active_selection" in h:
        a=h["active_selection"]
        n=sum(x["active"] for x in h["active_probe"])
        miss=sum(x["mismatch"] for x in h["active_probe"])
        parts.append(f"用一次 Triton 调用设置注意力区间，已生成 EOS 的行只读取当前位置的 KV，所有活跃行读取原始区间。叠加在 {a['parent']} 上，复核 {a['cases']} 种形状和活跃行组合及 {n:,} 个强制前缀位置，发现 {miss:,} 处活跃 logits 差异。测速基准为未优化的变长注意力实现。")
    if "compact_selection" in h:
        z=h["compact_selection"]
        parts.append(f"**独立种子验证。** 在双流与跳过失活行的基础上把位置、计数和 EOS 状态更新合并，保留原始全词表随机数流。另测对失活行合并虚拟查询和替换低秩内积。预先记录 [筛选规则](compact_protocol.json)，在非零 LoRA 校验批上选择 {z['choice']}，使用八个未参与选择的种子复测。该行的参照仍是变长注意力完整生成。")
        parts.append(mdtable(["校准配置","活跃位置","logits 差异数","轨迹相同","非零 LoRA 耗时比"],
          [[name,sum(x["active"] for x in r),sum(x["mismatch"] for x in r),
            "是" if all(x["same"] for x in r) else "否",
            f"{mean(x['candidate_s']/x['baseline_s'] for x in r[1:]):.4f}"]
           for name in ("account","grouped","tinyaux","tinygroup") for r in [h[name+"_probe"]]]))
    for k,lab in (("trim","静态 SDPA 分桶"),("join","变长注意力合并投影"),
                  ("parallel","变长注意力双流"),("thin","变长注意力小矩阵内核"),
                  ("active","变长注意力跳过已结束行"),("compact","变长注意力组合优化")):
        for key,count in ((k,"8 × 6" if k=="compact" else "6 × 6"),(k+"_long","3 × 100")):
            if key in h:
                r=h[key]
                rows.append([lab,count,f"{r['tokens']:,}",f"{r['base_tps']:.1f}",f"{r['candidate_tps']:.1f}",
                             f"{r['gain_pct']:+.2f}",ci(r["ci95_pct"])])
    if rows:
        parts.append(mdtable(["改动","种子 × 步","每侧位置数","基准 token/s","候选 token/s","增幅 %","配对 95%"],rows))
        parts.append("每个配对都进行了完整更新，包含教师和学生。逐步核对轨迹、KL、LoRA 参数与梯度、AdamW 两个矩和步数，一旦出现差异就拒绝该组结果。短测区间按种子与批次两级重采样。百步复核按种子重采样。静态 SDPA 与变长注意力各自比较，基准速度不同。")
    for k,label in (("trim_long","静态缓存分桶"),("compact_long","变长注意力组合优化")):
        if k not in h:
            continue
        v=h[k]
        gains="、".join(f"{x:+.2f}%" for x in v["per_seed_gain"])
        parts.append(f"**{label}连续训练。** 三个种子的吞吐增幅分别为 {gains}。相同的 {v['tokens']:,} 个监督位置，基准共 {v['baseline_seconds']:.2f} 秒，候选节省 {v['saved_seconds']:.2f} 秒。"
            f"平均每步较慢端的生成阶段从 {v['base_rollout_ms']:.1f} 降至 {v['candidate_rollout_ms']:.1f} 毫秒。"
            f"每个种子连续推进同一条精确训练轨迹，两个实现每步轮换先后顺序。两侧的最终模型相同，新轨迹验证 KL 均值为 {v['final_kl']:.4f}。")
    if "ladder" in h:
        groups=[]
        labels={"flash":"变长基线","parallel":"加双流","active":"加活跃区间",
                "account":"加合并记账","grouped":"加失活行合并","tinygroup":"加串行低秩内积"}
        for task,values in h["ladder"].items():
            for k,v in values.items():
                row=["GSM8K" if task=="gsm" else "MATH 整数",labels[k],v["matched"],
                     f"{v['rollout_ms']:.1f}",f"{v['mean_wall_ms']:.1f}"]
                for key in ("overall","incremental"):
                    if key in v:
                        r=v[key]
                        row.extend([f"{r['gain_pct']:+.2f}",ci(r["ci95_pct"])])
                    else:
                        row.extend(["—","—"])
                groups.append(row)
        parts+=["### 相同起点的逐项消融",
                "锁定组合后，使用另一组六个种子，在每种任务上各取 36 个起点。每行在上一行的基础上叠加一项，百分比同时给出相对初始实现和相对前一行的吞吐增幅。各方法在每个执行顺序上出现六次。每步都真实生成、反传与更新，随后只提交基准状态。若完整轨迹或状态有差异，则不报告对应速度比。",
                mdtable(["任务","累计改动","逐位一致 / 36","生成 ms","整步 ms","总增幅 %","95%","再增 %","95%"],groups),
                "各项增量与添加次序有关。相对前一行的增幅不能视为独立的主效应，不能将各行百分比直接相加。见 [消融协议](ladder_protocol.json)。"]
    if "replica" in h:
        r=h["replica"]
        parts.append(f"独立进程复核静态基准。将逐位对照中的完整生成与确定性百步训练中的完整生成交叉匹配，共 {r['trajectory_equal']} / {r['updates']} 步的轨迹相同，{r['kl_equal']} 步的 KL 完全相同，"
                f"留存预热状态指纹相同 {r['state_equal']} / {r['states']}，验证集检查相同 {r['same_evaluation']} / {r['checks']}。")
    if "optimizer" in h:
        info=h["optimizer"]
        parts+=["## 从梯度校正扩展到 AdamW 的一步状态",
                "把相同的两分支校正用于一次完整 AdamW 状态转移，单独将短分支二阶矩投影到安全区间。继续分支多做一次前缀反向计算。对同种子完整预热到第 10、20 步的 6 个真实批次，计算早停与继续两个分支的条件均值。二阶矩新增量按新缓冲量减去衰减后的旧值计算。"]
        rows=[]
        for key,label in (("gradient","梯度"),("direction","参数增量"),("m","一阶矩"),
                          ("v","二阶矩"),("innovation","二阶矩新增量")):
            a=info["gradient_only"][key]
            b=info["transition"][key]
            rows.append([label,f"{100*a['avg_rel']:.3f}",f"{100*b['avg_rel']:.3f}",
                         f"{100*b['max_rel']:.3f}",f"{b['min_cos']:.6f}",
                         f"{a['variance']:.5f}",f"{b['variance']:.5f}"])
        parts.append(mdtable(["量","仅校正梯度，均值误差 %","校正状态，均值误差 %","后者最大 %","后者最小余弦","前者相对方差","后者相对方差"],rows))
        parts.append(f"短分支的二阶矩平均有 {100*info['projected']:.3f}% 的坐标需要投影。误差和方差是两个不同指标。一步的转移均值匹配不能推出长期收敛或复现完整训练路径。推导见 [附录第 10 节](proof.md)。")
    if "cone_checks" in h:
        check=h["cone_checks"]
        parts+=["### 同时保持两个矩在 AdamW 可达域内",
                "只保证二阶矩非负不能确保两个矩来自某一段梯度历史。若同一前缀允许任意实数尾部梯度，要求所有分支均满足矩的可达性，且保留两个矩的下一步条件均值，"
                f"则默认超参数下第 6 步和第 7 步的最小继续概率分别为 {check['threshold'][5]:.5f} 和 {check['threshold'][6]:.5f}。最大早停概率 75% 对应至少 25% 的继续概率，因此最早可在第 7 步启用。"
                f"验证了 {check['cases']} 个参数与信号组合及 {check['adversary_tests']} 组越界构造，最大双精度均值误差 {check['max_error']:.2e}。"
                "可行性仅针对保存的两个矩，参数增量另行校正。完整证明见 [附录第 11 节](proof.md)。"]
    if "cone" in h:
        info=h["cone"]
        rows=[]
        for key,label in (("gradient","梯度"),("direction","参数增量"),("m","一阶矩"),
                          ("v","二阶矩"),("innovation","二阶矩新增量")):
            x=info["transition"][key]
            rows.append([label,f"{100*x['avg_rel']:.3f}",f"{100*x['max_rel']:.3f}",
                         f"{x['min_cos']:.6f}",f"{x['variance']:.5f}"])
        parts.append(mdtable(["可达矩方案","均值误差 %","最大 %","最小余弦","相对方差"],rows))
        parts.append(f"同样 6 个 GPU 审计批，所有分支中最大的逐坐标可达域违反比例为 {100*info['violations']:.5f}%。")
    return "\n\n".join(parts)
