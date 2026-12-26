"""Appendix on optimizer time under stratified horizons."""
from .press import Page


def appendix(d):
    x=d["accum_train"]
    p=Page("Appendix A    Does stratification stabilize update time?")
    p.p("The conditional risk calculation in Section 13 motivated a separate experiment with twelve new "
        "seeds per task. We ran 48 independent fits for 100 AdamW updates each, on the same problem "
        "pools and models. We fixed the four-stop projection and varied the dependence among four "
        "horizons. Two GPUs shared a horizon within each microbatch of 32 answers. We sampled prompts "
        "without replacement within each microbatch and independently across microbatches. We averaged "
        "the four token means and summed FP32 gradients across workers once per optimizer update.")
    p.p("Paired runs used the same starting weights, prompt sequence and random streams. The students "
        "sampled their own responses after every change of weights. We randomized the assignment of "
        "strata within a step. Arm order was balanced on each task and physical pair. All three pairs "
        "ran concurrently. We included all 100 post-warmup updates, timing from rollout through optimizer "
        "completion on the slower rank. Validation, logging, setup and state comparisons were excluded.")
    labels=(("gsm","GSM8K"),("math","MATH"))
    timing=[]
    quality=[]
    for key,name in labels:
        obj=x["tasks"][key]
        l,r=[obj["means"][a] for a in ("independent","stratified")]
        for metric,title,f in (("cv","CV (%)",100.),("p95","P95 (s)",1.)):
            c=obj["contrast"][metric]
            ci="["+", ".join(f"{v*f:+.2f}" for v in c["ci95"])+"]"
            timing.append([name,title,f"{l[metric]*f:.3f}",f"{r[metric]*f:.3f}",
                           f"{f*c['delta']:+.3f}",ci,f"{c['sign']['lower']}/12",f"{c['sign']['holm']:.4f}"])
        for arm,q in (("Indep.",l),("Strat.",r)):
            quality.append([name,arm,f"{q['mean']:.3f}",f"{q['tps']:,.0f}",f"{q['fixed']:.5f}",
                            f"{q['fresh']:.5f}",f"{q['nll']:.4f}",f"{100*q['accuracy']:.2f}"])
    p.table("window_time","Table 18. Variability and the upper tail of optimizer time.",
        ["Task","Metric","Indep.","Strat.","Change","95% interval","Lower","Holm p"],timing,
        "CV divides sample standard deviation by the mean. P95 is the 95th ordered time. Changes are "
        "paired differences in percentage points or seconds with 20,000 seed resamples. Lower counts "
        "seeds favoring stratification. Two-sided sign tests use Holm adjustment across these four rows.")
    p.table("window_eval","Table 19. Mean step duration and downstream measurements.",
        ["Task","Draws","Time (s)","Tokens/s","Fixed KL","Fresh KL","NLL","Acc. %"],quality,
        "Means over seeds. KL uses the initial or final student histories. NLL uses validation answers. "
        "Numeric accuracy uses 256 tokens on GSM8K and 512 on the local MATH integer subset.")
    p.h("Limits of this comparison")
    for k,name in labels:
        z=x["tasks"][k]["contrast"]
        y=z["accuracy"]
        c=z["mean"]
        p.p(f"{name} mean time changed by {c['delta']:+.3f} s "
            f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]. Accuracy changed by "
            f"{100*y['delta']:+.2f} percentage points [{100*y['ci95'][0]:+.2f}, {100*y['ci95'][1]:+.2f}] "
            "with resampling across seeds and questions.")
    p.p("Average time and quality are descriptive endpoints. A narrower step-time distribution on one "
        "node cannot establish a speedup on a cluster with synchronized workers. The evaluation reuses "
        "the original test questions. Fresh seeds measure training variation on these questions.")
    return p
