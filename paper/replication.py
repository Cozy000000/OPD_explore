"""Appendices with the fresh-seed replication and no pooling across the two stages."""
from .press import Page

TASKS=(("gsm","GSM8K"),("math","MATH"))
NAMES={"stratified":"Strat.","independent":"Indep.","cap836":"836","full":"Full"}


def quality(d):
    p=Page("Appendix D    Replication on fresh training seeds")
    r=d["replication"]
    obs=d["accum_train"]["tasks"]["gsm"]["contrast"]["accuracy"]
    p.p("The primary endpoints in Appendix A were step times. A secondary comparison suggested an "
        f"accuracy gain of {100*obs['delta']:+.2f} points on GSM8K after stratifying four draws. We "
        "specified a fresh experiment before starting any of its runs. We kept the same test questions "
        "and sampled new training seeds. We report the second stage separately.")
    p.h("Four training paths per seed")
    p.p("We used 12 new seeds per task and trained each student for 100 updates. Each update averages "
        "four gradients, each normalized across 32 fresh answers. Independent and stratified schedules "
        "use the projection of Section 3. A third schedule preserves pairwise independence and caps the "
        "sum at 836. A fourth uses uniform token weights for each microbatch of complete rollouts, "
        "up to EOS or 256 tokens. All four compute reverse KL over the full vocabulary. We paired "
        "initial weights, prompts and sampling streams within a seed. Each schedule occupied each "
        "position in the run order once per physical pair and task.")
    rows=[]
    confirmed=[]
    for key,name in TASKS:
        t=r["tasks"][key]
        for a in ("independent","full"):
            z=t["comparisons"]["stratified-vs-"+a]["accuracy"]
            ci="["+", ".join(f"{100*w:+.2f}" for w in z["ci95"])+"]"
            rows.append([name,NAMES[a],f"{100*t['means'][a]['accuracy']:.2f}",
                f"{100*z['mean']:.2f}",f"{100*z['delta']:+.2f}",ci,str(z["sign"]["higher"]),
                f"{z['sign']['holm']:.4f}"])
            if z["confirmed"]:
                confirmed.append(name+" vs "+("independent" if a=="independent" else a))
    p.table("follow_accuracy","Table 22. Stratified accuracy against two controls on each task.",
        ["Task","Control","Base %","Strat. %","Diff.","95% interval","Wins","Holm p"],rows,
        "Differences in percentage points. Each interval uses 10,000 draws of seed and question IDs "
        "with arms matched. Wins count seeds out of 12. Two-sided sign tests exclude ties. We adjust "
        "across all four accuracy comparisons.")
    p.p("We required a positive mean, an adjusted p-value at most 0.05 and a positive lower endpoint "
        "of the crossed interval. "+("The following contrasts passed this rule. "+", ".join(confirmed)+". "
             if confirmed else "No comparison passed all three checks. ")+
        "Failure to meet this rule cannot establish equivalence. We scored the first 256 tokens for "
        "GSM8K and boxed integer answers within 512 tokens for MATH. These 112,464 greedy generations "
        "reuse 2,343 questions. They measure sensitivity to training seeds on the same two tasks.")
    p.p("For the 836 schedule, a descriptive control, mean accuracy was "+
        " and ".join(f"{100*r['tasks'][k]['means']['cap836']['accuracy']:.2f}% on {name}" for k,name in TASKS)+
        ". All runs used the same update count. Elapsed time and the number of supervised positions varied.")
    return p


def timing(d):
    p=Page("Appendix E    Timing independent training runs")
    r=d["replication"]
    p.p("Before training we checked gradient accumulation using each of the four endpoints once, then "
        "repeated the check on four ordinary full rollouts. We compared one reduction of accumulated "
        "gradients with four separate reductions averaged afterward. Across all starting states, the "
        f"largest relative L2 error was {max(x['max_error'] for x in r['tasks'].values()):.2g}. "
        "We measured four online rollouts through one optimizer step, including backbone and output "
        "head computations and gradient communication. We excluded data preparation, clearing buffers, "
        "validation and logging. The slower rank determines each update time.")
    p.h("Eight prespecified comparisons")
    rows=[]
    for key,name in TASKS:
        t=r["tasks"][key]
        for a,b,k,label in (("independent","stratified","p95","P95"),("full","stratified","tps","Rate"),
                       ("independent","cap836","maximum","Max"),("independent","cap836","p95","P95")):
            z=t["comparisons"][b+"-vs-"+a][k]
            scale=1 if k=="tps" else 3
            ci="["+", ".join(f"{v:+.{scale}f}" for v in z["ci95"])+"]"
            rows.append([name,NAMES[b],NAMES[a],label,f"{t['means'][a][k]:.{scale}f}",
                        f"{z['delta']:+.{scale}f}",ci,f"{z['sign']['holm']:.4f}"])
    p.table("follow_timing","Table 23. Timings on new, separately evolving students.",
        ["Task","Arm","Control","Metric","Base","Diff.","95% interval","Holm p"],rows,
        "Differences subtract the control. Max and P95 are the largest and 95th ordered times in "
        "seconds per run. Rate counts supervised positions per second. We resampled paired seeds "
        "20,000 times within physical pairs. Two-sided paired sign tests use Holm across eight rows.")
    p.p("The planned upper bound refers to the sum of four horizons. Runtime can also depend on EOS, "
        "the prompt lengths, the number of effective positions and other traffic on the host. Appendix C "
        "restores a common student at every comparison. Here we allow students to diverge. Consequently "
        "even a similar effect in the two experiments would describe different interventions.")
    for key,name in TASKS:
        t=r["tasks"][key]["means"]
        p.p(f"On {name}, the mean step took "+
            ", ".join(f"{t[a]['mean']:.3f} s" for a in ("independent","stratified","cap836"))+
            f" and {t['full']['mean']:.3f} s for independent, stratified, bounded and full runs, respectively. "
            f"Stratified and full schedules supervised {t['stratified']['mean_tokens']:,.0f} and "
            f"{t['full']['mean_tokens']:,.0f} positions per step on average.")
    return p
