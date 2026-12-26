"""Separate the equal-wall-time, matched-training and fixed-prefix results."""
from .press import Page
from . import gen_fig8,gen_fig10
from .empirical import NAMES,interval


def accuracy(d):
    p=Page("8    Training outcomes under two budgets")
    p.h("Equal elapsed training time")
    g=d["panels"]["unit"]
    m=d["math_unit"]
    table=[]
    for label,arm,answers in (("GSM8K, 300 s",g,g["questions"]),
                                ("MATH, 150 s",m["panel"],m["questions"])):
        stats=arm["arms"]["unit"]
        result=answers["arms"]["unit"]["vs_full"]
        table.append([label,f"{stats['gain_pct']:+.2f}",f"{answers['arms']['full']['accuracy']*100:.2f}",
                     f"{answers['arms']['unit']['accuracy']*100:.2f}",f"{100*result['delta']:+.2f}",
                     interval(result["ci95"],100)])
    p.table("budget","Table 6. Coverage weights relative to full generation, six seeds per task.",
        ["Task","Speed %","Full accuracy %","Coverage %","Change, pp","95% interval, pp"],table,
        "We report the last completed update within budget. Accuracy uses greedy decoding with a 256-token "
        "limit for GSM8K and a 512-token limit for local MATH integers. Intervals resample paired training "
        "seeds and question IDs independently. Neither interval establishes equivalence.")
    p.h("Matched numbers of updates and scheduled cutoffs")
    p.p("We then trained 96 new students across the same two tasks. Each task used 12 new paired seeds "
        "and four arms. After ten identical full updates, the three budgeted arms shared 90 draws of H "
        "and the same prompt order. Each student evolved independently. We fixed the test family before "
        "training these runs. We compare both corrections with the uncorrected mean on fixed validation "
        "positions 161–256. The split was chosen in earlier experiments. Both corrections traded higher "
        "early KL for lower late KL on GSM8K. On MATH, the sign tests gave no clear late improvement.")
    p.figure(gen_fig8,"Figure 4. Seed-level KL differences after 100 updates, relative to averaging the same "
        "scheduled prefixes directly. Small marks show individual paired seeds. Large marks and intervals "
        "show means and descriptive paired 95% bootstrap intervals over training seeds. Fixed histories "
        "are initial-student samples on 128 validation prompts. Fresh histories come from each final student.")
    rows=[]
    for task,g in d["repeat"]["groups"].items():
        for arm,what in (("unit","Coverage"),("l2","Projected")):
            r=g["comparisons"][arm+"-vs-unitmean"]
            sig=r["tail_sign"]
            rows.append([NAMES[task],what,f"{r['early_kl']['delta']:+.5f}",f"{r['tail_kl']['delta']:+.5f}",
                         f"{sig['lower']}/12",f"{sig['holm']:.5f}",f"{100*r['accuracy']['delta']:+.2f}"])
    p.table("matched","Table 7. Within-schedule effects against the plain mean.",
        ["Task","Weights","Early KL","Late KL","Lower late","Holm p","Accuracy, pp"],rows,
        "Values are paired differences. The four late KL tests are two-sided exact sign tests with ties "
        "omitted and Holm correction. Accuracy differences are descriptive. Reference-answer NLL in "
        "both equal-time coverage runs rose relative to the initial student.")
    return p


def outside(d):
    p=Page("9    Beyond the training horizon")
    p.p("No training response in the primary experiments exceeded 256 tokens. To probe transfer past "
        "this limit, we fixed two sources of greedy prefixes for each evaluation prompt. We ran the "
        "initial student and the teacher up to 512 tokens, retaining the generated EOS and all unfinished "
        "responses. We checked every parsed answer, length and termination indicator against the prior "
        "accuracy records. All 96 final adapters from Section 8 were evaluated on their task’s histories.")
    p.figure(gen_fig10,"Figure 5. Projected weights versus plain averaging on the same scheduled horizons. "
        "Lower values mean closer agreement with the teacher on a fixed prefix. Bands are weighted by "
        "observed tokens. Whiskers are descriptive paired 95% bootstrap intervals with independent draws "
        "of question IDs and training seeds. The dotted divider separates positions outside training.")
    d2=d["extension"]
    rows=[]
    for k,g in d2["groups"].items():
        e=g["segments"]["beyond"]
        r=g["sign"]
        src="Student" if g["source"]=="initial" else "Teacher"
        rows.append([NAMES[g["task"]],src,e["questions"],f"{e['tokens']:,}",
                     f"{e['delta']['reverse_kl']:+.5f}",f"{r['lower']}/12",f"{r['holm']:.5f}"])
    p.table("extrapolation","Table 8. Reverse KL differences at positions 257–512.",
        ["Task","Prefix origin","Questions","Positions","KL change","Lower","Holm p"],rows,
        "Only responses reaching position 257 contribute. Lower counts training seeds with smaller KL "
        "under projected weights. The four two-sided sign tests form a separate pre-specified family.")
    p.h("Interpretation")
    passed=[g for g in d2["groups"].values() if g["sign"]["holm"]<.05]
    lower=sum(g["sign"]["lower"]>g["sign"]["higher"] for g in passed)
    opt=(f"Of four comparisons, {len(passed)} crossed the adjusted 0.05 threshold. Of those, {lower} "
         "favored the projected rule." if passed else
         "None of the four comparisons crossed the adjusted 0.05 threshold.")
    p.p(opt+" This diagnostic holds histories fixed even when they are unlikely under the fitted student. "
        "Closer teacher agreement on such histories would not imply that a student reaches them on its own "
        "or completes more solutions. Both sources reuse the same prompts. The smaller number of long "
        "GSM8K answers also limits precision for that task.")
    if d.get("common_prefix"):
        v=d["common_prefix"]["math"]
        a,b,c=[v["contrasts"][k] for k in ("initial","teacher","difference")]
        p.p("The effects on MATH reversed direction across prefix sources. In a post hoc check we "
            f"restricted both to the same {v['questions']} questions and {v['tokens']:,} positions "
            "through the shorter answer’s end. The KL changes were "
            f"{a['delta']:+.6f} on student and {b['delta']:+.6f} on teacher prefixes. Their difference "
            f"(teacher minus student) was {c['delta']:+.6f}, paired 95% interval {interval(c['ci95'],1,6)}. "
            "The prefix text can still differ at matched positions.")
    return p
