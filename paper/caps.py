"""Finite-sample bounds and paired observations for a capped joint horizon law."""
from .press import Page


def theory(d):
    y=d["caps"]
    p=Page("Appendix B    Bounded work with the same second moments")
    p.p("Section 13 varies the dependence of stopping times. Uniform stratification also appears in "
        "unbiased multilevel estimation [21]. Its guarantee in expectation can fail for particular "
        "microbatches. Can a different coupling prevent this failure while limiting expensive steps?")
    p.h("A distribution-free constraint")
    p.p("Fix the model and the four complete histories. Each gradient is a function of its own "
        "horizon. With fixed marginals, pairwise independence preserves the first two moments of the "
        "sum of these functions. Conversely, to avoid any variance increase for every choice of scalar "
        "functions, consider indicators on two slots, with either sign on the second. Their covariance "
        "must be zero for all events. This forces pairwise independence. Hence this requirement leaves "
        "the variance of all additive costs unchanged. Higher quantiles can still change.")
    p.p("Call an update a miss if none of its m horizons receives the full budget. Suppose each slot "
        "receives it with probability 1/m and require a miss rate at most e. The smallest worst-case "
        "ratio of gradient variance to independent variance is")
    p.eq("1 + (1 − min(1, m²e / (m − 1))) / (m − 1).")
    p.p("Count the full budgets as L. Its mean is one and its variance is at most me. The indicator "
        "correlation matrix has trace m. A small variance in the constant direction therefore raises "
        "the largest eigenvalue on its orthogonal complement. A law supported on counts 0, 1 and m "
        "attains the bound. Supplement §21 proves both directions. The pairwise-independent miss "
        "bound itself also follows from classical union bounds under pairwise independence [22].")
    p.h("Four horizons with the marginal law of Table 1")
    p.p("Let X count 256 and Y count 192. Both have mean 1 and second moment 7/4, with E[XY] = 3/4. "
        "A total below 836 forces X ≤ 2 and Y = 0 whenever X = 2. Thus P(X = 1) = 1/4 and the cross "
        "moment forces Y = 3 whenever X = 1. This gives E[Y²] ≥ 9/4, a contradiction. If X ≤ b, "
        "the identity E[X(X − 1)] = 3/4 forces P(X = 0) ≥ 3/(4b). Taking b = 2, 3 or 4 yields the "
        "three sharp miss rates below. The supplement supplies positive rational certificates for "
        "the interpolation coefficients defining the three mixtures of ten count vectors.")
    rows=[]
    for k,label in (("0","Independent"),("836","Bound 836"),("900","Bound 900"),("1024","Bound 1,024")):
        s=y["law"][k]
        rows.append([label,str(s["maximum"]),str(s["p95"]),f"{s['mean']:.2f}",f"{s['sd']:.2f}",
                     f"{s['miss']*100:.2f}",str(s["support"])])
    p.table("caps","Table 20. Exact distributions of planned rounds per update.",
        ["Law","Max","P95","Mean","SD","Miss %","Support"],rows,
        "Support counts ordered assignments. A bound constrains the sum of four planned horizons. "
        "Early EOS can shorten actual answers. The 1,024 design minimizes misses only.")
    return p


def clocks(d):
    y=d["caps"]
    p=Page("Appendix C    Timing the bounded schedules")
    p.p("We directly integrated all assignments against the gradient inner products from Section 13. "
        "We used both projection and averaging at the same four stops. Across 384 checks, the maximum "
        f"relative difference from the independent conditional MSE was {y['max_relative']:.2g}. "
        "This calculation uses stored gradient errors. It excludes rounding during accumulation.")
    p.p("We then tested the 836 and 900 caps in a paired timing study. At 60 consecutive states for "
        "each of 12 new seeds per task, we restored the same model and optimizer for three updates. "
        "Only the independent arm advanced to the next state. We reused prompts and rollout randomness "
        "within each triple and balanced all six orders in every six states. A full update used four "
        "microbatches of 32 answers, as in Appendix A. We excluded copies, cutoff draws and diagnostics.")
    p.p(f"Across {y['states']:,} states and {y['trials']:,} timed calls, we observed {y['agreements']:,} "
        "repeated draws with the same microbatch and horizon. All matched on token tensors, observed "
        "counts, weight mass and weighted loss. Appendix D separately tests quality on new training seeds.")
    rows=[]
    for k,name in (("gsm","GSM8K"),("math","MATH")):
        r=y["tasks"][k]
        for a in ("cap836","cap900"):
            for key,label in (("maximum","Max"),("p95","P95")):
                z=r["contrast"][a][key]
                ci="["+", ".join(f"{q:+.2f}" for q in z["ci95"])+"]"
                rows.append([name,a[3:],label,f"{r['means']['iid'][key]:.3f}",f"{z['mean']:.3f}",
                             f"{z['delta']:+.3f}",ci,f"{z['sign']['lower']}/12",f"{z['sign']['holm']:.4f}"])
    p.table("caps_time","Table 21. Extreme step times within a 60-update run.",
        ["Task","Cap","Metric","Indep.","Cap time","Change","95% interval","Lower","Holm p"],rows,
        "All times in seconds. Entries are averages over seeds of maxima and 57th ordered times. "
        "Paired differences use 20,000 seed resamples. Sign tests use Holm adjustment across eight rows.")
    p.p("A maximum over 60 steps depends on the sample size and competing work. It does not bound "
        "elapsed time. The guarantee concerns sums of planned horizons, conditional on fixed branch "
        "functions. Matching two gradient moments also preserves the expected next Adam moment buffers "
        "from a fixed starting state. Nonlinear parameter updates and later trajectories can still differ.")
    p.h("Additional references")
    p.ref("[21]","M. Vihola. Unbiased estimators and multilevel Monte Carlo. 2015.",
          "https://arxiv.org/abs/1512.01022")
    p.ref("[22]","A. Ramachandra and K. Natarajan. Tight probability bounds with pairwise independence. 2022.",
          "https://arxiv.org/abs/2006.00516")
    return p
