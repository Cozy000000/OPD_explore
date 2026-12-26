"""The change of objective is evaluated separately from reverse KL training."""
from .head_proof import page

NAMES={"hidden":"Teacher states","roundtrip":"Teacher gradient",
       "moment32":"Moment FP32","moment16":"Moment BF16"}
TASKS={"gsm":"GSM8K","math":"MATH"}
SPLIT={"reverse":"Reverse","mixed":"Equal mix","forward":"Forward"}


def message(d):
    p=page("Appendix D    A forward KL deployment")
    p.h("D.1    The special case of a frozen head")
    p.p("Can we use the one-way protocol of Appendix B? Freeze the student output matrix S. On a "
        "student prefix the teacher forms a distribution q. It sends the expected student output "
        "row under q for every position and a single sum of teacher entropies. The student can "
        "compute its part concurrently, without sending a request containing hidden states. Here "
        "z, p and Z are the student logits, probabilities and partition function.")
    p.eq("g = Sᵀp − Sᵀq,                KL(q ‖ p) = log Z − hᵀSᵀq − H(q)")
    p.p("We use this identity only for forward KL. In real arithmetic the gradient needs d numbers "
        "per position instead of the 2d that suffice for interactive reverse KL when t ≥ 2d. With "
        "finite precision the result also depends on the number format. The moment protocol projects "
        "probabilities on both devices, each time adding two BF16 matrix products in FP32 to approximate "
        "a higher precision contraction. Subtraction can magnify the relative error.")
    link=d["link"]
    rows=[]
    for r in link["table"]:
        if r["n"] in (512,8192):
            rows.append([f"{r['n']:,}",NAMES[r["method"]],f"{r['mib']:.3f}",f"{r['median_ms']:.3f}",
                f"{r['time_change']:+.2f}",f"{r['worst_loss']:.2g}",f"{r['worst_gradient']:.2g}"])
    p.table("forward_link","Table 10. Four ways to compute the same forward KL in real arithmetic.",
        ["Tokens","Path","MiB","ms","Time Δ %","KL error","Grad. error"],rows,
        "Teacher states is the time reference. Teacher gradient sends BF16 student states and returns "
        "a BF16 hidden gradient and FP32 loss. Both moment routes send an FP32 entropy sum. Errors "
        "are maximum absolute mean KL and maximum relative gradient norm error across six cases "
        "against FP32 autodiff. All final hidden gradients enter the backbone in BF16.")
    p.p(f"Across four lengths, {link['exchanges']:,} synchronized head calls include computation, "
        "packing and transfers. Within each task and device pair, use the median of 12 calls per "
        "route and length. Report medians across the six conditions, computing time changes before "
        "pooling. These measurements use fixed activations. They exclude the backbone and decoding.")
    p.p(f"The fused training implementation below also passed a separate check against FP32 autodiff "
        f"at all four lengths. The largest absolute per-token loss error was {link['max_error']:.3g}. "
        f"The largest relative hidden gradient error was {link['max_rel']:.3g}, before rounding the "
        "backbone input. See kl_experiments.md for all lengths and all cases.")
    return p


def effects(d,length=None):
    p=page("Appendix D    What changes when the objective changes?")
    p.h("D.2    Controlled training with three objectives")
    p.p("In a separate time-budget experiment, extra steps of reverse KL reduced divergence on fixed "
        "initial student responses but increased reference negative log likelihood (NLL) for all 12 GSM8K "
        "seeds. We followed up with new seeds on the same data, holding the update count fixed. "
        "We include both KL directions and their arithmetic mean [16, 17]. All three are token-level "
        "objectives on the current student's prefixes.")
    p.p(f"These {d['fits']} fresh runs use two data-parallel replicas and {d['training_steps']:,} "
        "total updates. Each run uses 200 updates of 32 responses with a 256-token cap, the frozen "
        "student head, rank-eight query and value adapters, and AdamW at 0.00001. The three students "
        "in a matched set start identically and use the same prompt order and sampling seeds. Training "
        "uses one fused implementation for all objectives. The link experiment in D.1 is separate.")
    rows=[]
    contrasts=[]
    for task,desc in TASKS.items():
        x=d["tasks"][task]
        for k,name in SPLIT.items():
            r=x["means"][k]
            rows.append([desc,name,f"{r['fixed_reverse']:.4f}",f"{r['fixed_forward']:.4f}",
                         f"{r['nll']:.4f}",f"{100*r['accuracy']:.2f}"])
            if k=="reverse":
                continue
            a,b=[x["primary"][k+"_"+z] for z in ("nll","accuracy")]
            lo,hi=b["ci95"]
            contrasts.append([desc,name,f"{a['delta']:+.4f}",f"{a['sign']['holm']:.4f}",
                    f"{100*b['delta']:+.2f}",f"[{100*lo:+.2f}, {100*hi:+.2f}]",f"{b['sign']['holm']:.4f}"])
    p.table("direction","Table 11. Mean outcomes over 12 training seeds per row.",
        ["Task","Loss","Reverse KL","Forward KL","Ref. NLL","Acc. %"],rows,
        "Both divergences use the same fixed initial student histories. NLL uses raw answers on "
        "128 validation prompts. Accuracy uses 1,319 separate GSM8K questions at 256 tokens and "
        "1,024 locally held out integer MATH questions at 512 tokens.")
    p.table("direction_delta","Table 12. Differences from pure reverse KL.",
        ["Task","Loss","NLL Δ","NLL p","Acc. Δ","95% interval","Acc. p"],contrasts,
        "Accuracy differences and intervals are percentage points. Intervals resample both matched seeds "
        "and items. Two-sided sign tests over seeds discard ties and apply Holm correction across all "
        "eight tests. Reusing the problems limits conclusions about generalization.")
    p.p("On any fixed reference prefix, NLL equals teacher entropy plus forward KL plus the difference "
        "between the observed word's surprisal and its teacher expectation. The entropy cancels in "
        "comparisons. The supplementary report separates the two remaining terms.")
    if length:
        a,b=[length["tasks"][k]["contrasts"]["forward"]["long"]["delta"] for k in ("gsm","math")]
        p.p("All twelve MATH seeds lost accuracy with forward KL at 512, while the interval resampling "
            "questions as well as seeds includes zero. We also checked longer greedy answers after "
            f"seeing this result. The forward minus reverse gaps were {100*a:+.2f} points at 512 on "
            f"GSM8K and {100*b:+.2f} points at 1,024 on MATH. See length_sensitivity.md for the "
            "same-trajectory comparisons. These reuse the original models and questions.")
    return p
