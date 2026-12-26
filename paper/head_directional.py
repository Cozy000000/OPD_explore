"""Directional communication budgets and concurrent projection at matched states."""
from opd.analysis import read
from .head_proof import page


def budget():
    p=page("Appendix E    A limit in each direction")
    p.h("E.1    The full set of feasible continuous protocols")
    p.p("The optima for total communication and teacher replies leave a question. How much can the "
        "teacher save if the student can send only part of its states? We answer this for exact reverse "
        "KL under the continuous protocol assumptions in Section 2. Our proof gives an integer boundary "
        "even if every message encodes multiple positions. The stronger conclusion uses a full-measure "
        "condition on the student weights. It has no direct implication for fixed-precision heads.")
    p.h("Theorem 7    Two directional budgets")
    p.p("Take d ≥ 1 and 1 ≤ r ≤ d. Allow arbitrary vocabulary widths. In addition to all hidden gradients "
        "and the selected head gradients, request any fixed public linear measurements of the n losses, "
        "with coefficient matrix C. For a subset I of positions let m be its cardinality and L(I) the rank "
        "of C restricted to those columns. An empty set has rank zero. Put k = min(m,d), b = min(m,r), "
        "u = max(0,M − d) and c = min(r,u). In the order frozen, A only, B only, both and dense, set")
    p.eq("Δ(m) = 0,   ck,   ub,   (u − c)b + ck,   uk.")
    p.p("For almost every choice of the real heads and factors, budgets P from student to teacher and "
        "Q from teacher to student are feasible if and only if some I satisfies")
    p.eq("P ≥ md,        Q ≥ (n − m)t + min { mt, md + Δ(m) + L(I) }.")
    p.p("To attain these budgets, send the teacher states on the complement of I. On I use either direct "
        "transmission or the remote protocol in Section 3, adding L(I) coordinates in a public basis for "
        "the loss image. Sum the two head and loss contributions. When 0 < M − d < r, dense recovery "
        "costs exactly the required increment for either A alone or both. The B-only construction needs "
        "only full column rank of S. For t ≤ d send all teacher states.")
    p.h("E.2    Pricing a coordinate")
    p.p("For no loss or one weighted batch sum with all weights nonzero, L(I) equals η for m > 0. "
        "The increment Δ(m) is concave in m. So is the extra loss indicator. The minimum of a linear "
        "cost plus these terms occurs at an endpoint. For any price γ ≥ 0 we obtain")
    p.eq("min (γP + Q) = min { nt, (1 + γ)nd + Δ(n) + η }.")
    p.p("With a hard outbound limit, compare sending only teacher states to taking as many positions "
        "as fit. In Table 9 at rank eight and n = 512, the reply first shrinks at an outbound allowance "
        "of 395 student states. The all-remote route first becomes strictly cheaper when γ falls below "
        "361,544 / 524,288. Neither calculation includes the cost of updating public weights.")
    return p


def isolation():
    p=page("Appendix E    Isolated student inputs")
    p.h("E.3    A property of the softmax family")
    p.p("Let s_j be the unshifted student rows. If two teacher inputs give the same hidden gradient at "
        "h, then for their logit difference a we have a stationary point of the following function.")
    p.eq("F(h) = ∑ⱼ aⱼ exp(sⱼᵀ h) / ∑ⱼ exp(sⱼᵀ h)")
    p.p("Distinct effective teacher inputs give nonconstant a. For almost every student head we claim "
        "that, simultaneously for every such a, the stationary set is finite in each compact box.")
    p.p("Fix any subset of rows and subtract one of them from the others, forming a matrix W. Require "
        "BW to have full row rank for every rational matrix B of full row rank with at most d rows "
        "and compatible width. Here B is a test matrix unrelated to the adapter. These countably many "
        "requirements hold almost everywhere. W is free before imposing each rank condition. This also "
        "gives affine independence of any d + 1 or fewer original rows.")
    p.h("E.4    Excluding a stationary arc")
    p.p("If there were infinitely many stationary points in a compact box, apply analytic curve selection "
        "[19] to the stationary set with an accumulation point removed. Along the resulting nonconstant "
        "analytic arc h(z), the function F has a constant value β. Its value and gradient equations give")
    p.eq("∑ⱼ (aⱼ − β) exp(sⱼᵀ h(z)) (1, sⱼᵀ)ᵀ = 0.")
    p.p("Discard rows with a_j = β. At least d + 2 remain by affine independence. Choose a reference "
        "among them, and let l be the number of others. Define x = W(h(z) − h(0)). Dividing by the "
        "reference exponential and absorbing nonzero constants shows that the l exponentials exp(x) "
        "satisfy d + 1 independent affine equations. The non-reference rows alone span all d + 1 "
        "augmented coordinates. If h(z) − h(0) spans k real dimensions, k ≥ 1, then the field generated "
        "by x and exp(x) over the complex constants has transcendence degree at most k + l − d − 1.")
    p.p("There can be at most d − k independent rational relations among the x entries. Otherwise BW "
        "would annihilate a k-dimensional space despite having d − k + 1 independent rows. Choose "
        "l − d + k rationally independent entries. Their derivatives remain independent because their "
        "constant terms vanish. In the complex Laurent series field apply the differential theorem of "
        "Ax [20] to these entries and their exponentials. It gives transcendence degree at least "
        "l − d + k + 1, a contradiction. This proves the claim without a conjecture about numeric values.")
    p.p("Distinct rows alone are insufficient. With rows (0,0), (1,0), (2,0), (0,1) and a = (1,−2,1,0), "
        "the numerator is a square and the whole line with first coordinate zero is stationary.")
    return p


def fibers():
    p=page("Appendix E    A rectangular set of equal transcripts")
    p.h("E.5    Return ranks on a subset of positions")
    p.p("At fixed H, restrict the output Jacobian to teacher columns on I. The gradient part has generic "
        "rank R = min(mt, md + Δ(m)). As in C.1, mod out the columns of S. The projected output "
        "factor B now has rank c. The B-gradient contributes ub dimensions, the A-gradient alone "
        "contributes ck and their overlap is cb. The dense head contributes uk. The selection and "
        "exponential substitution in Section 4 apply to the linear directions alone. For t ≤ d the "
        "hidden gradients already give full teacher rank.")
    p.p("Quotient the mt teacher coordinates by this row space, leaving e = mt − R dimensions. For "
        "generic inputs the dimension of the sum of any j projected coordinate blocks depends only on "
        "j, by relabeling positions. Its increments are nonincreasing nonnegative integers, so this "
        "dimension is at least min(j,e). Choose min(e,L(I)) independent columns of the loss matrix. "
        "By [8] the corresponding blocks admit independent representatives. Using them as the individual "
        "loss derivatives and setting the others to zero shows a nonzero minor for the full increment.")
    p.p("The actual teacher derivatives of the losses vary independently over open sets by the positive "
        "definite log-partition Hessian. The gradient Jacobian is constant in Y. Hence that polynomial "
        "minor is nonzero generically. Write q(I) = R + min(e,L(I)). By analyticity take a small closed "
        "product box where one such minor for every I is simultaneously nonsingular. For fixed remaining "
        "coordinates each chosen square map is injective there. Normalize the central derivative and "
        "bound its variation by 1/2 on the box.")
    p.h("E.6    Preserving dimension for each speaker")
    p.p("The dimension-lowering theorem of Hurewicz [21] guarantees that a continuous map from a compact "
        "metric space into b real coordinates has a fiber of covering dimension at least the original "
        "dimension minus b. Start with the two boxes. For each message restrict the sender's current "
        "compact set to such a fiber and leave the other side unchanged. Earlier messages are fixed. "
        "One transcript therefore contains a nonempty compact rectangle X × Y with")
    p.eq("dim X ≥ nd − P,           dim Y ≥ nt − Q.")
    p.p("Take I to be the positions that vary on Y. At each such position two teacher values differ. "
        "By E.3 the student inputs there admit only finitely many possibilities. Thus dim X ≤ (n − m)d. "
        "Fix any student input in X. The outputs agree throughout Y. The selected minor makes projection "
        "onto the mt − q(I) unselected coordinates injective on Y. Compactness gives dim Y ≤ mt − q(I). "
        "These two inequalities prove necessity in Theorem 7.")
    p.h("E.7    Independent checks")
    x=read("next/directional.json")
    p.p(f"For small matrices we differentiated full normalized KL, restricted the teacher columns to "
        f"every nonempty position subset and applied five loss maps. All {x['checks']:,} return ranks, "
        f"{x['budgets']:,} outbound limits and {x['prices']:,} prices agreed with the formulas. These "
        "computations check the algebra. The topological lower bound relies on the proof above.")
    p.p("Detailed proofs and machine-readable checks accompany the draft in head_communication.md, "
        "precision.md, repeated.md, kl_orientation.md and directional.md and their data files.")
    return p


def partition(d):
    p=page("Appendix F    Both devices compute the output head")
    p.h("F.1    Preserve the accumulation order")
    p.p("A subset protocol also suggests sharing arithmetic. With the setup in Section 12, we give the "
        "teacher a prefix closest to half the supervised positions in whole tiles of 1,024 rows, rounding "
        "ties up and leaving at least one student row. For a single tile we run locally. We preserve the "
        "original accumulation order by sending more fields than the coordinate-optimal protocol.")
    p.p("The student sends the prefix states and their projected features. The teacher sends the rest of "
        "its states. Both devices evaluate their own full-vocabulary projections. The teacher returns "
        "FP32 per-position losses, base hidden derivatives, low-rank terms and the partial B gradient. "
        "The student buffers its local logit derivatives, continues the B update in order, and performs "
        "the remaining full-length contractions. Both receive the final FP32 factor gradients and run "
        "AdamW. A serial control waits for the prefix results before computing the remaining positions.")
    p.h("F.2    Repeat each state under six placements")
    p.p("At each of 24 successive states per seed we restore the same snapshot for six complete OPD "
        "calls in balanced order. Only the concurrent streaming route advances. There are 12 new seeds "
        "per task. The post-generation routes use one teacher pass. Streaming uses the same schedule as "
        "Section 13. Every clock includes all generation, both backbones, head communication, adapter "
        "synchronization and optimization. We exclude state restoration, warmup and verification.")
    if d:
        rows=[]
        keys=[("dual-vs-stream_local","Stream local","parallel"),("dual-vs-serial","Serial","sequence"),
              ("post_dual-vs-post_local","Post local","post"),("dual-vs-post_local","Post local","across"),
              ("dual-vs-stream_remote","Stream remote","live")]
        for task,desc in (("gsm","GSM8K"),("math","MATH")):
            g=d["tasks"][task]
            for k,b,tag in keys:
                v=g["contrasts"][k]
                a="Post" if k.startswith("post_") else "Stream"
                lo,hi=v["ci95_pct"]
                rows.append([desc,a,b,f"{v['gain_pct']:+.2f}",f"[{lo:+.2f}, {hi:+.2f}]",
                    f"{v['delta_mib']:+.2f}",str(g["match"][tag]),f"{v['sign']['holm']:.4f}" if "sign" in v else "—"])
        p.table("dual","Table 13. Concurrent projection versus a reference at the same starting state.",
            ["Task","Delivery","Reference","Gain %","95% interval","Δ MiB","Matches","Adj. p"],rows,
            "Throughput uses total supervised tokens and total seconds. Intervals resample seeds within "
            "each device pair. Eight two-sided sign tests use Holm correction. Traffic includes head "
            "refresh. Matches out of 288 require the same responses, hidden states, KL, gradients and "
            "optimizer state. The last row per task requires all four streaming routes to agree.")
    p.h("Reproducibility")
    p.p("The headprobe files give paired measurements. The stream directory records a prompt delivery "
        "fix made before calibration. The dual directory includes the assignment protocol, call logs "
        "and seed summaries. See dual_training.md for memory, timing and traffic. The archive provides "
        "source and a verifier. Model weights and datasets remain external.")
    return p
