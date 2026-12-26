"""Appendices on trainable forward KL and the timing of teacher work."""
from opd.analysis import read
from .head_proof import page


def forward():
    p=page("Appendix G    Changing the loss with a trainable head")
    p.h("G.1    Which statistics survive a change of head?")
    p.p("Chang [23] caches the teacher expectation of the frozen student rows under forward KL. "
        "That expectation alone generally does not recover a trainable head gradient. Write Q for "
        "the teacher probabilities, with one row per position and the reference word omitted. "
        "For forward KL the student logit derivative is p − q. Subtract student-only terms from "
        "the desired outputs in Theorem 7. With U = HAᵀ we obtain the following equivalent targets.")
    p.eq("QS,       QᵀU  (B),       BᵀQᵀH  (A),       C Entropy(q)")
    p.p("A dense head asks for QᵀH. The entropy includes all V words. The student uses QS to remove "
        "the remaining linear term of the loss. These conversions have bounded error amplification "
        "on compact boxes. Write l for the rank of C. Use b, k, u and c of Theorem 7 at m = n. "
        "Put v = min(r, u − c) and w = min(c, d − v).")
    p.h("Theorem 8    Pure forward KL")
    p.p("Define R = min(nt, nd + J + l). In order of frozen, A alone, B alone, both and dense, J is")
    p.eq("0,        nc,        ub + min(r,u)(n − b),")
    p.eq("ck + (u − c)b + v(n − b) + w(n − k),       uk + min(d,u)(n − k).")
    p.p("For generic public parameters the continuous total is at least R on every open input box. "
        "It equals R locally at generic inputs. For bits on a full compact box with interior, replace "
        "the coefficient in Theorem 2 by R, with the same three guarantees. Restricting to messages "
        "from the teacher preserves the frozen and A-only costs. Requiring B or the dense head on "
        "a one-way link raises or saturates both the exact and the high-precision coefficient at nt.")
    p.h("G.2    Derivative directions")
    p.p("For t ≤ d the Jacobian of QS already has rank nt generically. Otherwise partition word space "
        "into E = col(S), the projection F of col(B) orthogonal to E, and the remaining W. These have "
        "dimensions d, c and u − c. Scalarize the targets with free local multipliers, setting the "
        "entropy multiplier to zero. First differentiate with respect to these multipliers and Q. "
        "The rows for QS use E independently at every position. For both factors, F allows coefficients "
        "in col(H) across positions and W allows col(U). These contribute ck + (u − c)b more directions.")
    p.p("Differentiation with respect to each student h adds the same word space given by the columns "
        "of BΛ_A + Λ_B A modulo E, where the two multipliers have the shapes of A and B. The projection "
        "on W can have rank v. The remaining kernel permits w independent F directions since Λ_A is "
        "free. This adds v directions per position-space dimension outside col(U), and w more outside "
        "col(H). Dropping either multiplier or taking A to be the identity gives the other rows.")
    return p


def coding():
    p=page("Appendix G    From subspaces to messages")
    p.h("G.3    Teacher rank and loss information")
    p.p("Restore the Jacobian from Q to teacher coordinates. For each position, take the relative "
        "teacher exponentials as formal variables. The probability Jacobian starts with their "
        "diagonal times T. The coefficient spaces in G.2 have symmetric generic ranks on subsets of "
        "position groups. The selection and determinant argument of Section 4 thus retains min(nt, "
        "nd + J) independent directions. For fixed positive formal exponentials the entropy row is "
        "−Tᵀ P(q) T y, where P(q) is the relative probability covariance. This is invertible as a "
        "linear function of the explicit y coordinates, which do not occur in the other rows. The "
        "quotient argument of E.5 adds l rows up to saturation. Scaling the teacher states proves "
        "noncancellation after exponential substitution as in Section 4. Apply the continuous and "
        "short-transcript bounds to this mixed rank.")
    p.h("G.4    Protocols for two factors")
    p.p("Send all teacher states or first arrange to return the E coordinates of Q and l entropies "
        "in the chosen loss basis. For the remaining F and W coordinates, take the cheapest of four "
        "options. The student either sends nothing, describes col(U), describes col(H), or describes "
        "the nested pair. The teacher returns all required components on the described bases, "
        "transmitting the full F part if only U is described. The respective additional costs are")
    p.eq("nu,      nc + (u − c)b + r(n − b),      uk + d(n − k),")
    p.eq("ck + (u − c)b + r(n − b) + (d − r)(n − k).")
    p.p("If v < r, choose the first or third according as w equals c or is smaller. If v = r, choose "
        "the second or fourth by the same test. This attains J. For A alone return the F part. For B "
        "alone merge F and W and use the first two options. For a dense head set A to the identity.")
    p.p("Describe a b-dimensional subspace with b pivot rows normalized to the identity, at a cost of "
        "b(n − b). For a containing k-dimensional subspace, eliminate those rows and send a second "
        "normalized basis on the remaining rows, costing (k − b)(n − k). These charts are continuous "
        "on fixed nonzero minors. We do not claim a continuous choice across rank changes.")
    p.p("For bits, pad deficient spaces first, extending the U space before eliminating its pivots from "
        "the other d − r directions. Choose maximum-volume pivot rows at each level. All normalized "
        "entries are bounded by one by Cramer’s rule. The combined pivot block is triangular with "
        "identity diagonal blocks, so recovery coefficients stay bounded. Send indices in constant "
        "bits and quantize entries and replies to order ε. The student retains the exact local recovery "
        "coefficients. All remaining products have uniformly bounded error amplification.")
    return p


def positive():
    p=page("Appendix G    A nonzero reverse component")
    p.h("G.5    One-way rigidity for pure forward KL")
    p.p("If the student must recover the B gradient, identical replies require (Q − Q′)ᵀHAᵀ = 0 "
        "on an open set of H. Varying each row gives Q = Q′. A dense head takes A = I. The effective "
        "teacher map is injective, giving the continuous cost nt. For bits use the collision proof "
        "of B.6 with coefficients Q and the independent entropy combinations. No nonzero coefficient "
        "vector vanishes at every student query. The probability Jacobian has full column rank, so "
        "the local volume factor is the one for nt fine coordinates. This completes Theorem 8.")
    p.h("Theorem 9    Any fixed positive reverse weight")
    p.p("For each fixed 0 < α ≤ 1 the entire exact continuous budget region in Theorem 7 holds "
        "for the mixture of Appendix B. The gradient still factors through a logit derivative. "
        "For 0 < α < 1 its teacher derivative uses αP(p) + (1 − α)P(q) in place of P(p). "
        "Formally setting the non-reference teacher exponentials to zero recovers the old gradient "
        "minor times a nonzero factor. For positive formal exponentials the loss derivative now has "
        "an invertible explicit y term with matrix (1 − α)TᵀP(q)T. Use G.3 with both sets of "
        "exponentials. This proves the return rank. It suffices to handle t > d for isolation.")
    p.p("Use all V rows here. Choose small boxes on which any d columns of the transpose of the "
        "student head times the mixed covariance are independent, even replacing P(q) by its average "
        "on a teacher segment. This holds at zero for generic heads with uniform probabilities, so "
        "analyticity and shrinking the box suffice. For two distinct teacher logits with difference a, "
        "equality of hidden gradients then implies that a minus any constant has support at least d + 1.")
    p.p("The gradient of F in E.3 equals a fixed vector b. On a hypothetical nonconstant analytic arc "
        "put λ = F = β + bᵀh. The value and derivative equations read")
    p.eq("∑ⱼ exp(sⱼᵀh) (aⱼ − λ, (aⱼ − λ)sⱼ − b) = 0.")
    p.p("Divide by one reference exponential. For nonconstant λ the remaining column rank is d + 1 "
        "over the arc field by the leading coefficient of a minor in λ. For constant λ choose the "
        "reference to leave d + 1 nonzero weights. Subtracting the repeated b vector loses at most one "
        "rank. Thus at least d independent constraints remain and their coefficients lie in the field "
        "of the relative exponents before exponentiation. For span dimension s the transcendence degree "
        "is at most s + M − d, contradicting the lower bound s + M − d + 1 in E.4. Apply E.6.")
    x=read("next/tilt.json")
    p.p(f"All {x['ranks']:,} small derivative ranks agreed. See tilt.md for details including "
        f"{len(x['charts'])} packet reconstructions on generic, repeated and zero rows.")
    return p


def targets(data):
    p=page("Appendix H    Scheduling the forward statistics")
    p.h("H.1    What requires a student state?")
    p.p("For forward KL, a fixed base W₀ and a trainable head W₀ + BA, the teacher "
        "can form qW₀, qB and the entropy before receiving any student hidden state. The student "
        "combines these with its own probabilities and H. For an A-only update this is sufficient. "
        "For B we also need QᵀU. The student sends U after its training pass. The teacher can retain "
        "the earlier probabilities or project those states again. The student also returns the new B "
        "after each update. The separate calculation never reads A on the teacher.")
    p.p("With r = 8 and 8,192 positions, including one loss, the local continuous cost is 9,726,841 "
        "for forward KL and 17,992,633 for reverse KL. We test an implementation that sends U directly "
        "and uses no basis compression. Including B refresh, the FP32 statistics cost 4,160n + 9,723,908 "
        "bytes. Against 8,192n teacher bytes, savings start at 2,412 positions. Rounding just qW₀ "
        "to BF16 moves the threshold to 1,600. The two objectives have different gradients.")
    p.h("H.2    Paired training updates")
    p.p("We use the streaming cuts and rollout procedure of Section 12 with twelve new seeds per task. "
        "We repeat each design with only A or both factors trainable, retaining Q and V adapters in "
        "the backbone. Each of 24 states per seed is restored for six complete updates in balanced order. "
        "Only direct teacher-side computation advances the state. The student and teacher routes use "
        "a fused forward-only loss. Other routes form the two distributions separately, either at the "
        "end of teacher prefill or as each segment becomes available.")
    if data:
        rows=[]
        for g in data["groups"].values():
            m=g["metrics"]
            for base in ("student","late32"):
                z=g["contrasts"]["early32-vs-"+base]
                lo,hi=z["ci95_pct"]
                rows.append(["GSM8K" if g["task"]=="gsm" else "MATH", "A" if g["head"]=="A" else "A and B",
                      "Student" if base=="student" else "Late",f"{z['gain_pct']:+.2f}",
                      f"[{lo:+.2f}, {hi:+.2f}]",f"{z['wire_pct']:+.1f}",f"{z['sign']['holm']:.4f}"])
        p.table("target","Table 14. Early FP32 teacher statistics against two forward-KL references.",
            ["Task","Factors","Reference","Gain %","95% interval","Wire %","Adj. p"],rows,
            "Positive gain means higher supervised throughput. Wire is the change in head bytes including "
            "B updates. The intervals resample training seeds within each device pair. Eight two-sided "
            "sign tests use Holm adjustment. MATH uses the integer subset.")
        agree=sum(g["matches"]["start"] for g in data["groups"].values())
        peak=max(g["metrics"]["early32"]["cache"] for g in data["groups"].values())/2**30
        err=max(g["metrics"]["early32"]["dh"] for g in data["groups"].values())
        p.p(f"Early and late FP32 computations matched on {agree:,} of 1,152 full updates. Earlier "
            f"probabilities used up to {peak:.2f} GiB. Relative hidden-gradient error against FP32 "
            f"autograd reached {err:.4g} for early FP32 statistics with BF16 delivery to the backbone. "
            "See forward_training.md for retransmission, recomputation and accuracy of the gradients. "
            "No new answer evaluation was run for these placements.")
    return p
