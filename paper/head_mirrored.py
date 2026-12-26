"""The two-sided gradient requirement, proof of its additional rank, and measurements."""
from .head_proof import page


def theorem():
    p=page("Appendix J    Replicas at both endpoints")
    p.h("J.1    When must a student send a gradient?")
    p.p("A teacher may need an up-to-date student head to accept work in the next call. Suppose "
        "the parties start with identical head parameters and optimizer states. Give the teacher "
        "a second output requirement J, a subset of the head derivatives R requested at the student. "
        "If an AdamW first moment must be reproduced exactly, knowing its previous value and its "
        "new value determines the gradient for a nonzero update coefficient. We assume a separate "
        "head optimizer. A teacher that never needs these quantities need not pay for them.")
    p.h("Theorem 10    Exact communication with a second output")
    p.p("Use Theorem 7 with M ≥ d + r. Allow any fixed positive reverse weight, including pure "
        "reverse KL. In the order none, A, B, both and dense define the public dimension")
    p.eq("λ = 0,     rd,     Mr,     r(M + d − r),     Md.")
    p.p("The pair of budgets is feasible exactly when some position subset I, of size m, satisfies")
    p.eq("P ≥ md + min { (n − m)d, λ(J) },")
    p.eq("Q ≥ (n − m)t + min { mt, md + Δ(m,R) + L(I) }.")
    p.p("Here L(I) is the rank of the loss measurements on I and Δ is as in Theorem 7. With "
        "one batch sum or no loss, the minimum of any nonnegative weighted sum is attained at "
        "m = 0 or m = n. Both bounds are concave in m for these two choices of loss.")
    p.h("J.2    Proof given a rank lemma")
    p.p("Use the same rectangle as in Appendix E. For t > d, the varying teacher positions I "
        "give the same Q bound. The possible student states on I form a finite set. Fix the "
        "teacher input and one such assignment. On the remaining positions the teacher must "
        "obtain a constant head gradient. Its derivative in the remaining student inputs has "
        "rank s = min((n − m)d, λ(J)) by the lemma on the next page. On the box from Appendix E, "
        "the corresponding fiber has dimension at most (n − m)d − s by the same coordinate "
        "projection argument. Taking a finite union yields the claimed P bound. For t ≤ d, "
        "use the two individual derivative bounds with m = 0.")
    p.p("Send the m student states and use the reply in Theorem 7. For the remaining positions "
        "send either their student states or the λ coordinates to the teacher. For both factors, "
        "send the B gradient and the A gradient on the kernel of A. The identity relating the "
        "two factor gradients in Section 3 supplies the remaining entries.")
    p.p("For pure forward KL both individual bounds still hold at fixed opposite input. If "
        "nd ≤ λ(J), the student must send at least nd coordinates, so m = n attains both bounds. "
        "We do not infer the general pure forward frontier from this argument.")
    return p


def jacobian():
    p=page("Appendix J    Student derivatives")
    p.h("J.3    Proof of the rank lemma")
    p.p("With h positions, the generic rank of a requested head gradient in the student states is "
        "min(hd, λ). The factor identity gives the upper bound. Treat the student and teacher "
        "exponentials as formal variables after differentiation. Clear denominators, set the teacher "
        "variables to zero and the student ones to εX. Use i for a position and j for a word. "
        "With a = 1 − α + α(s_jᵀ h_i − t_jᵀ y_i), the linear term of the differential of row j of D, "
        "written as a column, is the sum over positions of")
    p.eq("Xⱼᵢ [ a I + (a + α) hᵢ sⱼᵀ ] δhᵢ .")
    p.p("Set every explicit teacher logit to −1 and take A = [I, 0] and B the first r coordinate "
        "columns. With explicit S and H zero, the coefficient matrix sends δH to XδH. A leading "
        "identity gives the required rank for dense gradients and A alone, and all cases if h ≥ M.")
    p.p("Let h < M and p = d − r. Make the first h rows of X the identity and the corresponding "
        "rows of S zero. Put the remaining student word vectors in the last p coordinates, writing "
        "them as (0, s_j). Use h_i = (u_i, 0), so all a equal one. The first h rows of the B gradient "
        "recover the first r coordinates of all perturbations. If A is also requested, we get the "
        "last p entries for the first min(h,r) positions too. Suppose K positive blocks remain "
        "unknown. K equals h for B only and h − r for both. Ignoring the nonzero factor 1 + α, "
        "the remaining M − h word outputs acting on the unknown blocks v_i take the form")
    p.eq("wⱼ = ∑ᵢ Xⱼᵢ uᵢ (sⱼᵀ vᵢ).")
    p.p("Select min(Kp, (M − h)r) distinct edges with position degree at most p and word degree "
        "at most r. When Kp is smaller, M − h ≥ p since otherwise M ≥ d + r forces h > 2r. "
        "Assign p consecutive words per position, cycling through the full list without restarting. "
        "Degrees differ by at most one. In the opposite case K ≥ r by the same inequality, and "
        "we interchange the two sides. For p = 0 there are no edges.")
    p.p("Use the incidence indicators as the remaining X entries. Generic s_j let each position "
        "supply all its edge values independently. Generic u_i make their assembly at each word "
        "injective. Adding the known coordinates gives the desired rank. Its minor has a nonzero "
        "lowest coefficient. As in Section 4, choose generic weights and scale both input matrices "
        "along a line. Different monomials give different exponential rates, so polynomial factors "
        "cannot cancel the minor identically. This lemma includes α = 0.")
    return p


def experiments(data):
    p=page("Appendix J    Optimizer replicas on A800")
    p.h("J.4    Which threshold does a device see?")
    p.p("At rank eight in our 8B to 0.6B setup, λ is 1,223,608 coordinates for both factors. "
        "Up to 1,194 positions the student must send at least nd coordinates when both endpoints "
        "need both gradients. A compressed reply then beats exchanging both state matrices from "
        "395 positions. Without replication the comparison is to sending teacher states alone, "
        "and the first saving is at 592 positions. These statements include a scalar KL.")
    p.p("Our implementation uses the original FP32 gradients of A and B, totaling 4,894,720 bytes. "
        "A teacher call moves 4,096n + 4,894,724 bytes, including BF16 hidden gradients. Sending both "
        "state matrices and duplicating the head computation costs 10,240n bytes. The first saving "
        "is now at 797 positions. Against the original 8,192n bytes, the teacher route begins to save "
        "at 1,196. These fixed-width thresholds do not bound arbitrary real protocols.")
    p.h("J.5    Matched updates at nonzero moments")
    p.p("Each of twelve seeds takes one training step, then supplies held-out GSM8K trajectories "
        "sampled by that student. We restore the same parameters and AdamW moments at each trial. "
        "Nested subsets of real hidden states give 16 sizes from 128 to 8,192. Each path occupies "
        "each of six slots once. Clocks cover communication, projections, reverse KL, all requested "
        "derivatives and both head optimizers. Backbone and rollout time are excluded.")
    if data:
        rows=[]
        for n in (512,1024,4096,8192):
            g=data["sizes"][str(n)]
            for base,alt in (("repeat","remote"),("refresh","dual")):
                z=g["contrasts"][alt+"-vs-"+base]
                lo,hi=z["ci95_pct"]
                rows.append([f"{n:,}","Teacher / repeat" if alt=="remote" else "Dual / refresh",
                    f"{z['payload_pct']:+.1f}",f"{z['gain_pct']:+.2f}",f"[{lo:+.2f}, {hi:+.2f}]",
                    f"{z['sign']['holm']:.4f}"])
        p.table("replica","Table 16. Head throughput with synchronized optimizer copies.",
            ["Rows","Comparison","Wire %","Gain %","95% interval","Adj. p"],rows,
            "Repeat computes both heads at each endpoint. Refresh computes on the student and sends "
            "factor gradients back. Dual uses Appendix F. Gains compare the first path to the second. "
            "Paired intervals resample seeds by GPU pair. Holm adjustment covers 16 sign tests.")
        p.p(f"Student KL, delivered gradient and optimizer state matched the original student path on "
            f"{data['matched']:,} of 6,912 calls. Both replicas matched on {data['mirrored']:,} of 5,760 "
            "required calls. The controls and all lengths are in replica_training.md.")
    return p
