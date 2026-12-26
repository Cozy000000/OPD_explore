"""Sufficient rank condition and direct verification for actual frozen BF16 matrices."""
from .head_proof import page


def proof():
    p=page("Appendix L    Fixed checkpoint coefficients")
    p.p("An almost-everywhere theorem for real weights does not automatically apply to a checkpoint. "
        "For the frozen heads we can remove this assumption by verifying one determinant. We keep the "
        "continuous protocol and open input domain of Section 2. The entries of each public checkpoint "
        "are interpreted as exact dyadic rationals, with real arithmetic throughout distillation.")
    p.h("L.1    A single sufficient test")
    p.p("Write S and T for the full V-row heads, including the reference row. Assume d ≤ t < V. "
        "Let s be the first student column, e the all-ones vector and P the projection orthogonal "
        "to e. Concatenate S, diag(s)S, diag(s)²S and further powers. Let B contain the first t "
        "columns of this list. The condition is that K = [e,B]ᵀ[e,T] has nonzero determinant. "
        "The Schur complement at V makes BᵀPT invertible, so every prefix of its rows is independent "
        "and TᵀPT is positive definite. This condition suffices for the exact total and teacher-only "
        "counts of Appendix B for all fixed mixture coefficients and public loss summaries.")
    p.h("L.2    Interactive lower bound")
    p.p("At zero student and teacher states, the mixed derivative with respect to the student multiplier "
        "and teacher input equals −SᵀPT/V. Take the multiplier to be the first coordinate vector. "
        "Write X = PS. The other block of the mixed derivative equals −α times the transpose of "
        "diag(Ps)X multiplied by PT/V. Centering the student columns in each quadratic feature changes "
        "it by a linear combination of e and the original columns of S. For α > 0 the first r = min(2d,t) "
        "rows of the stacked matrix are therefore independent. For α = 0 use r = d.")
    p.p("If r < t, each loss row can add one more dimension. At zero the derivative of the loss in y "
        "vanishes. Its derivative in a direction v is TᵀPTv/V. Choose v so this vector is outside the "
        "existing row span. Set each teacher state to a small nonzero multiple of v. Divide the extra row "
        "by that multiple and pass to the limit. Continuity gives independence for sufficiently small "
        "multiples. Across n positions the gradient rows occupy separate blocks. Public loss summaries "
        "of rank l add l rows. The analytic minor and continuous mixed-rank arguments now apply, and the "
        "upper bounds need no genericity assumption.")
    return p


def result(rows):
    p=page("Appendix L    Exact tests on Qwen3 heads")
    p.h("L.3    Communication from the teacher alone")
    p.p("Suppose two teacher inputs give the same one-way transcript. Set a = T(y − y′) at one "
        "position. For any positive reverse weight, equality of the student gradients over an open set "
        "forces the expectation of a under the student probabilities to have a constant gradient. "
        "Analytic continuation and boundedness make the expectation constant, say c. Multiply by "
        "the partition function. Evaluating at zero and taking derivatives once in a column direction "
        "and repeatedly in the first direction gives [e,B]ᵀ(a − ce) = 0. Thus K invertible forces "
        "equal teacher states at every position. This proves the one-way count without requiring that "
        "all student rows differ.")
    if rows:
        records=[]
        for r in rows:
            label="0.6B" if r["d"]==1024 else "4B"
            records.append([r["teacher"].rsplit("-",1)[1],label,f"{r['size']:,}",str(r["prime"]),
                str(r["det"]),f"{r['reverse']:,}",f"{r['teacher_only']:,}",f"{r['forward']:,}"])
        p.table("checkpoint","Table 19. Exact rank tests for four frozen head pairs.",
            ["Teacher","Student","Order","Prime","Residue","Rev.","One-way","Fwd."],records,
            "Residue is the determinant of K modulo the listed prime. The last three columns give the "
            "per-position real dimensions for hidden gradients alone. One-way uses positive reverse "
            "weight. The forward count also holds with no feedback. The 4B model is Instruct-2507.")
    p.h("L.4    Exact arithmetic")
    p.p("For each head we read all 151,936 rows, using tied embeddings for the students. Reduce each "
        "BF16 coefficient modulo an odd prime using the inverse of two for negative binary exponents. "
        "A nonzero determinant after this reduction proves nonsingularity over the rationals. A zero "
        "would be inconclusive. We accumulated integer products in binary64 [24]. Even at prime 251, "
        "all partial sums are bounded by 9,496,000,000, well below the exact integer limit. We checked "
        "the pivot permutation and the full triangular factorization in the same field.")
    p.p("These certificates apply to the stored coefficients under real arithmetic. They leave open the "
        "cost on discrete token histories, the byte cost at a chosen precision and the case of updated heads.")
    p.ref("[24]","J.-G. Dumas, P. Giorgi and C. Pernet. Dense linear algebra over finite fields. 2006.",
          "https://arxiv.org/abs/cs/0601133")
    return p
