"""Separate teacher return cost and the role of shared optimizer history."""
from opd.analysis import read
from .head_proof import page


def returns():
    p=page("Appendix C    Paying for teacher replies")
    p.h("C.1    When student messages are free")
    p.p("Let P be the number of student coordinates sent to the teacher and Q the number returned. "
        "Theorem 1 minimizes P + Q. Appendix B also examines P = 0. We now minimize Q alone, allowing "
        "any finite P. This separates the amount of information in a reply from the cost of specifying "
        "a student input. We return to reverse KL and the outputs in Table 1.")
    p.h("Theorem 5    Minimum return cost")
    p.p("For d ≥ 1, 1 ≤ r ≤ d and M ≥ d + r, the exact continuous return cost below equals the generic "
        "rank of the requested output Jacobian in Y. Theorem 2 also holds with this coefficient when "
        "only teacher bits incur cost. Student bits cannot convey extra information from the teacher.")
    p.eq("Q(η) = min { nt, nd + Δ + η }")
    p.p("Use the same two protocols. For the lower bound fix H. Removing the h rows of the mixed matrix "
        "in Section 4 leaves the Jacobian of the requested derivatives. This removes all quadratic directions. "
        "The first-order coefficients have nd directions from E, plus Δ from the head arrays modulo E, "
        "using only independence of the columns of [S,B]. Apply the selection and exponential arguments "
        "of Sections 4 and 5, including the extra loss row. The upper protocols are smooth in Y with H "
        "and the bases fixed. Hence this Jacobian has exactly the stated generic rank.")
    p.p("Restrict Y to a small slice on which the corresponding output minor is bi-Lipschitz. With H fixed, "
        "two identical teacher transcripts imply identical student messages and estimates. Exact replies "
        "must therefore distinguish every point of the slice. For bits, also fix all coins. Teacher grid "
        "points decoded within τ from the same return string have diameter O(τ). On a uniform grid of "
        "mesh ε², the probability of accuracy τ ≥ ε with at most b return bits is bounded by a constant "
        "times 2^b τ^(Q(η)). Sum tails as in Section 7.")
    d=read("next/repeated.json")
    p.table("reply","Table 9. First position count that saves coordinates relative to sending teacher states.",
        ["Adapter rank","Teacher reply only","Total communication"],
        [[str(r["rank"]),f"{r['first_return']:,}",f"{r['first_total']:,}"] for r in d["thresholds"]],
        "Figure 1 dimensions, both factors trained, no loss scalar. At 512 positions with rank 8 the "
        "reply uses 1,735,608 instead of 2,097,152 coordinates. The required student input of 524,288 "
        "coordinates makes this particular route more expensive in total.")
    p.p("If nt ≥ 2nd + Δ + η under Theorem 1, the remote route minimizes both Q and P + Q. It therefore "
        "minimizes γP + Q for any 0 ≤ γ ≤ 1. The direct route does so when nt ≤ nd + Δ + η. The intermediate "
        "region needs a stronger argument. Appendix E resolves every price and every hard outbound limit.")
    return p


def history():
    p=page("Appendix C    Several steps in one transcript")
    p.h("C.2    Independent inputs and dependent optimizer states")
    p.p("Consider a fixed number J of reverse KL calls. Each has an external pair (H,Y). The teacher head "
        "is fixed. The initial student head and optimizer are public. The next state depends smoothly on "
        "the previous state, student inputs and requested outputs. The student must recover each step's "
        "specified outputs. Both parties may see all their own inputs before exchanging a single joint "
        "transcript. All external inputs together range over an open product box.")
    p.h("Theorem 6    A direct sum with state updates")
    p.p("Write C_j and Q_j for the costs with the past state held fixed at step j. Assume a common interior "
        "path with all single-step rank witnesses and smooth update maps in its neighborhood. The total "
        "communication and the teacher replies are bounded below by the respective sums of C_j and Q_j. "
        "These sums also replace the coefficients in the lower bounds of Theorem 2, for a joint error "
        "criterion and fixed J. One can select such a path successively if every reachable head satisfies "
        "the generic conditional rank conditions.")
    p.p("Pair each step's outputs with their own student multipliers, obtaining f_j. These multipliers "
        "do not enter the state updates. Let x_j include H and the multipliers at time j. Use y_j for the "
        "teacher input. For auxiliary constants z_j consider the mixed derivative of the following scalar.")
    p.eq("f(x, y) = ∑ⱼ zⱼ fⱼ(x₁, …, xⱼ, y₁, …, yⱼ)")
    p.p("Select C_j rows and columns at each stage using the nonsingular conditional minors. In the "
        "combined determinant, take the coefficient with degree C_j in every z_j. Only the first diagonal "
        "block can supply the C₁ factors of z₁. This exhausts the first rows and columns. Continuing "
        "inductively shows the coefficient is exactly the product of conditional determinants. For some "
        "choice of z the combined minor is nonzero. Apply Sections 3 and 6. For replies alone, fix the "
        "student inputs. The Jacobian in the teacher variables is block lower triangular with conditional "
        "Jacobians on the diagonal. Apply C.1 to the combined minor.")
    p.h("C.3    When the bounds match")
    p.p("Suppose the minimizing placement stays fixed or switches once from teacher to student. The "
        "teacher maintains the shared optimizer through the remote phase. It needs no student head in "
        "the remaining phase. For replies alone, the student can also send a fresh head for free. Require "
        "continuous choices of bases, and for bits use one smooth chart on a compact neighborhood. Share "
        "decoded inputs and outputs for state updates. With fixed J, Lipschitz propagation costs a constant "
        "factor in grid spacing. More switches can require state synchronization.")
    d=read("next/repeated.json")
    p.p(f"We checked {2*len(d['rows']):,} return ranks and differentiated through {len(d['sequence'])} "
        "three-step sequences with a smooth second-moment update. Both ranks matched the sums in all cases. "
        "See repeated.md. Actual autoregressive histories need not contain the stipulated open product.")
    return p
