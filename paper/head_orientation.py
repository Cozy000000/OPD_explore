"""Frozen-head interpolation between forward and reverse objectives."""
from opd.analysis import read
from .head_proof import page


def costs():
    p=page("Appendix B    Direction and precision of the KL loss")
    p.h("B.1    A changing coefficient")
    p.p("The preceding experiments keep the reverse KL objective. Other distillation methods vary the "
        "divergence [16, 17]. Here we freeze both heads, allow any vocabulary size and ask how the "
        "communication cost changes for a public mixture. Let p denote the student and q the teacher. "
        "Besides all hidden gradients, request C times the vector of position losses. The public matrix "
        "C has k independent rows, where k may range from zero to n.")
    p.eq("L = (1 − α) KL(q ‖ p) + α KL(p ‖ q),          0 ≤ α ≤ 1")
    p.eq("d₀ = min(nt, nd + k),                  d₁ = min(nt, 2nd + k)")
    p.h("Theorem 3    A uniform interpolation law")
    p.p("Under the same open input and genericity assumptions, exact continuous interactive communication "
        "costs d₀ for pure forward KL and d₁ for every positive reverse weight. If only the teacher sends "
        "messages, the corresponding costs are d₀ and nt. In the interactive bit model of Theorem 2, "
        "replace its leading term by A below. The additive constants hold uniformly over the coefficient.")
    p.eq("A = d₀ log₂(1/ε) + (d₁ − d₀) log₂ max(1, α/ε)")
    p.p("Thus for t ≥ 2d, k = 0 and α = √ε the leading bit cost is 1.5nd log₂(1/ε). Exact real "
        "communication still costs 2nd. All limits fix dimensions and compact input boxes with interior.")
    p.h("B.2    Separate what requires high precision")
    p.p("Use full vocabulary rows and put z = Sh, a = Ty, P = diag(p) − ppᵀ. Let H(q) denote entropy. "
        "Up to student-only terms, the gradient is −m and the loss is r − hᵀm, where")
    p.eq("m = (1 − α) Sᵀq + α SᵀPa")
    p.eq("r = −(1 − α) H(q) + α [log Zₜ − pᵀa + hᵀSᵀPa].")
    p.p("Recovering all m and Cr therefore suffices in either direction, with uniformly bounded error "
        "amplification on compact boxes. Their dependence on h scales with α. Without removing hᵀm, "
        "the loss itself would still vary with h at α = 0.")
    p.p("For exact computation send the teacher states, or send H and return these moments. At α = 0 "
        "the teacher can supply the moments directly [23]. For bits, let δ = min(1, ε/α), using one at α = 0. "
        "When t ≤ d send y finely. When d < t ≤ 2d send y on the coarse δ grid, then refine just Sᵀq "
        "and the aggregate negative entropies by sending residuals of size O(δ) at resolution ε. Use "
        "the coarse y for the reverse term. For t > 2d send h coarsely, then return all m and Cr finely. "
        "In both constructions the error from the coarse grid is O(αδ). Scaling both grids by a fixed "
        "small constant achieves the tolerance. Counting bits gives A up to additive constants.")
    return p


def limits():
    p=page("Appendix B    Matching lower bounds")
    p.h("B.3    A mixed matrix with two scales")
    p.p("Pair each m with a student multiplier u and Cr with a multiplier vector. Divide only the h "
        "rows of the mixed derivative by α. Section B.2 gives an analytic extension to zero throughout "
        "a neighborhood, even for nonzero loss multipliers. Set u to the first coordinate vector, loss "
        "multipliers to zero and h and y to zero. Both distributions are uniform. At each position the "
        "rows for u are SᵀPT. The divided h rows are centered products of the first centered column of S "
        "with each centered column, transposed and multiplied by T/V.")
    p.p("The constant, linear monomials and distinct quadratics formed this way are independent functions. "
        "Generic evaluation, centering and the generic teacher map therefore give min(t,d) independent u "
        "rows and another min(t,2d) − min(t,d) divided rows. If t > d, choose k pivot positions of C. "
        "For d < t ≤ 2d drop one divided row at each pivot to make space. When t > 2d there is already space.")
    p.p("The derivative of r in y vanishes at the center and its Jacobian there is the positive definite "
        "TᵀPT for every α. Perturb y at the pivots so that these derivatives point in the missing directions "
        "to first order. The pivot matrix is invertible, giving k new undivided rows. When t ≤ d the "
        "u rows suffice. This yields d₀ ordinary rows and d₁ − d₀ divided rows. Analyticity and Section 3 "
        "give the exact lower bounds. For teacher-only communication, a transcript collision would make "
        "the gradient of the expected teacher logit difference constant when α > 0. That expectation is "
        "analytic and globally bounded, hence constant. Section 15 then gives nt.")
    p.h("B.4    Uniformity in the coefficient")
    p.p("For the selected mixed minor write f_xy = D M, with D equal to one on the first d₀ rows and "
        "α on the others. On a small box M stays sufficiently close to a fixed invertible matrix. Such a "
        "box exists for each α in any open input domain and persists on a parameter neighborhood. Compactness "
        "gives a finite cover of [0,1]. In Section 6 use the distance ‖D(x − x')‖ in the integration by parts. "
        "It lower-bounds the phase gradient up to a constant and controls every positive-order y derivative. "
        "Integrating the resulting kernel on bounded boxes gives operator norm O(W(1/|s|)^(−1/2)), where")
    p.eq("W(τ) = τ^(−d₀) max(1, α/τ)^(d₁−d₀).")
    p.p("Repeat Section 7 with grid dimension d₁ and K the ceiling of (W(τ)/2^b)^(1/(d₁+2)). Since "
        "W(Kτ) ≥ W(τ) K^(−d₁), the short success probability is O((2^b/W(τ))^(1/(d₁+2))). "
        "Use A = log₂ W(ε) and thresholds ε 2^((A−b)/(2d₁)) in the tail sums. This proves Theorem 3.")
    d=read("next/kl_orientation.json")
    p.p(f"All {len(d['ranks']):,} small-matrix rank cases matched. The largest discrepancy against "
        f"automatic differentiation was {d['max_auto']:.3g}. On {len(d['coarse'])} rounding tests the largest "
        f"coordinate error divided by the nominal fine spacing was {d['max_ratio']:.3g}. See kl_orientation.md.")
    return p


def teacher():
    p=page("Appendix B    Messages sent only by the teacher")
    p.h("B.5    The full price of a one-way link")
    p.p("Theorem 4. If the student cannot send a message, replace d₁ by m = nt in the bit formula "
        "of Theorem 3. This holds even for low constant success probability and variable record length. "
        "For t = 4d, no loss rows and α = √ε, the coefficient of nd log₂(1/ε) is 2.5 one way and 1.5 "
        "with interaction. At α = 1 the hidden derivatives alone force the one-way cost of sending all "
        "teacher states at high precision. Requesting additional head derivatives leaves this cost unchanged.")
    p.p("For t > d use the coarse teacher state and fine residual construction of B.2 for every t. For "
        "t ≤ d send fine teacher states. For the converse, write x for all student states and y for all "
        "teacher coordinates. The equivalent target in B.2 is Ψ(x)Φ(y) for the following vector.")
    p.eq("Φ(y) = ((1 − α) Sᵀq, C[−(1 − α) H(q) + α log Zₜ], αy)")
    p.p("Stack the position terms. The analytic matrix Ψ is independent of α. No nonzero v makes Ψ(x)v "
        "vanish on a box. The gradient components would force a constant derivative of a bounded logit "
        "expectation, as in B.3. This first forces the final block of v to vanish, then the remaining "
        "blocks. For unit v and uniform x on a small box, Pr(‖Ψ(x)v‖ ≤ z) ≤ c z^(κ) for some κ > 0. "
        "Indeed, at each (x,v) some component has a nonzero directional derivative of finite order, "
        "possibly zero. Cover the compact product by finitely many neighborhoods on which the derivative "
        "stays bounded away from zero. On each line in that direction the order-j estimate for j ≥ 1 "
        "is O(z^(1/j)) [18]. Integrate the slices. Order zero gives no small values for small z.")
    p.h("B.6    Two teacher inputs with the same message")
    p.eq("W(τ) = τ^(−d₀) max(1, α/τ)^(m−d₀)")
    p.p("For uniform y′ on a small box and D ≥ 1, the probability that Φ(y′) is within Dτ of Φ(y) "
        "is at most cD^m/W(τ). Near α = 0 the first two blocks have d₀ independent coordinates by B.3. "
        "Complete them with m − d₀ teacher coordinates to a uniformly invertible local chart. The "
        "former vary by O(Dτ), the latter by O(min(1,Dτ/α)). Away from zero use the last block alone. "
        "Both probability estimates persist on grids of mesh ε² at scales τ ≥ ε, by bounded derivatives.")
    p.p("Fix the coins. Each short message j selects teacher inputs of mass w_j. For each x let s_j(x) "
        "be the mass in that set also decoded to tolerance τ. The squared probability of being accurate "
        "and sending at most b bits is at most the sum of E[s_j(x)²]/w_j by Cauchy–Schwarz. Expand the "
        "squares with two teacher draws. Nearby pairs contribute O(2^b D^m/W(τ)) by the chart bound. "
        "Distant pairs must approximate the same answer and contribute O(D^(−κ)) by B.5. Take "
        "D = (W(τ)/2^b)^(1/(m+κ)) when 2^b ≤ W(τ). A positive power of 2^b/W(τ) bounds success. "
        "Average over coins and sum tails as in Section 7. No simultaneous accuracy guarantee is needed.")
    d=read("next/kl_orientation.json")["oneway"]
    p.h("B.7    A check on decoding")
    p.p(f"Stacking Ψ over test queries gave full column rank on {len(d['stack'])} small instances. The "
        f"largest absolute error from direct evaluation in double precision was {d['max_error']:.3g}. "
        f"For each of {len(d['tests'])} quantized messages we tried three student inputs. The maximum "
        f"error was {d['max_ratio']:.3g} times the nominal spacing. These tests check the factorization "
        "and the encoder. The lower bound uses arbitrary randomized protocols.")
    return p
