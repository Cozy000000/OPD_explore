"""Bit communication with private or public randomization and variable lengths."""
from opd.analysis import read
from .head_proof import page


def probability():
    p=page("6    Randomized protocols at high precision")
    p.h("Theorem 2    Bit complexity for joint recovery")
    p.p("Fix dimensions, generic public parameters and compact input boxes with interior. Use arbitrary "
        "binary protocol trees with independent private or shared randomness, no free timing or termination "
        "channel, and almost sure termination on every input. The student must approximate the entire "
        "output in any fixed norm. Set m = C(η) and L = m log₂(1/ε). Fix any 0 < ρ ≤ 1. As ε tends to "
        "zero the following costs are optimal up to additive constants.")
    p.eq("Success at least ρ on every input, worst length                         L + O(1)")
    p.eq("Success at least ρ on every input, worst expected length           ρL + O(1)")
    p.eq("Root mean square error at most ε, worst expected length             L + O(1)")
    p.p("Success means joint error at most ε. Worst expected length takes the supremum over inputs after "
        "averaging over coins. The root mean square requirement also holds separately on each input. "
        "The deterministic constructions of Section 3 are Lipschitz on compact neighborhoods at fixed "
        "bases. Quantizing each coordinate at a sufficiently small constant times ε gives the first and "
        "third upper bounds. Running this protocol with probability ρ and returning a constant otherwise "
        "gives the second. One bit suffices to announce a private choice.")
    p.h("6.1    A smooth phase with full mixed rank")
    p.p("Use the scalar f from Sections 4 and 5, including the loss multiplier when requested. On small "
        "boxes, vector error at most τ implies scalar error at most cτ for a fixed c because the student "
        "multipliers are bounded. Restrict to m input coordinates on each side where the mixed derivative "
        "is nonsingular. Change variables to make it the identity at the center and stay within operator "
        "norm 1/2 on a slightly larger box. For uniform probability on the smaller boxes and |s| ≥ 1,")
    p.eq("|E [a(x)b(y) exp(isf(x,y))]|  ≤  C |s|^(−m/2) ‖a‖₂ ‖b‖₂ .")
    p.p("This is the local nondegenerate oscillatory integral estimate [12]. To see it, use smooth cutoffs "
        "equal to one on the smaller boxes. For the resulting integral operator T the kernel of T times its "
        "adjoint integrates in y with phase f(x,y) − f(x',y). Its y gradient has length at least half "
        "the distance between x and x' by integrating the mixed derivative along the segment. All y "
        "derivatives are bounded by constants times that distance.")
    p.p("Divide the phase by this distance for distinct points. Integrate by parts N times along the "
        "normalized phase gradient divided by its squared norm. Combining with the trivial bound gives "
        "a kernel bounded by a constant times (1 + |s| ‖x − x'‖)^(−N). Taking N > m and integrating "
        "in either variable gives O(|s|^(−m)). The Schur test and a square root give the estimate.")
    return p


def length():
    p=page("7    How often can a short transcript succeed?")
    p.h("7.1    Control the phase on a union of rectangles")
    p.p("Use uniform grids with cells of side at most ε^(2+m/2) on the smaller boxes. Extend arbitrary "
        "grid weights as constants on cells. Replacing the phase kernel by its center values changes "
        "it by O(|s| ε^(2+m/2)), so the bound in Section 6 still holds up to frequencies of order 1/ε. "
        "This uses a single finite input distribution with no input measurability assumption.")
    p.p("Fix the coins. Each transcript is a rectangle U × W, on which the estimate is a function of "
        "x. Absorb its negative phase in the student weight. Section 6 bounds the resulting correlation "
        "by C |s|^(−m/2) times the square root of the rectangle probability. Sum over disjoint transcripts "
        "of length B at most b. Cauchy–Schwarz and at most 2^(b+1) terms give, after averaging coins [13],")
    p.eq("|E [1{B ≤ b} exp(is e)]| ≤ C 2^(b/2) |s|^(−m/2),       e = f − estimate.")
    p.h("7.2    A nonnegative trigonometric polynomial")
    p.p("Let ε ≤ τ ≤ τ₀ for a small constant τ₀, and put z = 2^b τ^m ≤ 1. Choose K as the ceiling of "
        "z^(−1/(m+2)). Take s₀ = 1/(4cKτ). For the error e define the following kernel, summing over "
        "integers j from zero to K − 1.")
    p.eq("Φ(e) = | K⁻¹ ∑_j exp(ij s₀ e) |²")
    p.p("It is at least cos²(1/4) whenever |e| ≤ cτ, and nonnegative "
        "otherwise. Its constant coefficient is 1/K. Its other coefficients are nonnegative and sum to "
        "less than one, with absolute frequencies between s₀ and O(1/ε). Thus")
    p.eq("Pr{ |e| ≤ cτ, B ≤ b }  ≤  C [1/K + 2^(b/2) (Kτ)^(m/2)]  ≤  C' z^(1/(m+2)).")
    p.p("For success probability ρ put τ = ε. The worst length is at least L − O(1). For each integer "
        "b below L the probability of exceeding b is at least ρ − C 2^((b−L)/(m+2)). Summing gives "
        "expected length at least ρL − O(1). A worst input costs at least this average.")
    p.p("For root mean square error take τ = ε 2^((L−b)/(2m)), between ε and √ε. Markov's inequality "
        "bounds the failure term by 2^((b−L)/m). The short success term is at most C 2^((b−L)/(2m+4)). "
        "Both sum to constants over b below L, forcing expected length at least L − O(1).")
    z=read("next/precision.json")
    p.h("7.3    A finite check of the rectangle calculation")
    p.p("With d = 2, t = 5 and V = 16, adding the loss as an output raises the one-position mixed rank from "
        "four to five. Fixing h, use one gradient component and KL as local teacher coordinates. Pair "
        "them with two student multipliers on grids to obtain normalized Fourier matrices. The teacher "
        "sends b leading bits of its grid index, then the student selects a phase for each record to "
        "maximize correlation. With N teacher points on an equally spaced square grid the exact bound "
        "is √(2^b/N). Inverting the two-dimensional teacher coordinates by Newton iteration yielded "
        f"a maximum residual of {z['max_chart']:.3g}. "
        f"For {z['grids']} grids and {z['tests']} index-prefix protocols the largest excess over the exact "
        f"correlation bound was {z['max_bound_excess']:.2g}. This checks the arithmetic on a special slice.")
    return p
