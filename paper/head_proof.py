"""Proof pages, including the bit lower bound with an additional scalar loss."""
from .press import Page


def page(label):
    return Page(label,running="Communication limits for distillation with trainable language model heads")


def mixed():
    p=page("4    A mixed derivative for the whole batch")
    p.h("4.1    Expand the softmax derivative")
    p.p("Pair G with local multipliers uᵢ, and each requested head gradient with an independent matrix "
        "multiplier of matching size. Sum these pairings to obtain f. Its mixed matrix has rows for H and "
        "all multipliers, and columns for Y. Evaluate at zero head multipliers, leaving uᵢ free. For now "
        "omit the loss. Write s_j, t_j and B_j for transposed rows of S, T and B.")
    p.p("Treat x_ij = exp(s_jᵀhᵢ) as formal variables after differentiating. The linear part of Pᵢ is "
        "diag(xᵢ), since the denominator has constant term one. The teacher derivative of gᵢ is −SᵀPᵢT. "
        "Differentiation in hᵢ multiplies each linear term by its s_j. The first-degree mixed matrix is")
    p.eq("−∑ᵢⱼ xᵢⱼ bᵢⱼ (eᵢ ⊗ tⱼ)ᵀ.")
    p.p("Here e denotes a coordinate unit vector. Each b stacks the following blocks. The first two are "
        "always present. Append the block for each required derivative, in any consistent flattening order.")
    p.eq("u and H       eᵢ ⊗ sⱼ,      eᵢ ⊗ [(sⱼᵀuᵢ)sⱼ]")
    p.eq("G_B       eⱼ ⊗ Ahᵢ              G_A       Bⱼ ⊗ hᵢ              D       eⱼ ⊗ hᵢ")
    p.h("4.2    Allocate independent columns across positions")
    p.p("Let F(j) be the generic dimension spanned by all b vectors from any j positions. Relabeling "
        "positions permutes variables and coordinates, so every such subset has the same maximal rank. "
        "Finitely many nonzero polynomial minors can hold simultaneously. Submodularity of dimension "
        "makes F concave, hence F(j) ≥ jR/n where R = F(n). We can select min(nt, R) independent vectors, "
        "at most t per position.")
    p.p("Indeed, copy each position set t times. Add to every copy the same max(0, nt − R) new basis "
        "vectors in a complementary space. A subfamily touching j positions spans at least jt dimensions, "
        "as follows by adding this number to jR/n. The independent representatives theorem [8] selects "
        "one vector per copy. Discard the new vectors. Independence gives exactly the claimed count.")
    p.h("4.3    From formal variables to actual exponentials")
    p.p("For the selected m columns, the right vectors eᵢ paired with t_j are independent for generic T. "
        "Choose nonsingular m-row minors on both sides. By Cauchy–Binet the corresponding mixed determinant "
        "has a nonzero degree-m coefficient, the product of those minors on a unique square-free monomial. "
        "Higher terms cannot change it. Clearing denominators preserves this coefficient.")
    p.p("Distinct monomials give distinct bilinear polynomials in S and H as exponents. Choose parameters "
        "where their values differ and the coefficient is nonzero. Scaling H by a real scalar gives a sum "
        "of exponential functions with polynomial coefficients. Taking the largest exponent successively "
        "proves independence. The minor is real analytic and nontrivial, hence nonzero almost everywhere [9]. "
        "Fubini gives a witness in every open input set for generic heads. Using S₀ = S − BA preserves genericity.")
    return p


def rank():
    p=page("5    Counting the extra dimensions")
    p.h("5.1    When the head alone is sufficient")
    p.p("For G_B alone the appended vectors span Mb dimensions, since the outputs split by word and "
        "the vectors Ahᵢ span b dimensions. Section 4 gives mixed rank at least min(nt, Mb), even with "
        "no hidden gradients. Holding H fixed, G_B = RᵀHAᵀ gives that same upper bound on its Jacobian "
        "rank in Y. For D alone replace b by k. These two Jacobian formulas need no large vocabulary "
        "assumption. Whenever this exhausts nt we are done. Under M ≥ 3t this covers n < 3r for G_B "
        "and n < 3d for D, including requests for further outputs.")
    p.h("5.2    Three directions suffice to separate the rows")
    p.p("It remains to lower-bound the total dimension before restricting each group to t. Regard the "
        "rows of the b matrix as M by n arrays, indexed by word and position. Put E = col(S), F = col(B) "
        "and K(u) = col(diag(Su)S). The first two blocks of Section 4 span E + K(uᵢ) in column i. "
        "For u equal to the first, second or sum of the first two coordinate vectors, E, F and each "
        "K(u) form a direct sum at generic weights.")
    p.p("In the quotient by E + F, these three K spaces have zero triple intersection. Indeed, the linear "
        "monomials and distinct quadratics s₁s_j and s₂s_j are independent functions of a row s. Evaluation "
        "at generic rows preserves independence, since otherwise all evaluation vectors would lie in a "
        "proper subspace. The extra r columns of B stay independent by the size assumption. A common "
        "quadratic would be divisible by s₁, s₂ and s₁ + s₂, which forces it to vanish.")
    p.h("5.3    The rank after adding one or two factors")
    p.eq("Z = C Xᵀ + B J Hᵀ,           X = HAᵀ,          C of size M × r,    J of size r × d")
    p.p("These are all combinations of the G_B and G_A rows respectively. Modulo E in every column, "
        "the first term has dimension (M − d)b. In the r directions from B the second term extends the "
        "allowed coefficient space from col(X) to col(H), adding r(k − b). On its own it gives rk.")
    p.p("For a witness take A to select the first r coordinates. Repeat every coordinate vector of X "
        "three times as a row, paired with the three directions above. Fill the remaining rows and "
        "columns so H has rank k. If each Z column lies in E + K(uᵢ), reduction modulo E + F sends each "
        "C column to the triple intersection. Hence Z lies in E + F columnwise and must already be in E. "
        "This last step alone handles A-only. For D use A equal to the identity and omit J. Thus "
        "R ≥ 2nd + Δ, and the witness minor remains nonzero generically.")
    p.h("5.4    A single batch loss")
    p.p("Add a local multiplier times L, evaluated at multiplier zero. The new row has blocks Tᵀ(qᵢ − pᵢ). "
        "Its Jacobian in Y is positive definite because T has full column rank and the omitted word has "
        "positive mass. This row ranges over an open set. The other rows are independent of Y, so we gain "
        "one dimension unless the rank already equals nt. Sections 3 and 4 now give Theorem 1.")
    return p


def precision():
    p=page("Appendix A    An elementary proof for deterministic bits")
    p.h("A second route to the deterministic case of Theorem 2")
    p.p("Fix dimensions, generic public parameters and compact input boxes with interior. Allow arbitrary "
        "deterministic binary interaction, with no free signaling by timing. For worst-case absolute error "
        "ε in any fixed norm, the minimum number of bits satisfies")
    p.eq("Bits(ε) = C(η) log₂(1/ε) + O(1)     as ε → 0.")
    p.p("On compact neighborhoods the explicit protocols are Lipschitz for fixed bases. Rounding each "
        "coordinate on a sufficiently fine grid of spacing proportional to ε gives the upper bound. "
        "The constants can depend on weights, boxes and dimensions.")
    p.h("A.1    The gradient part is affine in the teacher")
    p.p("Set m = C(0). Pair the gradients with bounded student multipliers as in Section 4. On affine "
        "slices the result is c(x) + a(x)ᵀy, where x includes local multipliers. If C(η) = m choose "
        "m-dimensional slices where the derivative of a is invertible. Locally the coefficients range "
        "over a box. Each transcript determines a rectangle U × W in coefficient and teacher coordinates. "
        "For every coefficient in U, its inner products across W differ by at most a constant times ε. "
        "The inequalities extend to closures, so we may bound closed rectangles without a measurability assumption.")
    p.p("Pick m rows of U maximizing the absolute determinant of their stack P. A singular maximum "
        "means zero volume. Otherwise Cramer's rule bounds all expansion coefficients by one, giving "
        "volume at most 2ᵐ |det P| for U. The image PW lies in a box of side O(ε), so the rectangle "
        "volume is O(ε to the power m).")
    p.h("A.2    The extra loss coordinate is nonlinear")
    p.p("If C(1) = m + 1, take an invertible mixed minor with m old rows and the loss row. Restrict x "
        "to those m old coordinates and y to the m + 1 columns. At the center, the m tangent vectors of "
        "a together with the teacher derivative w of L form a basis. On small boxes, w stays away from zero "
        "and a projected perpendicular to any such w is uniformly bi-Lipschitz. Indeed its differential "
        "stays within half the smallest singular value of the projected center differential. Integrate along segments.")
    p.p("Now U is in x coordinates. Choose a basis of a(U) of maximum parallelotope volume. Its size "
        "is m or m + 1 for positive-volume U. Cramer's rule again bounds all coefficients by one. Fix "
        "one x in U and let w vary with y. For each w select m basis vectors of largest projected volume. "
        "A second application of the rule bounds the projected image by a constant multiple of their "
        "parallelotope. Its volume is at least a constant times |U|. Thus, summing over all m-row subsets I "
        "with stack P_I,")
    p.eq("∑_I |det [P_I  above  wᵀ]|  ≥  c |U|,          c > 0.")
    p.p("Integrate on W. Change coordinates to P_I y and unit distance along its kernel, ignoring singular "
        "terms. The determinant becomes the absolute line derivative of L. The first m coordinates have "
        "ranges O(ε). On each line L is convex, a sum of log partitions plus an affine term. It has at most "
        "two monotone pieces and range O(ε) on the fiber, so its total variation there is O(ε) even for "
        "disconnected fibers. Each rectangle has volume O(ε to the power m + 1). Covering a fixed box "
        "and taking binary logarithms proves both cases.")
    return p


def encoding():
    p=page("8    Encoding without a vocabulary-sized square matrix")
    p.h("8.1    Keep the full vocabulary in the implementation")
    p.p("Use V rows again for the frozen head W₀, output factor B and logit derivative matrix Rᵀ. "
        "The student head is W₀ + BA. Since every row of R sums to zero, the constant vector provides "
        "one constraint in addition to the d moments. With U = [1, W₀] and X = HAᵀ, we have")
    p.eq("UᵀG_B = [0  above  GᵀX − AᵀC],             C = BᵀG_B = G_A Aᵀ.")
    p.p("The bracket stacks a zero row above a matrix. We want an orthogonal transform whose first "
        "d + 1 coordinates are determined by UᵀG_B. Write Q = UZ with orthonormal columns. Let E select "
        "the leading d + 1 coordinates as columns of the identity. Rotate Q on the right using a small "
        "singular value decomposition to make EᵀQ negative semidefinite.")
    p.eq("F = E − Q,            K = I − QᵀE,            O = I − F K⁻¹ Fᵀ")
    p.p("Then OE = Q by FᵀE = K, and O is orthogonal by FᵀF = K + Kᵀ. The singular values of K lie "
        "between one and two. For any matrix Y, the first rows of OᵀY equal ZᵀUᵀY. We transmit the remaining "
        "rows, called the tail, and apply O to reassemble Y. Storing F, Z and the small inverse costs "
        "O(Vd + d²). No vocabulary-sized square matrix is formed. The base transform is reusable.")
    p.h("8.2    At least d positions")
    p.p("Send G, the tail of G_B in the base transform and the tail of G_Aᵀ in the transform for Aᵀ. "
        "First assemble a provisional matrix Y from the G_B tail and the moment [0 above GᵀX]. "
        "Set J = QZᵀ[0 above Aᵀ]. Restoring the omitted term changes Y by −JC. Thus")
    p.eq("C = (I + BᵀJ)⁻¹ BᵀY,              G_B = Y − JC.")
    p.p("This is an r-dimensional solve. The inverse exists generically, since at B = 0 the matrix is "
        "the identity. The moment C now suffices to reconstruct G_A. Near singularity one can rebuild "
        "the frame on the current head or send uncompressed gradients.")
    p.h("8.3    Between r and d positions")
    p.p("For r ≤ n < d split B and G_B in the base transform into leading parts B₀, Y₀ and tails B₁, Y₁. "
        "Send G, RB and the tail of Y₁ under a second transform built on B₁. From RB and H the receiver "
        "knows G_A and C, hence Y₀. Use B₁ᵀY₁ = C − B₀ᵀY₀ to recover Y₁, then assemble G_B. Genericity "
        "ensures B₁ has full column rank. This reaches the shorter-batch count in Table 1.")
    p.p("The factor-dependent transforms require refreshing as parameters change. The orthogonal step "
        "controls the rotation, while the moment solve and subtraction can amplify rounding error. Section 11 "
        "checks all three gradient blocks separately.")
    return p
