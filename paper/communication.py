"""A separate paper on what a single reverse-KL call must communicate."""
from . import gen_fig12,head_proof,head_evidence,head_bits,head_training,head_orientation,head_repeated,head_objectives,head_directional,head_tilt,head_widths,head_mirrored,head_contraction,head_checkpoint


def pages(probe):
    from opd.analysis import read
    live=read('next/stream/summary.json')
    directions=read('next/directions/summary.json')
    dual=read("next/dual/summary.json")
    contractions=read("next/contraction/summary.json")
    return [intro(probe,live),statement(),protocols(),head_proof.mixed(),head_proof.rank(),
            head_bits.probability(),head_bits.length(),head_proof.encoding(),head_evidence.design(probe),
            head_evidence.latency(probe),head_evidence.errors(probe),head_training.method(live),
            head_training.timing(live),head_training.stability(live),discussion(probe),head_proof.precision(),
            head_orientation.costs(),head_orientation.limits(),head_orientation.teacher(),
            head_repeated.returns(),head_repeated.history(),head_objectives.message(directions),
            head_objectives.effects(directions,read('next/answer_length/summary.json')),head_directional.budget(),head_directional.isolation(),
            head_directional.fibers(),head_directional.partition(dual),
            head_tilt.forward(),head_tilt.coding(),head_tilt.positive(),
            head_tilt.targets(read('next/targets/summary.json')),head_widths.controls(read('next/widths/summary.json')),
            head_mirrored.theorem(),head_mirrored.jacobian(),head_mirrored.experiments(read('next/replica/summary.json')),
            head_contraction.paired(contractions),head_contraction.endpoints(contractions),
            head_checkpoint.proof(),head_checkpoint.result(read("next/checkpoint/summary.json")["summary"]),references()]


def intro(d,live=None):
    p=head_proof.page("Abstract")
    p.title("Communication Limits for Distillation", "with Trainable Language Model Heads")
    p.h("Abstract")
    p.p("When a teacher and a student run on separate devices, either device can compute a full-vocabulary "
        "distillation loss. We determine the least communication that lets the student recover all hidden "
        "gradients and specified output-head derivatives of reverse KL. We count continuous real messages "
        "in both directions, allow joint coding across positions and assume public current weights. "
        "For generic wide heads and sufficiently many positions, training both rank-r factors adds "
        "r(V − 1 − r) coordinates to the route through the teacher. At shorter lengths the cost depends "
        "on batch rank. We derive the exact directional budgets, including the case where both devices "
        "must recover the head gradients. "
        "Under the mixed-rank conditions the total count "
        "governs randomized bit costs at high precision, including expected length under a per-input root mean square error limit.")
    p.h("1    Which device should compute the derivatives?")
    p.p("Sending teacher activations lets the student evaluate both output heads locally [1, 2]. The reverse "
        "route sends student activations and returns their gradients. A narrower student can make this route "
        "cheaper. Training the output head introduces a second return value, a gradient with one row per "
        "word. We ask how much of that matrix the student can already reconstruct. This matters even for "
        "low-rank adaptation [3], where both factor gradients share information with the hidden gradients.")
    p.figure(gen_fig12,"Figure 1. Minimum real coordinates as a fraction of sending teacher states. The student "
        "and teacher widths are 1,024 and 4,096, with 151,936 words [4]. Public generic heads, independent "
        "inputs on an open set and the requested gradients define the comparison. The batch loss is omitted. "
        "Numbers above the plot mark the first savings for each pair of trainable factors. Before each "
        "threshold the curve coincides with the dense head. The frozen head needs only hidden gradients.")
    if d:
        p.p(head_training.abstract(live) if live else head_evidence.abstract(d))
    return p


def statement():
    p=head_proof.page("2    The cost of a specified set of derivatives")
    p.h("2.1    A two-party problem for one batch")
    p.p("The student holds n hidden vectors of width d. The teacher holds the corresponding vectors of "
        "width d_T. Inputs range over a joint open set, so the result applies on any smaller open product "
        "box. Both parties know the current linear heads, the adapter factors and the temperature, which "
        "we absorb into the weights. We condition on sampled prefixes. The objective L sums student-to-teacher "
        "KL over the n positions, without differentiating through sampling.")
    p.p("Subtract the last logit from each of V logits and retain M = V − 1 differences. Write S and T for "
        "the resulting heads with M rows and widths d and t = min(d_T, M). For a wider teacher we can send "
        "the M differences and restrict the lower bound to an M-dimensional input slice. Let H and Y stack "
        "the transposes of the student and teacher columns h and y. The adapter has S = S₀ + BA with B of "
        "size M by r and A of size r by d. In B we also subtract the last row.")
    p.h("2.2    What must the student output?")
    p.p("At position i take the first M probabilities p and q from the softmax of Sh and Ty, each extended "
        "with a final zero logit. The retained probabilities sum to less than one. Differentiating KL gives "
        "the following derivatives with respect to relative logits, hidden states and head parameters.")
    p.eq("Pᵢ = diag(pᵢ) − pᵢ pᵢᵀ,      vᵢ = Pᵢ(Shᵢ − Tyᵢ),      gᵢ = Sᵀvᵢ")
    p.eq("D = ∑ᵢ vᵢ hᵢᵀ,                 G_B = DAᵀ,                 G_A = BᵀD")
    p.p("Stack the transposed g vectors in G. The final row of a full output gradient equals the negative "
        "sum of its first M rows. The student must recover G, the derivatives specified in Table 1 and, "
        "if η = 1, a single batch loss L. Otherwise η = 0.")
    p.h("Theorem 1    Exact continuous communication")
    p.p("Use a deterministic protocol with a fixed finite schedule and fixed message widths, continuous in "
        "the inputs. Count all real coordinates sent and allow free local computation. For generic parameters, "
        "2 ≤ d, 1 ≤ r ≤ d, M ≥ 5d and M ≥ 3t, put k = min(n, d) and b = min(n, r). The minimum is")
    p.eq("C(η) = min { nt,  2nd + Δ + η }.")
    p.table("head_delta","Table 1. Extra coordinates required on the route through the teacher.",
            ["Additional outputs","Parameter trained","Δ"],
            [["None","Frozen head","0"],["G_A","Input factor A","rk"],
             ["G_B","Output factor B","b(M − d)"],["G_A and G_B","Both factors","b(M − d) + r(k − b)"],
             ["D","Full output head","k(M − d)"]],
            "Generic means outside a set of Lebesgue measure zero in the free weights. The size assumptions "
            "are sufficient. The full-rank condition on B excludes zero initialization from the two-factor formula.")
    return p


def protocols():
    p=head_proof.page("3    Matching protocols and a continuous lower bound")
    p.h("3.1    Two ways to finish the call")
    p.p("The teacher can always send nt coordinates. Alternatively, the student sends H. The teacher returns "
        "G and the optional scalar loss. Both parties now know the right sides of the first two equalities "
        "below. Write X = HAᵀ and let R be the matrix with rows vᵢᵀ.")
    p.eq("SᵀD = GᵀH,           SᵀG_B = GᵀX,           BᵀG_B = G_A Aᵀ")
    p.p("For A alone send the smaller of G_A and RB. The latter recovers G_A as (RB)ᵀH. For B alone "
        "with n ≥ r send the components of each column of G_B perpendicular to the columns of S. "
        "Its other components follow from SᵀG_B. The dense case follows by setting A to the identity "
        "and r to d in the B-only construction.")
    p.p("For both factors and n ≥ d, first recover G_B. The last identity now leaves only the components "
        "of each row of G_A in the null space of A. For r ≤ n < d, send RB together with the components "
        "of G_B perpendicular to the columns of [S, B]. Recover G_A and use both moment constraints on G_B. "
        "This needs nr + r(M − d − r) extra coordinates. For n < r in either case requiring G_B, or n < d "
        "for D, sending the teacher input attains the smaller branch. All bases depend only on public "
        "parameters, so a rank-deficient batch causes no discontinuity.")
    p.h("3.2    A rank lemma for continuous transcripts")
    p.p("Classical lower bounds use derivatives to study distributed computations [5, 6]. Here only the "
        "target function needs derivatives. If the student computes a twice continuously differentiable "
        "scalar f(x, y) whose mixed derivative has rank m at an interior point, the transcript needs at "
        "least m coordinates. To see this, choose m-column maps U and W from a nonsingular minor so that "
        "Uᵀ f_xy W is the identity at that point. On a small product box it stays within operator norm 1/2.")
    p.p("If the transcript has width below m, restrict it to x = x₀ + ρUz and y = y₀ + ρWz on the unit "
        "sphere in m dimensions. Pad it to m − 1 coordinates. Borsuk–Ulam [7] gives antipodes with equal "
        "transcripts. For m = 1 the empty transcript suffices for this argument. Each message depends only "
        "on its sender and history, so both crossed inputs have the same transcript as well. On each student "
        "input the output must agree across both teacher inputs. The four-corner difference vanishes.")
    p.eq("∫∫ zᵀ Uᵀ f_xy(x₀ + sUz, y₀ + tWz) Wz  ds dt  ≥  2ρ²")
    p.p("Integrating over the square from −ρ to ρ in each coordinate gives that very difference, a contradiction. "
        "The student may freely introduce bounded local multipliers and pair them with any required outputs. "
        "This lets one scalar witness the joint cost of a vector and a matrix.")
    return p


def discussion(d):
    p=head_proof.page("15    What the result can and cannot predict")
    p.h("15.1    One-way transmission has its own optimum")
    p.p("If only the teacher sends messages, recovering G already costs nt under generic heads. Take two "
        "teacher inputs producing the same transcript on a product box. For a single position let a denote "
        "their difference in the V unshifted teacher logits. Equal hidden gradients force the expected value "
        "of a under the student distribution to have zero derivative in h. It must be a constant c locally.")
    p.eq("∑ⱼ (aⱼ − c) exp(wⱼᵀh) = 0")
    p.p("Choose a line on which the student rows have distinct projections. Differentiating zero through "
        "V − 1 times gives an invertible Vandermonde matrix. Thus every a entry equals c and the relative "
        "differences vanish. Restrict to a slice on which the teacher head differences are injective. A "
        "continuous transcript must be injective on that nt-dimensional box, so antipodal coincidence [7] "
        "rules out a smaller one. This explains why a saving in Figure 1 requires student messages.")
    p.h("15.2    Synchronizing the next call")
    p.p("A single call begins with public weights. If every call uses the route through the teacher, the "
        "two parties can both recover the returned factor gradients in exact arithmetic. With shared initial "
        "optimizer state and a deterministic head-only update, both can apply the same update locally. "
        "Clipping across private backbone gradients would require sharing the clipping coefficient. "
        "Appendix J covers replicated gradients. Appendix L verifies the frozen result on four head pairs.")
    p.p("In finite precision the sender would have to decode the same rounded packet as the receiver and "
        "replicate its optimizer arithmetic. A stale or diverging copy changes the optimization problem. "
        "The repeated training in Section 14 tests one implementation. The single-call lower bound makes "
        "no claim about the best amortized cost with correlated inputs. Appendix C separates return traffic and proves a direct sum for external inputs that vary independently.")
    p.h("15.3    Scope and related work")
    p.p("DisaggKD and the Beam team describe separating teacher and student execution and moving teacher "
        "activations [1, 2]. We specify the outputs at the student, including the head derivatives, to make "
        "the alternative placement comparable. Polynomial and rational communication models [11] address "
        "different restrictions on messages. The argument here allows arbitrary continuous transcripts and "
        "uses the derivative structure of softmax KL. Appendices G and H separate cacheable forward statistics [23] from the extra messages required by a trainable head.")
    p.p("The joint open set assumption is material. Identical teacher rows give a fixed teacher distribution "
        "and can make communication zero. If the same public discrete prefix determines both states, either "
        "party with both networks could recompute hidden states. The bound also leaves open finite-error "
        "tradeoffs on natural input distributions, shared caches, communication hidden by a backbone pass and sparsity across positions.")
    return p


def references():
    p=head_proof.page("References")
    for i,(desc,url) in enumerate([
        ("R. Tu and Y. Dong. DisaggKD. 2026.","https://arxiv.org/abs/2610.17644"),
        ("Beam team. Full-vocab OPD for free! 2026. Implementation notes on full-vocabulary distillation.",
         "https://bamos.github.io/2026/12/16/full-vocab-opd/"),
        ("E. Hu et al. LoRA. Low-Rank Adaptation of Large Language Models. ICLR 2022.","https://arxiv.org/abs/2106.09685"),
        ("A. Yang et al. Qwen3 Technical Report. 2025.","https://arxiv.org/abs/2505.09388"),
        ("H. Abelson. Lower Bounds on Information Transfer in Distributed Computations. Journal of the ACM, 1980.",
         "https://doi.org/10.1145/322186.322200"),
        ("Z. Luo and J. Tsitsiklis. On the Communication Complexity of Solving a Polynomial Equation. SIAM Journal on Computing, 1991.",
         "https://www.mit.edu/~jnt/Papers/J035-91-luo-comm-polyn.pdf"),
        ("N. Strickland. The Borsuk–Ulam theorem. Lecture notes.","https://strickland1.org/courses/MAS61015/notes_html/S24.html"),
        ("A. Schrijver. Matroid intersection, chapter 41. Independent representatives.",
         "https://page.math.tu-berlin.de/~felsner/Lehre/SemMatS/Literatur/Schrijver-41%3AMatIntersection.pdf"),
        ("B. Mityagin. The Zero Set of a Real Analytic Function. 2015.","https://arxiv.org/abs/1512.07276"),
        ("K. Cobbe et al. Training Verifiers to Solve Math Word Problems. 2021.","https://arxiv.org/abs/2110.14168"),
        ("M. Blanc, P. Dwivedi, M. R. D. Hansen, N. Limaye and M. Mahajan. Tight Lower Bounds for Algebraic Communication and Applications.",
         "https://www.prateekdwivedi.in/papers/real_communication.pdf"),
        ("T. Wolff. Lectures in Harmonic Analysis. 2002. Nondegenerate oscillatory integrals, pages 50–51.",
         "https://alexiosevich.com/wolffnotes.pdf#page=50"),
        ("T. Pitassi. Communication Complexity and Applications. Randomized protocols and discrepancy.",
         "https://www.cs.toronto.edu/~toni/Courses/CommComplexity2022/Lectures/randomized-cc.pdf"),
        ("Yun Zhu Da Wang. Streaming On-Policy Distillation. Decoupling Three Clocks for Stage-Wise Supervision Consumption. 2026.",
         "https://arxiv.org/abs/2611.22298"),
        ("D. Hendrycks et al. Measuring Mathematical Problem Solving With the MATH Dataset. 2021.",
         "https://arxiv.org/abs/2103.03874"),
        ("R. Agarwal et al. On-Policy Distillation of Language Models. Learning from Self-Generated Mistakes.",
         "https://arxiv.org/abs/2306.13649"),
        ("Z. Liu et al. ARKD. Adaptive Reinforcement Learning-Guided Bidirectional KL Divergence Distillation for Text Generation.",
         "https://arxiv.org/abs/2606.29869"),
        ("A. Carbery, M. Christ and J. Wright. Multidimensional van der Corput and Sublevel Set Estimates. Lemma 1.2.",
         "https://math.berkeley.edu/~mchrist/Papers/ccw.pdf"),
        ("J. M. Ruiz. Basic Properties of Real Analytic and Semianalytic Germs. 1986. Lemma 7.2.",
         "https://www.numdam.org/article/PSMIR_1986___4_29_0.pdf#page=13"),
        ("J. Ax. On Schanuel’s conjectures. Annals of Mathematics, 1971. Differential theorem (SD).",
         "https://annals.math.princeton.edu/1971/93-2/p03"),
        ("G. Bell and A. Dranishnikov. Asymptotic Dimension. Theorem 3 on covering dimension.",
         "https://arxiv.org/pdf/math/0703766#page=4"),
        ("ChunkOPD. Efficient Strict On-Policy Distillation via Chunk-Wise Execution. Public submission abstract.",
         "https://acceptodds.com/papers/iclr2027-24418"),
        ("J. Chang. KL Cache Trick for Full-Vocab Distillation. 12 May 2026.","https://jonathanc.net/blog/kl-cache-trick")
    ],1):
        p.ref(f"[{i}]",desc,url)
    return p
