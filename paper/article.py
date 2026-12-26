"""English research draft, composed from audited local results and paired estimands."""
from .press import Page
from . import empirical,outcomes,conclusion,accumulation,caps,replication


def pages(d):
    return [intro(d),results(),project(d),empirical.setup(d),empirical.gradient(d),
            empirical.routing(d),empirical.horizons(d),outcomes.accuracy(d),outcomes.outside(d),
            conclusion.minimax(d),conclusion.positive(d),conclusion.service(d),
            conclusion.stratify(d),conclusion.deployment(d),conclusion.longmath(d),
            conclusion.stability(d),conclusion.scope(d),conclusion.references(),accumulation.appendix(d),
            caps.theory(d),caps.clocks(d),replication.quality(d),replication.timing(d)]


def intro(d):
    p=Page("Abstract")
    p.title("What Can a Shared Rollout Budget Preserve", "in On-Policy Distillation?")
    p.h("Abstract")
    x=d["hardware"]["compact_long"]
    a,b=[d["balance"]["tasks"][k]["contrasts"]["l2-vs-unit"]["reduction"] for k in ("gsm","math")]
    g,m=[d["route"][k] for k in ("gsm","math")]
    paired=d.get("repeat",{}).get("complete")
    transfer="These results separate the effects of cutoff choice, gradient estimation and downstream accuracy."
    if paired:
        u,v=[d["repeat"]["groups"][k]["comparisons"]["l2-vs-unitmean"] for k in ("gsm","math")]
        transfer=(f"At 100 updates, projected weights reduced late-position validation KL in "
             f"{u['tail_sign']['lower']} of 12 GSM8K and {v['tail_sign']['lower']} of 12 MATH runs against "
             "averaging at the same cutoffs. Early-position KL rose on both tasks. We found no clear "
             "accuracy gain in these matched comparisons.")
    p.p("In synchronous on-policy distillation, short responses can wait for the longest member of the batch. "
        "Truncation saves decoding time and changes which positions determine the gradient. We study the uniform "
        "token mean of the current, potentially unobserved batch. With a shared random horizon, we characterize "
        "when nonnegative weights can recover that mean in expectation while respecting a per-token cap. "
        "A linear-time recursion finds a horizon law that maximizes the expected number of observed positions "
        "for every vector of response lengths at fixed planned depth. We also construct a causal projection "
        "that reduces weight concentration. On two A800 GPUs, this projection reduced the relative mean squared "
        f"gradient error by {a:.1f}% on GSM8K and {b:.1f}% on a local MATH integer subset compared with the initial "
        f"weights for the same law. Against full generation, observed training throughput changed by "
        f"{g['observed']:+.1f}% and {m['observed']:+.1f}% respectively. "+transfer)
    p.h("1    Which quantity should a short rollout preserve?")
    p.p("A student samples its own answers and receives a distributional target from a teacher at each visited "
        "prefix [1]. A short answer that ends naturally can be observed in full. When another answer is cut "
        "short, the final number of supervised tokens in their shared batch remains unknown. Averaging the "
        "positions seen so far gives a larger coefficient to early positions each time the batch stops early. "
        "Correcting this effect is difficult because both the missing gradients and the denominator depend "
        "on tokens that have yet to be sampled.")
    p.p("Several approaches already shorten rollouts. Zhang et al. study partial generation [2]. STOPD "
        "uses per-response anchors and inverse-probability weighting with a lagged length estimate [3]. "
        "SH-OPD samples a shared power-law horizon and allows a preference for earlier positions [4]. "
        "DWC combines generation windows with candidate supervision [5]. Our question concerns a fixed "
        "full-vocabulary objective, conditional on this batch. Each realization must have unit weight and "
        "every position has a prescribed upper bound even when some answers end early.")
    p.h("Why condition on a complete batch?")
    p.p("Conditioning isolates the randomness introduced by stopping. It allows direct comparisons with the "
        "same full gradient and exposes an unavoidable cost. One update can be noisy even when the expectation "
        "is exact. We therefore integrate every stopping outcome on held-out optimizer states, time real draws "
        "on other states and evaluate independently evolving students in separate experiments.")
    if d.get("decoder_confirmation",{}).get("complete"):
        r,s=[d["decoder_confirmation"]["tasks"][k]["full"] for k in ("gsm","math")]
        p.p("We also accelerated full generation. Across 1,200 paired updates, generated tokens and all "
            f"tested optimizer states matched exactly. Throughput changed by {r['gain_pct']:+.2f}% on "
            f"GSM8K and {s['gain_pct']:+.2f}% on MATH integers against our initial FlashAttention decoder.")
    else:
        p.p(f"In an initial 300-update check, optimizing full generation increased throughput by "
            f"{x['gain_pct']:.2f}% with all tested training states unchanged.")
    return p


def results():
    p=Page("2    Feasibility and maximum coverage")
    p.h("Target and information")
    p.p("Fix the prompts, model parameters and student sampling randomness. Let L(i) be the length of "
        "response i through its first EOS or the common limit K. A batch contains N = Σ L(i) valid positions. "
        "For a position j, let g(j) be the derivative of the reverse KL from student to teacher at that "
        "fixed prefix. Our target G is the mean of g(j) over the N positions. We stop gradients through "
        "sampling, histories and weights. This target omits score terms for the distribution of histories.")
    p.p("Draw H in {1,…,K} before decoding. All responses use the same stop, independently of the latent "
        "batch. An estimator assigns nonnegative weights to observed positions, summing to one on every "
        "draw, each at most W/N. The rule sees only the prefix available at H. Conditional unbiasedness "
        "requires expected weight 1/N at every position. The estimator then recovers G in expectation for "
        "every fixed vector field. Let p(h) denote the probability of budget h.")
    p.h("Theorem 1. A suffix test is necessary and sufficient")
    p.p("Assume hW ≥ K on the support. For every integer r from 0 to K, impose the following inequality, "
        "with positive part denoted by max(0, x). These inequalities exactly characterize feasible laws.")
    p.eq("Σ p(h) min{1, (W/K) max(0, h − r)} ≥ (K − r)/K.")
    p.p("Proof. Take a batch in which every answer has length K. The left side is the maximum mass "
        "available to the suffix after r. Conversely, send p(h) units of flow through row h to columns "
        "j ≤ h with edge capacities p(h)W/K. Each column accepts 1/K. By max-flow min-cut, a cut with "
        "K − r columns on the sink side is cheapest when those columns form the last K − r positions. "
        "It then costs r/K plus the left side. Feasibility follows by normalizing each positive flow row.")
    p.p("For arbitrary lengths, let P(j) be the uniform measure on all observed tokens through round j. "
        "Replace column j by B(j) = jP(j) − (j − 1)P(j − 1), taking the second term as zero for j = 1. "
        "The number of observed tokens per elapsed round is nonincreasing, so each B(j) is nonnegative "
        "with mass one. These measures sum to KP(K). The same row mixtures are causal, meet the pointwise "
        "cap and average to the full-batch mean. This proves sufficiency without knowing N at the stop.")
    p.h("Theorem 2. One law maximizes coverage for every length vector")
    p.p("For clarity take integer d = K/W and a feasible planned mean μ. Set T(r) = 0 at and beyond K. "
        "Compute the remaining entries from right to left. Recover p(h) as the second difference "
        "T(h − 1) − 2T(h) + T(h + 1).")
    p.eq("T(r) = max{0, μ − r, (K − r)/W + T(r + d)}.")
    p.p("For any feasible law, the expected excess E max(0, H − r) dominates T(r) by Theorem 1 and "
        "induction. The recursion preserves discrete convexity and monotonicity by iteration from "
        "max(0, μ − r). Feasibility forces T(r) = μ − r through d. Thus the differences yield a valid "
        "law satisfying the suffix test. Each answer contributes μ − T(L(i)) expected positions, the "
        "largest possible for every length simultaneously. Supplement §16 handles noninteger d and bias.")
    return p


def project(d):
    p=Page("3    From an optimal law to an online gradient")
    p.h("Four possible budgets without fitting")
    p.p("Use K = 256 and W = 4. Match the planned mean of a four-block power-law schedule with block "
        "survival probabilities 1, 1/√2, 1/√3 and 1/2. The mean is 178.205251 rounds. The recursion "
        "retains probability 1/4 at each of 192 and 256, merging the two earlier atoms near 132. "
        "Write a and b for the probabilities at 132 and 133. Let P₀ through P₃ denote uniform measures "
        "over the observed positions at the four respective cutoffs.")
    p.table("construction","Table 1. An explicit unbiased rule for shared decoding budgets.",
        ["Stop","Probability","Coverage weights","Projected weights"],
        [["132","0.294749","P₀","P₀"],["133","0.205251","P₁","(P₁ − aP₀)/(1 − a)"],
         ["192","0.250000","3P₂ − 4aP₀ − 4bP₁","z"],
         ["256","0.250000","4P₃ − 3P₂","4P₃ − 4A − z"]],
        "Probabilities are rounded for display. Exactly b = μ − 178 and a = 1/2 − b. A is the sum of the "
        "first two projected rows multiplied by their probabilities. z is defined below.")
    p.p("Averaging either column with these probabilities gives P₃. The signs in the formulas cancel "
        "after expansion to token coefficients. For example, the number of positions by round 192 is "
        "at least three quarters of the final count. The last coverage row is therefore nonnegative. "
        "If a batch has already ended, all later prefix measures simply repeat the final one.")
    p.h("A causal minimum for the last two rows")
    p.p("Use D = N E‖w‖² − 1 to measure concentration of the coefficient vector w. Under independent "
        "token gradients with common covariance, D is proportional to the added mean squared error on "
        "that batch. Correlated gradients need separate tests. At the third stop let n be the visible "
        "count. An upper bound U on N is n plus 64 times the number of responses reaching 192. A response "
        "ending exactly at 192 counts toward the upper bound so the same value can be reconstructed later.")
    p.eq("z(i) = min{4/U − 4A(i), max{0, λ − 2A(i)}}    with    Σ z(i) = 1.")
    p.p("The final row is forced by conservation. To keep it nonnegative even for N = U, z must obey "
        "the displayed upper limits. Substitution into the sum of squared weights gives a positive "
        "multiple of ‖z + 2A‖² plus constants. All terms involving the unknown N are constant on the "
        "unit simplex. Thus the same capped projection [8] minimizes D for every possible continuation, "
        "given the first two rows. An explicit feasible choice is 3P₂ − 4A. Three distinct coordinate "
        "groups suffice for the projection. Supplement §17 proves that D never exceeds its value for "
        "the coverage weights.")
    p.h("Why complete coverage can have a high variance cost")
    p.p("On a full-length batch, give the last 64 positions of every response value one and all other "
        "positions value zero. Only the longest branch can see a one. It has probability 1/4 and must "
        "return one under any admissible rule. The estimate has the full population variance. Maximum "
        "coverage cannot imply a strict reduction in worst-direction variance. Section 10 studies a "
        "complementary limit on coefficient concentration. Section 11 gives a strict variance bound "
        "by requiring a positive weight on every observed position.")
    return p
