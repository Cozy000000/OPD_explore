"""Results sections of the research draft. All numerical effects come from complete groups."""
from .press import Page
from . import gen_fig6,gen_fig7,gen_fig8,gen_fig9,gen_fig10,gen_fig11

NAMES={"gsm":"GSM8K","math":"MATH integers","code":"MBPP+",
       "large_teacher":"14B teacher","large_student":"4B student"}


def interval(v,scale=1.,digits=2):
    return "["+", ".join(f"{x*scale:+.{digits}f}" for x in v)+"]"


def setup(d):
    p=Page("4    A faster reference with identical trajectories")
    p.p("Each synchronous data parallel run used two 80 GB A800 GPUs. Each rank holds the frozen "
        "Qwen3-8B teacher and a Qwen3-0.6B student [9]. We train only rank-8 query and value adapters "
        "with scaling factor two [10], using fused AdamW at a fixed learning rate of 0.00001. The output "
        "head and tied embeddings stay fixed. The student uses FP32 residuals. Each of 32 prompts per "
        "update receives a new full-softmax sample at temperature one. We use all 151,936 vocabulary "
        "entries at every supervised position and pack the training sequences.")
    p.p("A local GSM8K file supplies 1,191 questions for training and 128 for validation. A separate file "
        "supplies 1,319 test questions [11]. We also partition local MATH training questions with integer "
        "answers into 3,386 for training, 128 for validation and 1,024 for testing [12]. These are local "
        "splits. The MATH results cannot be compared directly to official benchmark scores.")
    if d.get("decoder_confirmation",{}).get("complete"):
        p.figure(gen_fig11,"Figure 1. Direct throughput gains over six 100-step trajectories per task. "
            "Original and Fast use full generation on the same FlashAttention backend [14]. Short adds "
            "four-stop projection to Fast. Only Original advances the model. Small marks are seed gains, "
            "large marks pooled gains. Whiskers resample whole paired seeds at 95%. The dashed line marks 5%.")
    else:
        p.figure(gen_fig7,"Figure 1. Throughput gains for cumulative full-generation changes on the same "
            "FlashAttention backend [14]. Six seeds and six matched states per seed per task.")
    p.h("Control numerical drift before timing")
    p.p("We overlapped low-rank and base projections, reduced cache reads from finished rows, fused token "
        "bookkeeping and preserved the low-rank product’s summation order. Each matched step checks sampled "
        "token IDs, reverse KL, trainable gradients, parameters and optimizer moments. A merged projection "
        "failed the numerical screen and was excluded. The optimized decoder is a same-backend control. "
        "No conclusion about external serving stacks follows from these measurements.")
    h=d["hardware"]["compact_long"]
    p.p(f"The first version raised GSM8K throughput by {h['gain_pct']:.2f}% over 300 matched updates. "
        "We used this version in the main 0.6B horizon comparisons. A later search also replaced the "
        "embedding lookup, attention output projection, language model head and categorical selection. "
        "We kept the original reduction order and random stream. Two additional fixed weight layouts "
        "and graph buffers increased resident allocations by about 409–423 MiB per device.")
    if d.get("decoder_confirmation",{}).get("complete"):
        r,s=[d["decoder_confirmation"]["tasks"][k] for k in ("gsm","math")]
        p.p("We then tested the final version at new starting states (Figure 1). All six orders of the "
            "three methods occurred once per step index. Every full update matched. Adding projection "
            f"changed throughput by {r['short']['gain_pct']:+.2f}% on GSM8K and {s['short']['gain_pct']:+.2f}% "
            "on MATH. The shortened arm was rolled back after measuring its gradient.")
    return p


def horizons(d):
    p=Page("7    Changing the training horizon within each task")
    p.p("The previous comparison changes the task at a fixed limit of 256. We next varied the limit on "
        "the same prompts and the same realization of the student policy. This test was designed after "
        "the earlier workload differences appeared. A separate protocol fixed the comparisons before "
        "the new duration runs. It tests the effect of the limit on step-level speed.")
    p.h("Six matched updates at one starting state")
    p.p("We allocated one decoder cache with capacity for 1,024 response positions. Keeping that cache "
        "shape fixed prevents an attention shape change from changing the sampled answers across limits. "
        "At each of 72 starting states per task we ran full generation and the projected estimator at "
        "256, 512 and 1,024 positions. We checked that all trajectories were prefixes of the longest "
        "one, with matching EOS decisions on the observed positions. We kept only the full 256-position "
        "update to advance to the next state.")
    p.p("We applied Theorem 2 separately at each limit, matching the same fraction of planned depth "
        "and retaining the fourfold cap. The six branches rotate through a balanced sequence. Within "
        "each of 12 new seeds we assigned one uniform draw from each of six equal strata to the six "
        "states in random order. All three limits share each draw. Uncertainty estimates resample "
        "whole seeds to preserve this stratification.")
    rows=[]
    tests=[]
    for k,x in d["rescale"].items():
        for n,b in x["groups"].items():
            rows.append([NAMES[k],f"{int(n):,}",f"{b['at_limit']*100:.1f}",
                         f"{b['full_tps']:,.0f}",f"{b['candidate_tps']:,.0f}",f"{b['gain']:+.2f}",
                         interval(b["ci95"]),f"{b['positive_gain']:+.2f}"])
        y=x["change"]
        tests.append([NAMES[k],f"{y['gain_change']:+.2f}",interval(y["ci95"]),
                      f"{y['sign']['higher']}/12",f"{y['sign']['holm']:.5f}"])
    p.table("horizons","Table 4. Throughput relative to full generation at each limit.",
        ["Workload","Limit","At limit %","Full","Projected","Gain %","95% interval","Positive %"],rows,
        "At limit includes responses ending exactly at the cap. Throughput counts observed positions "
        "per training second. The final column counts only positions with strictly positive coefficients "
        "in the candidate. All comparisons use a shared cache capacity.")
    p.table("changes","Table 5. Change in throughput gain when moving from 256 to 1,024.",
        ["Workload","Change, pp","95% interval, pp","Higher gain","Holm p"],tests,
        "Percentage-point changes are differences of aggregate throughput gains. Two-sided sign tests "
        "use the 12 within-seed changes, drop ties and adjust across tasks.")
    p.p("Changing the limit changes the full target. For example, stopping at 256 can retain most of one "
        "answer and only the beginning of another. Each estimate uses a full comparison at its own limit. "
        "Section 15 tests independent training at the longer limit on the integer subset.")
    return p


def gradient(d):
    p=Page("5    Matched cutoffs separate speed and estimation")
    p.figure(gen_fig6,"Figure 2. Expected coverage and measured training speed on GSM8K. Panel (a) compares "
        "analytic coverage with a shared power law at the same 178.205 planned rounds. Panel (b) compares "
        "actual supervised tokens per second with full generation. The dashed line marks 5%. Intervals "
        "resample eight seeds and eight matched steps per seed. Adjacent caps use 178 or 179 rounds.")
    s=d["paired"]["pairs_unit"]["unit"]
    c=d["direct"]["pairs_unit"]
    p.p(f"Coverage weights increased throughput by {s['gain_pct']:.2f}% against full generation and "
        f"{c['unit-vs-power']['gain_pct']:.2f}% against the matched-mean power law. The gain against direct "
        f"averaging at the same cutoffs was {c['unit-vs-unitmean']['gain_pct']:+.2f}%. Against the biased "
        f"adjacent cutoffs it was {c['unit-vs-adjacent']['gain_pct']:+.2f}%. Most of the time difference "
        "comes from stopping. Weights primarily affect the gradient estimate.")
    rows=[]
    for k in ("gsm","math"):
        task=d["balance"]["tasks"][k]
        m=task["summary"]
        r=task["contrasts"]["l2-vs-unit"]
        rows.append([NAMES[k],*[f"{m[u]['mse']:.4f}" for u in ("power","unitmean","unit","l2")],
                     f"{r['reduction']:.2f}%",interval(r["ci95"])])
    p.table("gradients","Table 2. Relative LoRA gradient MSE with full integration over stopping draws.",
        ["Workload","Power law","Plain","Coverage","Projected","Reduction","95% interval"],rows,
        "Plain averages all observed tokens. Reduction compares projected with coverage weights on the "
        "same cutoffs. Each workload uses eight new seeds and three states per seed at updates 0, 4 and 16. "
        "The paired intervals resample seeds and states. Reductions and intervals use percent.")
    p.h("An exact conditional mean can coexist with large sampled error")
    q=d["balance"]["tasks"]
    r=max(x["summary"]["l2"]["mean_lora"]["max_rel"] for x in q.values())
    a,b=[d["cross_speed"][k]["all"]["l2"] for k in ("gsm","math")]
    p.p("For each latent batch we computed the probability-weighted squared distance from the complete "
        "LoRA gradient divided by its squared norm, then averaged over batches. We also compared the "
        "conditional mean with independent full autograd. The largest relative mean error for the "
        f"projected rule was {r*100:.3f}% in finite precision. In separate sampled timing trials the mean "
        f"single-update relative errors were {100*a['gradient_rel_mean']:.1f}% on GSM8K and "
        f"{100*b['gradient_rel_mean']:.1f}% on MATH integers. Thus the randomized estimator fails a "
        "per-update 1% error requirement.")
    p.p("Direct averaging had lower MSE than either correction in both tasks. Its systematic preference "
        "for early positions is compatible with lower total error. On MATH, the projected rule also "
        "failed to beat the power law on this metric. The trace objective has no universal guarantee "
        "for the correlated gradients of a transformer.")
    return p


def routing(d):
    p=Page("6    When is shorter generation faster?")
    p.p("We count every observed response token passed to the full-vocabulary loss, including any assigned "
        "zero coefficient. Throughput is the ratio of total positions to elapsed update time on the slower "
        "rank. Updates include generation, both backbones, loss, backward, gradient synchronization and "
        "optimization. Compilation, loading, logging and evaluation are excluded. On matched states, "
        "only the full update advances the model. A crossover can occur even if every step takes less time.")
    p.figure(gen_fig9,"Figure 3. Prior throughput estimates and independent measured changes for the projected "
        "rule. All candidates were run, including those rejected by the 5% threshold. Each workload uses "
        "eight seeds and six paired states per seed. Whiskers are paired 95% intervals. In panel (b) the "
        "time reduction must exceed the loss of observed positions for a throughput gain.")
    table=[]
    for k,x in d["route"].items():
        arm=d["cross_speed"][k]["all"]["l2"]
        table.append([NAMES[k],f"{arm['base_tps']:,.0f}",f"{arm['candidate_tps']:,.0f}",
                      f"{x['observed']:+.2f}",interval(x["observed_ci"]),
                      "Short" if x["candidate"] else "Full",f"{x['selected_with_pilot']:+.2f}"])
    p.table("transfer","Table 3. Supervised tokens per second and selection from prior full updates.",
        ["Workload","Full","Short","Gain %","95% interval","Choice","Incl. pilot %"],table,
        "The last column adds 12 full pilot steps to both the selected arm and its reference. Both model "
        "variants use GSM8K. The 4B student uses its original decoder. MBPP+ [13] is a timing task only.")
    p.h("A simple screening rule")
    p.p("After the first equal-time runs, we fixed a rule using three separate pilot seeds per workload. "
        "Let A denote the full step time, D the rollout time and R the longest response length rounded up "
        "to a multiple of eight. For horizon h, estimate time as A − D max(0, 1 − h/R). Count visible "
        "tokens from the pilot lengths. Sum expected positions and time across pilot steps before dividing. "
        "Choose the projected rule if the predicted throughput gain reaches 5%.")
    matched=sum(r["candidate"]==r["passes_gate"] for r in d["route"].values())
    p.p(f"The choice agreed with the subsequent 5% lower-bound test on {matched} of five workloads. "
        "This small prospective comparison uses full-advanced states. The rule ignores prompt costs, "
        "changes in active batch size and future policy drift. A long independent deployment could behave "
        "differently.")
    return p
