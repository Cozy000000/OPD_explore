"""The four-budget impossibility result, limitations, artifacts and references."""
from .press import Page


def minimax(d):
    p=Page("10    No allocation minimizes concentration on every batch")
    p.p("Could earlier weights improve the two-row projection? We answer this for the four probabilities "
        "in Table 1. The rule sees each length capped at the current horizon, so an EOS occurring at the "
        "horizon counts as reaching it. The unit-sum, fourfold cap and conservation requirements hold for "
        "all lengths. Let V be the smallest expected squared weight norm on one path among all rules "
        "feasible for every path. V may use a different minimizing rule for each path.")
    p.h("Theorem 3. Exact minimax regret for four shared horizons")
    p.p("Write x and y for the numbers of positions visible at 132 and 133, respectively. Set "
        "δ = 1/x − 1/y and d = P₁ − P₀. For δ positive, normalize excess expected squared norm over V by "
        "δ. We minimize the largest normalized excess across all paths. Use P₀ at the first stop, "
        "P₁ + θd at the second, the capped projection at the third, and the residual at the fourth. Define")
    p.eq("L = a/(1 − a),    R = 4a/(1 + 4b),    c = b(1 + 2b),    e = b(1 + 4b).")
    p.p("For every θ between L and R the worst normalized excess is the maximum of the two quantities "
        "below. Equalizing them attains the smallest possible maximum over all admissible online rules.")
    p.eq("c (θ − L)²,      e (R − θ)².          θ* = (√c L + √e R) / (√c + √e).")
    p.h("Proof sketch")
    p.p("For a fixed path, average within the groups first observed at each stop. This only lowers the "
        "quadratic loss. The first group is forced to have uniform weights at 132. There is just one "
        "free parameter θ for the next row. At 192, write A for the first two probability-weighted rows "
        "summed together, and v = z + 2A. The final row is determined by conservation. After removing "
        "terms constant on the path, the optimization reduces to")
    p.eq("F(θ) = b ‖P₁ + θd‖² + 2 ‖A‖² + min ½ ‖v‖²,")
    p.eq("Σ v(i) = 2,       2A(i) ≤ v(i) ≤ 4/U − 2A(i).")
    p.p("On this interval the lower bounds leave the equal allocation feasible from below. Write v₀ and "
        "v₁ for the projected values in the first two groups. Their difference v₁ − v₀ is between zero "
        "and 2(a − bθ)/x. Differentiating the capped projection gives the following bounds, including "
        "the common one-sided values where active constraints switch.")
    p.eq("2δ e (θ − R) ≤ F′(θ) ≤ 2δ c (θ − L).")
    p.p("Convexity puts the minimizing parameter inside the interval. Integration from that parameter "
        "bounds the regret. When every answer ends at 134, the upper derivative bound is tight. If all "
        "answers reach 256, the lower bound is tight because the final row must use all its mass on "
        "the last 64 positions. The paths agree through 133, forcing a common earlier choice. Their two "
        "quadratic lower bounds give the matching impossibility result. Supplement §18 includes the "
        "full proof for a larger family of four-stop laws.")
    q=d["trace_regret"]
    p.p(f"The equalizing value is {q['families'][0]['equalized']:.6f}. We checked {q['paths']:,} length "
        f"cases by active-set quadratic programming. Its excess D is bounded by {q['max_d_gap']:.2e}. "
        "This gain is small. The model runs retain the original projected rule at θ = L.")
    return p


def service(d):
    p=Page("12    Testing the horizon rules with vLLM")
    v=d["service"]
    version=v["spec"]["vllm"]
    p.p("Shared horizon policies do not depend on the particular decoder implementation. Their time "
        "savings can depend on it. A runtime can stop evaluating a finished request and change decode "
        "batch sizes. We therefore used a second engine to generate the student’s responses while "
        "keeping the packed training computation and optimizer fixed.")
    p.h("An external rollout process on each GPU")
    p.p(f"Each data parallel rank ran one local vLLM {version['vllm']} [15] process under PyTorch "
        f"{version['torch']}. The training process exported its current query and value adapters in "
        "BF16 before every generation. A new adapter identifier forced a refresh through the LoRA "
        "interface. We included serialization, local IPC, loading and generation in wall time. Requests "
        "used temperature one and no probability truncation, with a separate random seed for each "
        "response. We supplied tokenized prompts and disabled prefix caching. Each rank completed "
        "16 responses before continuing to training. No new prompts entered the batch.")
    p.p("At startup we verified that a deliberate perturbation to the adapter changed the generated "
        "output. Restoring the adapter had to reproduce the original prefix. During paired runs we "
        "compared file hashes across all three vLLM calls and both ranks at each state. Within each "
        "engine, we checked every short response against its full counterpart through the cutoff, "
        "including all EOS events.")
    count=sum(x["arms"]["vllm-"+m]["divergences"] for x in v["tasks"].values()
              for m in ("l2","positive"))
    p.p(f"A strict check failed in the first vLLM trial. A repeat of that state diverged at token 98, "
        f"before either cutoff. We restarted both panels with identical settings and logged every "
        f"disagreement. In {count:,} of 9,216 vLLM response comparisons the prefix, length or EOS "
        "differed. We retained every state. External timings compare common starts without assuming "
        "identical generated histories.")
    p.h("Comparison within each engine")
    rows=[]
    for k,name in (("gsm","GSM8K"),("math","MATH integers")):
        x=v["tasks"][k]
        for e,label in (("vllm","vLLM"),("compact","Local")):
            q=x["arms"][e+"-l2"]["rate"]
            r=x["arms"][e+"-positive"]["rate"]
            w=x["sign"]
            ci="["+", ".join(f"{z:+.2f}" for z in q["ci95_pct"])+"]"
            rows.append([name,label,f"{q['base_tps']:,.0f}",f"{q['gain_pct']:+.2f}",ci,
                         f"{r['gain_pct']:+.2f}",f"{w['holm']:.5f}" if e=="vllm" else "—"])
    p.table("engine","Table 10. Throughput effects of shared horizons with live LoRA updates.",
        ["Task","Engine","Full","Project %","95% interval","Floor %","Holm p"],rows,
        "Full gives observed tokens per second. Project compares four-stop projection with the same "
        "engine’s full generation. Floor reports the six-stop alternative. Intervals resample 12 paired "
        "seed clusters. Two-sided sign tests compare projection with full generation within vLLM, "
        "adjusting for the two tasks.")
    p.p("The design rotates six methods through each of six states per seed. All arms start with "
        "identical prompts, optimizer state and adapters. The full vLLM update alone advances the "
        "student. We stratify the cutoff draws as in Section 7. This comparison measures variation "
        "across rollout engines on the same starting states. Each engine uses its own arithmetic and "
        "sampling stream. Their generated lengths and resulting training loads can differ.")
    vals=[v["tasks"][k]["arms"]["vllm-full"] for k in ("gsm","math")]
    p.p(f"Mean adapter export took {vals[0]['export_ms']:.1f} ms on GSM8K and "
        f"{vals[1]['export_ms']:.1f} ms on MATH integers. Mean vLLM generation calls, including "
        f"adapter loading, took {vals[0]['generate_ms']:.1f} and {vals[1]['generate_ms']:.1f} ms. "
        "Both statistics average the slower rank for each stage. Weight sharing through GPU memory "
        "or admitting requests continuously could change these effects.")
    return p


def positive(d):
    p=Page("11    Giving every observed token positive weight")
    p.p("Visible positions can have zero weight under the rule in Table 1. Suppose each observed "
        "position must instead receive at least ρ times the uniform weight on the observed prefix. "
        "Let V be the mean squared distance of the complete batch’s position gradients from G.")
    p.h("Theorem 4. Positive weights limit variance for nested prefixes")
    p.p("Any conditionally unbiased, normalized rule with this floor has mean squared error at most "
        "(1 − ρ)V. For a pair of positions i and j, suppose j becomes visible later. Whenever its "
        "weight is positive, the weight of i is at least ρ/N. The expected product w(i)w(j) is thus at "
        "least ρ/N². Subtracting the expected variance within a sampled row from V gives the result.")
    p.eq("E‖Ĝ − G‖² = V − ½ Σᵢⱼ E[w(i)w(j)] ‖g(i) − g(j)‖² ≤ (1 − ρ)V.")
    p.h("Theorem 5. Maximum coverage with lower and upper bounds")
    p.p("For a fixed feasible mean and a shared horizon independent of lengths, one law still maximizes "
        "expected coverage for every length vector. To construct it, take full-length answers. Each "
        "row h starts with mass ρ/h at each observed round. Fill the newest rounds first up to W/K "
        "until the row sums to one. Denote the result by Q(h,j). The maximum mass a row can put "
        "after round r, for h > r, is the smaller of (h − r)W/K and 1 − ρr/h.")
    p.p("Starting at K, solve for enough probability x(j) at each round j above the first possible "
        "stop to bring its column to 1/K. This quantity is nonnegative because longer rows are "
        "nondecreasing on their visible rounds.")
    p.eq("x(j) Q(j,j) = 1/K − Σ x(h) Q(h,j)    summed over h > j.")
    p.p("For each feasible minimum stop m, retain x(h) above m and pool the remaining probability "
        "at m. Average the first m columns within each row. This preserves both bounds and makes "
        "all columns uniform. Mix adjacent choices of m to match the desired mean. Concavity of "
        "the maximum suffix mass in h above r gives the same backward lower-bound argument as "
        "Theorem 2. Each row has at most two internal jumps before pooling, giving linear planning "
        "time. Supplement §19 proves the claims and handles variable lengths.")
    rows=[]
    for k,name in (("gsm","GSM8K"),("math","MATH integers")):
        b=d["positive"]["branch"][k]
        x=d["positive"]["speed"][k]["positive"]["rate"]
        a=b["methods"]
        rows.append([name,f"{a['l2']['mse']:.4f}",f"{a['positive']['mse']:.4f}",
                     f"{b['reduction']:+.2f}",f"{b['sign']['lower']}/12",f"{b['sign']['holm']:.5f}",
                     f"{x['gain_pct']:+.2f}"])
    p.table("positive","Table 9. Requiring at least 4/17 of the uniform weight on each visible token.",
        ["Task","Projected","With floor","Drop %","Lower","Holm p","Speed %"],rows,
        "Relative LoRA MSE uses 12 new seeds and three matched states per seed per task. Drop and lower "
        "compare the six-stop rule with four-stop projection. Sign tests average within seeds and adjust "
        "across tasks. Speed compares the six-stop rule with full generation on 72 separate paired states.")
    p.p("The six stops are 112, 113, 151, 152, 204 and 256. An indicator of the last 52 rounds on "
        "a full-length batch attains the bound 13/17. The table uses the squared norm of G as its "
        "denominator, so the variance bound does not order its MSEs.")
    if d.get("floor_fit",{}).get("complete"):
        a,b=[d["floor_fit"]["groups"][k]["comparisons"]["posmean"] for k in ("gsm","math")]
        p.p("A follow-up designed after the four-stop repeat began reused its training seeds for 48 "
            "additional 100-step runs. Against averaging at the same six stops, the change in validation "
            f"KL at positions 161–256 was {a['tail_kl']['delta']:+.5f} on GSM8K and "
            f"{b['tail_kl']['delta']:+.5f} on MATH integers (Holm p = {a['sign']['holm']:.5f} and "
            f"{b['sign']['holm']:.5f}). Accuracy changed by {100*a['accuracy']['delta']:+.2f} and "
            f"{100*b['accuracy']['delta']:+.2f} percentage points respectively.")
    return p


def stratify(d):
    p=Page("13    Stratifying the budget during gradient accumulation")
    c=d["accumulation"]["cost"]
    p.p("Consider a trainer that accumulates m microbatches before an optimizer step. Each microbatch "
        "forms its own full token mean. We average these m gradients equally. Pooling tokens across "
        "microbatches would weight longer responses differently. While holding parameters fixed, draw "
        "one independent uniform variate in each of m equal intervals of [0, 1). Randomly permute these "
        "draws and assign one to each microbatch. The distribution of each horizon is unchanged.")
    p.p("With four microbatches and Table 1, the four strata give 132, either 132 or 133, 192 and 256. "
        f"The planned total has mean {c['total']:.3f} and standard deviation {c['stratified_sd']:.3f}, "
        f"down from {c['iid_sd']:.2f} under independent draws. This is the smallest possible variance "
        "of an integer total at this mean since only the two nearest integers are used. Actual EOS "
        "lengths still vary.")
    p.h("A gain in expectation can hide a loss on a fixed group")
    p.p("Let I and S denote mean squared error under independent and stratified horizons, conditional "
        "on the complete histories. For microbatch i let a(i,s) be the mean error within stratum s "
        "minus the mean error over all strata. With the expectation below uniform over s,")
    p.eq("m² (m − 1) (I − S) = E ‖Σᵢ a(i,s)‖² − Σᵢ E ‖a(i,s)‖².")
    p.p("Each pair receives distinct strata. The expected inner product of its centered errors is "
        "therefore the negative of the same-stratum inner product divided by m − 1. Summing gives "
        "the identity. For independent identically distributed microbatches, averaging over their "
        "randomness makes the right-hand side nonnegative. For a fixed group, S can be as large as "
        "mI/(m − 1). A signal confined to the last 64 rounds, with opposite signs in two pairs of "
        "full-length microbatches, attains 4I/3. Supplement §20 gives the proof.")
    rows=[]
    for k,name in (("gsm","GSM8K"),("math","MATH integers")):
        for key,label in (("initial","Initial"),("trained","Step 100")):
            stats=d["accumulation"]["tasks"][k]["stages"][key]
            x=stats["l2"]
            ci="["+", ".join(f"{z:+.1f}" for z in x["ci95"])+"]"
            rows.append([name,label,f"{x['iid']:.4f}",f"{x['stratified']:.4f}",f"{x['reduction']:+.2f}",
                          ci,f"{x['lower']}/12"])
    p.table("strata","Table 11. Stratified horizon draws with four-stop projection.",
        ["Task","Student","Independent","Stratified","Drop %","95% interval","Lower"],rows,
        "Summed conditional MSE divided by summed squared reference norms. Intervals resample 12 groups "
        "of four independent microbatches per state. Lower counts groups where stratification reduced error.")
    p.p("We fixed the first full-training seed in Section 8 per task at initialization and after 100 "
        "updates. We generated all four outcomes of each of 192 microbatches and integrated the joint "
        "probabilities against the Gram matrices of LoRA gradient errors. This exploratory test measures "
        "gradient noise at fixed model states. Appendix A tests step time and quality during training.")
    return p


def deployment(d):
    p=Page("14    Spending the saved time on full updates")
    p.p("Equal-step checks can establish agreement on a realized path. A faster decoder may finish "
        "more updates under a fixed time limit. To measure this effect, we started 48 additional "
        "training runs with the original or final decoder and kept the 256-token horizon. This "
        "experiment uses no random stopping or reweighting.")
    p.h("Separate processes and matched training streams")
    p.p("For each task we used 12 new paired seeds. Each arm ran in fresh processes with one active "
        "decoder per GPU. We alternated which arm ran first and matched initial weights, prompts "
        "and noise streams. Each run kept the last full update within 300 seconds of summed training "
        "time. We logged and discarded the first update over budget. As in the early panels, loading, "
        "graph setup, warmup, verification, storage and validation are excluded.")
    tasks=d["deployment"]["tasks"]
    perf=[]
    quality=[]
    def bounds(x,scale=1):
        return "["+", ".join(f"{z*scale:+.2f}" for z in x)+"]"
    for k,name in (("gsm","GSM8K"),("math","MATH integers")):
        x=tasks[k]
        a,b=[x["means"][j] for j in ("flash","ordered")]
        q=x["speed"]
        perf.append([name,f"{a['steps']:.1f}",f"{b['steps']:.1f}",f"{q['gain_pct']:+.2f}",
            bounds(q["ci95_pct"]),f"{x['common']:,}",f"{x['common_peak_mib']['delta']:+.1f}"])
        quality.append([name,f"{x['fixed_kl']['delta']:+.5f}",f"{x['sign']['lower']}/12",
            f"{x['sign']['holm']:.5f}",f"{100*a['accuracy']:.2f}",f"{100*b['accuracy']:.2f}",
            f"{x['accuracy']['delta']*100:+.2f}",bounds(x["accuracy"]["ci95"],100)])
    p.table("separate","Table 12. Independent runs on a 300-second training budget.",
        ["Task","Old steps","New steps","Gain %","95% interval","Matched","Δ MiB"],perf,
        "Mean completed steps and pooled token throughput gain. The interval resamples seed pairs. "
        "Matched counts common updates across all pairs. Δ MiB is the mean change in peak allocated "
        "device memory over those common updates, taking the higher GPU peak in each run.")
    p.p("At every shared update we matched the generated token records, KL, adapter gradients and "
        "weights, AdamW step and both moments. Only the additional updates can change the final "
        "parameters within each matched pair.")
    p.h("Accuracy and validation loss after the last retained update")
    p.table("separate_quality","Table 13. Quality differences after equal training time.",
        ["Task","Δ KL","Lower","Holm p","Old %","New %","Δ pp","95% interval"],quality,
        "Fixed validation reverse KL is the primary quality measure. Lower counts pairs favoring the "
        "new decoder. Paired two-sided sign tests adjust over the two tasks. Accuracy at 256 tokens "
        "for GSM8K and 512 for the integer holdout uses paired seed and item resampling.")
    u,v=tasks["gsm"],tasks["math"]
    p.p(f"The final decoder completed more updates in {u['more_steps']}/12 GSM8K pairs and "
        f"{v['more_steps']}/12 MATH pairs. The reference-answer NLL differences were "
        f"{u['answer_nll']['delta']:+.5f} and {v['answer_nll']['delta']:+.5f}. "
        "Both arms use the same previously evaluated question sets. These estimates describe "
        "the effect of additional training with this optimizer, task mix and time limit.")
    return p


def longmath(d):
    p=Page("15    Training on longer mathematical responses")
    x=d["longmath"]
    p.p("The same-prefix intervention in Section 7 identified the 1,024-token integer task as a "
        "promising setting for shorter rollouts. We selected it after seeing that speed result. "
        "We then set two comparisons before training 36 additional students. This follow-up "
        "uses new training seeds and the same local integer holdout.")
    p.h("One endpoint at equal steps and another at equal training time")
    p.p("For each of 12 seeds we ran all three methods with the first optimized decoder. We used "
        "each execution order twice. The first four full updates share gradients and optimizer "
        "states. The two random-horizon arms then share cutoff draws at corresponding steps. "
        "The students continue independently. Their sampled responses may diverge. The full and "
        "shortened training runs use an equal time budget of 450 seconds including the common start.")
    q=[]
    for k,name in [("full","Full"),("unitmean","Average"),("l2","Projected")]:
        z=x["methods"][k]
        r=z["speed"]
        q.append([name,f"{z['steps']:.1f}",f"{r['candidate_tps']:,.0f}",f"{r['gain_pct']:+.2f}",
              f"{z['step60_tail']:.5f}",f"{z['fixed_kl']:.5f}",f"{100*z['accuracy']:.2f}"])
    p.table("longmath","Table 14. A training and evaluation limit of 1,024 tokens on MATH integers.",
       ["Method","Steps","Tokens/s","Gain %","Late at 60","Final KL","Score %"],q,
       "Steps are mean retained updates. Throughput pools measured positions and time. Late KL uses "
       "positions 641 to 1,024 on fixed initial responses. Final KL includes all fixed positions. "
       "Score is boxed integer accuracy on the held-out questions.")
    def ci(x,s=1,digits=2):
        return "["+", ".join(f"{s*z:+.{digits}f}" for z in x)+"]"
    t=[]
    for key,label in [("matched","Late, step 60"),("elapsed","All, 450 s")]:
        a=x["tests"][key]
        t.append([label,a["contrast"].split("-")[-1].replace("unitmean","average"),
                  f"{a['delta']:+.5f}",ci(a["ci95"],1,5),f"{a['lower']}/12",f"{a['holm']:.5f}"])
    p.table("longmath_effect","Table 15. Paired differences in fixed validation KL.",
       ["Endpoint","Reference","Δ KL","95% interval","Lower","Holm p"],t,
       "Projected minus the indicated reference. Intervals resample whole matched seeds. Two-sided "
       "paired sign tests omit ties and adjust for both endpoints together.")
    a=x["comparison"]["l2-full"]
    b=x["comparison"]["l2-unitmean"]["accuracy"]
    p.h("Greedy evaluation")
    p.p(f"Relative to full generation, projected throughput changed by {a['speed']['gain_pct']:+.2f}% "
        f"with a 95% interval of {ci(a['speed']['ci95_pct'])}%. The accuracy difference was "
        f"{100*a['accuracy']['delta']:+.2f} points {ci(a['accuracy']['ci95'],100)}. "
        f"Relative to averaging observed tokens, accuracy changed by {100*b['delta']:+.2f} points "
        f"{ci(b['ci95'],100)}. Accuracy intervals resample paired seeds and questions. "
        "The longer training and test limits change both the objective and the scoring opportunity.")
    return p


def stability(d):
    p=Page("16    When the same rollout request gives different updates")
    rpt=d["service_repeat"]
    items=[v for key,v in rpt["counts"].items() if len(set(key.split("_")))==1]
    misses=sum(v["divergences"] for v in items)
    pairs=sum(v["comparisons"] for v in items)
    match=("matched" if rpt["matches_failed_adapter"] else "did not match")
    p.p(f"Following the failure in Section 12, we rebuilt the student from its seed and repeated "
        f"36 requests at three limits. The rebuilt adapter {match} the first failed file. Within "
        f"this replay the same file and request seeds yielded {misses:,} differing response pairs "
        f"among {pairs:,} same-limit comparisons. Pairwise comparisons reuse responses.")
    p.p("In vLLM 0.23.0 the LoRA down projection can sum partial dot products with atomic additions. "
        "We tested a single reduction per output using its tuning interface, leaving other kernels "
        "unchanged. We also tested vLLM’s batch invariance mode [19]. Balusamy and Mohan [20] studied "
        "the inference issue and deterministic multi-block reduction. We test training updates with "
        "the installed kernels.")
    q=d["shrink"]
    rows=[]
    rates=[]
    for task,name in (("gsm","GSM8K"),("math","MATH")):
        for mode,which in (("standard","Default"),("shrink","LoRA only"),("invariant","Global")):
            x=q["tasks"][task][mode]
            rows.append([name,which,x["full_miss"],x["at132"],x["at192"],f"{x['exact']}/48",
                          x["changed_against_standard"] if mode!="standard" else "—"])
            z=x["rate"]
            ci="["+", ".join(f"{v:+.2f}" for v in z["ci95_pct"])+"]"
            rates.append([name,which,f"{z['candidate_tps']:,.0f}",f"{z['gain_pct']:+.2f}",
                          ci if mode!="standard" else "—",f"{x['generate_ms']:.1f}",
                          f"{1000*x['seconds']/96:.1f}"])
    p.table("stability","Table 16. Disagreements with one designated full rollout.",
        ["Task","Profile","Repeat","Cut 132","Cut 192","Exact steps","vs default"],rows,
        "Each count compares 1,536 response pairs through the common limit, including EOS. Repeat uses "
        "two full calls. Exact steps also require identical KL, gradients, parameters and AdamW state. "
        "The last column compares designated full calls across profiles.")
    p.p("Per task we took all 12 full students from the fixed 100-step repeat. For each student we "
        "used the same four validation batches. We rotated call order, started each call with fresh "
        "AdamW state and discarded its update. Each profile ran once per GPU pair across three rounds. "
        "For all three profiles a given student always ran on the same pair.")
    p.table("stability_speed","Table 17. Full generation and training under each reduction setting.",
        ["Task","Profile","Tokens/s","Gain %","95% interval","Call ms","Step ms"],rates,
        "Pooled throughput over 96 complete steps per row relative to default. Intervals resample "
        "paired students within device pairs. Call includes adapter loading. Step includes export, "
        "generation and training. Responses and lengths can change across profiles.")
    counts=[sum(z["varying_calls"] for z in q["probes"][m].values())
            for m in ("standard","shrink","invariant")]
    p.p("We repeated the installed rank-eight kernel on fixed synthetic BF16 inputs with 16 or 512 rows. "
        f"Of 756 comparisons with each device’s first FP32 result, {counts[0]} differed under default, "
        f"{counts[1]} with the LoRA-only change and {counts[2]} in global mode. This diagnostic cannot "
        "identify the cause of each token change or certify stability for unseen inputs.")
    return p


def scope(d):
    p=Page("17    Limits of the evidence and reproducibility")
    p.h("Theoretical scope")
    p.p("The filtration and shared horizon matter. A policy that observes gradient values before choosing "
        "a stop or starts new requests as soon as a sequence ends has a different information structure. "
        "The feasibility result addresses weights on a fixed latent batch. The convex-order argument "
        "optimizes visible tokens at equal expected planned depth. Early exhaustion can reduce elapsed "
        "rounds, and some visible positions may get zero weight. Neither visibility nor coefficient "
        "concentration suffices to order actual model errors.")
    p.p("The projection preserves a conditional mean in real arithmetic. Its optimizer trajectory can "
        "differ immediately. In particular, AdamW updates the second moment with a squared sampled "
        "gradient and uses the result in a nonlinear update. A matched first moment leaves this source "
        "of drift intact. The supplement analyzes stronger one-step conditions. A sequence of updates "
        "requires fresh analysis because future histories change.")
    p.h("How the comparisons were chosen")
    p.p("Exploratory schedules, static-cache experiments and early training panels guided the main choices. "
        "The four-cutoff law follows a coverage objective at a mean chosen to match the power law. "
        "The projection was developed after the original coverage runs. The 12-seed repeat, prefix "
        "extension, and workload pilot have separate specifications recorded locally before their "
        "corresponding evaluations. These are internal time-ordered protocols. They do not constitute "
        "independent external replication.")
    p.p("Multiple model fits reuse question sets. The matched sign tests measure consistency across "
        "training seeds for the fixed question collections. We give descriptive confidence intervals "
        "to show sampling uncertainty. They do not account for every earlier design choice. Evaluations "
        "use the full test files even when the output lacks EOS. GSM8K uses a marked number when present "
        "and otherwise the last numeric match. The integer subset uses the final boxed answer. Formatting "
        "can affect either score. The supplementary report gives alternative extraction and length checks.")
    if d.get("sign_tests"):
        v=d["sign_tests"]
        p.p(f"Of 20 two-sided sign tests, {v['local']} crossed 0.05 under Holm correction within the "
            f"eight planned families and {v['joint']} under a post hoc joint adjustment. The supplement "
            f"also includes the two long MATH tests. Under joint adjustment for all 22, "
            f"{d['extended_signs']['joint']} crossed 0.05. This check excludes earlier searches.")
    p.h("Hardware and implementation limits")
    if d.get("host_load"):
        diffs=[v["difference"] for z in d["host_load"].values() for v in z["pairs"].values()]
        p.p(f"We repeated the first six direct states per seed with each GPU pair active alone "
            f"and with all pairs active. Across both tasks and three pairs, concurrent minus isolated "
            f"throughput gain ranged from {min(diffs):+.2f} to {max(diffs):+.2f} percentage points. "
            "These checks reuse the original inputs.")
    p.p("We ran Section 14 on GPUs 2 and 3, Section 15 on 4 and 5, and Section 16 on all three pairs. Earlier studies used 0 and 1. Comparisons match devices within pair. Host load can affect timing. FP32 reductions with BF16 "
        "operands are sensitive to order. An earlier projection benchmark on this machine favored "
        "position chunking over an exact streaming covariance implementation for throughput. Its memory "
        "advantage did not translate to end-to-end speed. The follow-up decoder tests check live logits "
        "and sampled states. There is no cross-version or all-input bitwise guarantee. The study does "
        "not measure multi-node serving, long reasoning chains or full-parameter updates.")
    p.h("Companion files")
    p.p("The accompanying report records every arm, including unsuccessful comparisons. Its interruption "
        "log distinguishes rerun steps and incomplete evaluations from the results used in summaries. "
        "proof.md gives derivations, counterexamples and the numerical checks. summary.json, the paired "
        "step records, per-seed CSV files and the independent verification script provide a path from the "
        "reported estimates to the stored observations. The archive excludes checkpoint and dataset files.")
    return p


def references():
    p=Page("References")
    items=[
        ("R. Agarwal et al. On-policy distillation of language models: Learning from self-generated mistakes. 2023.","2306.13649"),
        ("Y. Zhang et al. Are full rollouts necessary for on-policy distillation? 2026.","2605.31490"),
        ("Z. Zhang et al. Does on-policy distillation need to complete every rollout? 2026.","2610.21337"),
        ("X. Yao, Z. Dou and Y. Liu. Rethinking supervision scaling in on-policy distillation: From dense supervision to stochastic horizons. 2026.","2611.20687"),
        ("Y. Zhang and Y. Li. Distillation without completion: Decoupling on-policy distillation from full vocabularies and full rollouts. 2026.","2612.07748"),
        ("Z. Cui, M. C. Fu, Y. Peng and L. Zhu. Optimal unbiased estimation for expected cumulative cost. 2018.","1804.04215"),
        ("A. Beatson and R. P. Adams. Efficient optimization of loops and limits with randomized telescoping sums. ICML, 2019.",
         "https://proceedings.mlr.press/v97/beatson19a.html"),
        ("W. Wang and C. Lu. Projection onto the capped simplex. 2015.","1503.01002"),
        ("A. Yang et al. Qwen3 technical report. 2025.","2505.09388"),
        ("E. J. Hu et al. LoRA, low-rank adaptation of large language models. 2021.","2106.09685"),
        ("K. Cobbe et al. Training verifiers to solve math word problems. 2021.","2110.14168"),
        ("D. Hendrycks et al. Measuring mathematical problem solving with the MATH dataset. 2021.","2103.03874"),
        ("J. Liu et al. Rigorous evaluation of large language models for code generation. 2023.","2305.01210"),
        ("T. Dao. FlashAttention-2, faster attention with better parallelism and work partitioning. 2023.","2307.08691"),
        ("W. Kwon et al. Efficient memory management for large language model serving with PagedAttention. 2023.","2309.06180"),
        ("E. Cohen. Estimation for monotone sampling: Competitiveness and customization. 2014 revision.","1212.0243"),
        ("N. Kahale. Optimal unbiased estimators via convex hulls. 2019.","1909.02876"),
        ("J.-C. Deville and C.-E. Särndal. Calibration estimators in survey sampling. 1992.",
         "https://doi.org/10.1080/01621459.1992.10475217"),
        ("vLLM contributors. Batch invariance. vLLM documentation.",
         "https://docs.vllm.ai/en/stable/features/batch_invariance/"),
        ("D. Balusamy and A. Mohan. Reproducible LoRA inference through deterministic Split-K reduction. 2026.","2611.10334")]
    for j,(name,url) in enumerate(items,1):
        p.ref(f"[{j}]",name,url if url.startswith("https://") else "https://arxiv.org/abs/"+url)
    p.h("Relation to earlier theory")
    p.p("Prior work studies random horizons [6, 7], variance competitiveness for monotone sampling [16], "
        "linear-time truncation design [17] and weights calibrated to known totals [18]. We require a "
        "single system of weights for all gradient coordinates, unit mass at every stop and a cap relative "
        "to the current unobserved final count. A broader priority review is needed before submission.")
    return p
