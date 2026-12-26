"""Tables and captions are compiled from the same validated summary as the plots."""
from opd import runtime
from opd.analysis import read
from .style import TITLES


CAPTIONS={
"fig13_overlap":r"""Split training of a Qwen3-0.6B student with a trainable rank-8 output adapter and an 8B teacher, using one A800 per model. All four comparisons use the same candidate, early prefix delivery at selected cut points and teacher-side KL. Full local processes the complete teacher input after generation and computes KL on the student. Delayed remote defers the same blocks until generation completes. Stream local keeps the selected cuts but computes KL on the student. Regular remote streams at fixed intervals. Colored symbols show six paired training seeds per task, each with 24 common starting points and identical sampled responses. Larger symbols show pooled token rate changes with paired 95\% percentile intervals over all ordered resamples of the six seeds. Bytes include int32 input messages, hidden states and applicable gradients and loss, excluding diagnostic traffic. Positive rate changes and negative byte changes are favorable.""",
"fig12_head":r"""Minimum total real coordinates for exact hidden gradients and the indicated head gradients, as a percentage of sending teacher states. The horizontal axis gives the number of supervised positions on a log scale. Public linear heads have student width 1,024, teacher width 4,096 and vocabulary size 151,936. Inputs vary on a joint open set and parameters are generic. For two trainable low-rank factors, the labels above the curves give the first integer batch sizes saving communication at ranks 8, 64 and 128. Until then each curve coincides with the dense-head line. The frozen head requires only hidden gradients. No batch loss is requested. The theorem counts continuous messages in both directions. Measured latency and finite-precision error require separate experiments.""",
"fig11_direct":r"""Direct decoder comparisons over six 100-update trajectories per task on two A800 GPUs. The numerator in each row names the candidate, the denominator its baseline. Original and Fast both run full generation. All full updates match on tokens, KL, trainable gradients, parameters and optimizer state. Short applies four-stop projection to Fast at the same starting states. Only Original advances the model. All six orders of the three methods occur once per step index. Small symbols show individual seed gains. Larger symbols and whiskers show pooled throughput changes and 95\% paired bootstrap intervals over whole seeds. The dashed line marks 5\%. The short arm can change gradients and is evaluated as a step-level comparison.""",
"fig9_routing":r"""Selecting a shared horizon for five workloads on two A800 GPUs. (a) Predicted change in supervised tokens per second from 12 prior full updates and observed change on 48 later paired update states per workload. The dashed line is the 5\% selection threshold. Predictions determine the choice before the holdout run. Observations always compare projected weights against full generation, including workloads where full generation was selected. Whiskers give paired 95\% bootstrap intervals over eight seeds and six matched states per seed. (b) Reductions in observed positions and elapsed time per step. Throughput rises when the time reduction is larger. Model variants use GSM8K. The 4B student uses the original decoder. Other comparisons use the same optimized variable-length decoder within each row.""",
"fig10_extension":r"""Full-vocabulary reverse KL after 100 updates, using projected weights minus direct averaging at identical scheduled cutoffs. Each task uses 12 paired training seeds and reuses its test prompts. The two prefix sources are frozen greedy trajectories from the initial student and the teacher, with at most 512 generated positions. The dashed line separates positions beyond the training limit of 256. Each mean weights tokens equally within a segment. Whiskers show descriptive paired 95\% intervals resampling seeds and question IDs independently. Axes have separate scales. Differences on these fixed prefixes measure conditional fit. They cannot establish that a student reaches these positions or solves more problems.""",
"fig7_decode":r"""Actual supervised throughput during full-vocabulary training on two A800 GPUs, with no truncation. Each row adds the indicated change to all preceding rows. The order is dual CUDA streams, live key/value ranges, fused token and end-of-sequence updates, grouping dummy queries from finished sequences, and an ordered rank-8 product. (a) Gain over the original variable-length FlashAttention decoder. (b) Gain over the preceding row, starting from the original decoder. In each workload, all six variants run on the same six seeds and six matched update states per seed in counterbalanced order. Whiskers are paired 95\% bootstrap intervals over seeds and states. Estimates require identical tokens, loss, trainable gradients, parameters and optimizer state in all 36 comparisons. Incremental effects depend on order.""",
"fig8_repeat":r"""Effects of weighting after 100 on-policy updates, for two separate tasks with 12 new training seeds each. All three four-cutoff methods use the same cutoff draws within seed after ten identical full updates. Positive differences indicate higher reverse KL than averaging over observed tokens directly. Fixed-prefix estimates use responses generated by the initial student on 128 validation questions, split at position 160. Fresh responses are sampled from each trained student. Small marks show individual paired seed differences, large marks their means, and whiskers descriptive paired 95\% bootstrap intervals over seeds. Axes are scaled separately. The four planned tail comparisons use two-sided exact sign tests with Holm correction.""",
"fig6_coverage":r"""Expected visibility and measured throughput. (a) Extra expected positions observed in one response versus the shared power law at the same planned mean of 178.205 rounds. All curves are computed from stopping probabilities. Adjacent caps (178 or 179) permit bias. Max.\ coverage attains the visibility bound with conditional unbiasedness and a fourfold weight cap. (b) Observed supervised tokens per second on two A800 GPUs, relative to full generation on the same optimized variable-length decoder. The 32-token grid applies the coverage policy at coarser resolution. Same caps, plain uses the same stops as Max.\ coverage and averages seen positions directly. Whiskers are paired 95\% bootstrap intervals over eight seeds and eight matched updates per seed. The dashed vertical line denotes 5\%.""",
"fig5_frontier":r"""Gradient estimates at 178.205 expected decoding rounds and a maximum per-token weight of four times the full-batch weight. (a) The blue line connects 16 solutions minimizing relative mean squared error (MSE) on 16 pilot batches under different worst-case variance caps. The horizontal coordinate is the worst-case MSE divided by the population variance of token gradients. Four blocks and Risk-constrained share the same cap. Minimax directly minimizes that cap. Pilot only minimizes fitting error without a cap on variance. (b) Relative MSE on 18 new GPU batches, integrating all stopping outcomes and dividing squared error by the squared norm of the full autograd gradient per batch. Whiskers show 95\% bootstrap intervals over six seeds and three matched states per seed. The curve and GPU estimates use different batches.""",
"fig1_estimation":r"""(a) Observed supervised tokens per second relative to full generation with the same fast decoder, Qwen3-8B teacher and 0.6B student. Whiskers are paired 95\% bootstrap intervals over six seeds and eight matched updates per seed. The dashed line denotes 5\%. (b) Relative $\ell_2$ error of the conditional mean LoRA gradient against full-vocabulary autograd. Both stopping outcomes were integrated on six full potential batches from three seeds, with identical prefixes within each pair. Fixed truncation and self-normalization are separate controls. This metric excludes the variance of a sampled update.""",
"fig2_training":r"""Mean trajectories over three independently trained students per method. Each run starts with ten identical full updates per seed, counted in the displayed time, and is evaluated on 128 held-out questions at initialization and every 25 updates. (a) Token-mean reverse KL on fresh student responses to EOS or 256 tokens. (b) Change from the full-generation run at the same update, evaluated at positions 161--256 of the initial student's fixed responses. Negative values favor the indicated method. Lines connect observed checkpoint means.""",
"fig3_workloads":r"""Paired change in supervised throughput for the corrected 160-token checkpoint versus full generation in each workload on two A800 GPUs. The reference uses GSM8K, a Qwen3-8B teacher, a Qwen3-0.6B student, a 256-token limit, fast decoding and packed training. Each other row identifies changes to this reference. The 4B student is the Instruct-2507 checkpoint. Whiskers show 95\% bootstrap intervals over six seeds with eight matched updates for the reference and three seeds with four updates for each transfer. The dashed line denotes the 5\% speed threshold. These are separate speed trials.""",
"fig4_accuracy":r"""Greedy GSM8K accuracy differences relative to full generation on the same 1,319 test questions. All models were evaluated with a 256-token limit. (a) Three matched seeds per method at 100 updates. (b) Five new matched seeds at the last complete update within 150 seconds of training. Whiskers show 95\% bootstrap intervals, resampling model seeds and question IDs independently while preserving pairing across methods. Estimates are in percentage points. Only methods in both panels are shown.""",
}


def generate():
    data=read("next/summary.json")["panels"]
    sections=[]
    for name,caption in sorted(CAPTIONS.items(),key=lambda item:int(item[0][3:].split("_")[0])):
        if not (runtime.ROOT/f"next/figures/{name}.pdf").exists():
            raise FileNotFoundError(name)
        sections.append("\n".join([
            r"\begin{figure*}[t]",r"\centering",
            r"\includegraphics[width=0.97\textwidth]{figures/"+name+".pdf}",
            r"\caption{"+caption+"}",r"\label{fig:"+name.replace("_","-")+"}",
            r"\end{figure*}"]))
    suffix=r"\\"
    rows=[]
    for key,title in (("controlled","100 updates, three seeds"),("budget","150 seconds, five new seeds")):
        p=data[key]
        rows+=[r"\midrule",r"\multicolumn{9}{l}{\emph{"+title+"}} "+suffix]
        for m,s in p["arms"].items():
            q=p["questions"]["arms"][m]
            end=s["evaluations"][-1]
            last=end["step"] or s["mean_steps"]
            rows.append(" & ".join([TITLES[m],f"{last:.1f}",
                    f"{s['time_s']/len(p['seeds']):.1f}",f"{s['candidate_tps']:.0f}",
                    *[f"{end[k]['mean']:.4f}" for k in ("kl","fixed_kl","tail_kl","answer_nll")],
                    f"{100*q['accuracy']:.2f}"])+" "+suffix)
    table="\n".join([r"\begin{table*}[t]",r"\centering",r"\small",r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Seed means under two training budgets, evaluated on 128 held-out questions and 1,319 GSM8K test questions. Throughput uses total observed tokens divided by total step time. KL is measured on fresh responses, fixed responses, and their fixed suffix after token 160. NLL scores the reference answers. Each panel includes ten initial full updates.}",
        r"\label{tab:horizon}",r"\begin{tabular}{lrrrrrrrr}",r"\toprule",
        r"Method & Steps & Seconds & Tokens/s & Fresh KL & Fixed KL & Tail KL & NLL & Acc.\ (\%) "+suffix,
        *rows,r"\bottomrule",r"\end{tabular}",r"\end{table*}",""])
    runtime.save_text("next/figures/TABLE_horizon.tex",table)
    sections.append(r"\input{figures/TABLE_horizon.tex}")
    panel=data["guard"]
    rows=[]
    for m,s in panel["arms"].items():
        q=panel["questions"]["arms"][m]
        end=s["evaluations"][-1]
        extended=read("next/summary.json")["extended"]["panels"]["guard"]["arms"][m]
        rows.append(" & ".join([TITLES[m],f"{s['mean_steps']:.1f}",
                f"{s['candidate_tps']:.0f}",*[f"{end[k]['mean']:.4f}" for k in
                ("kl","fixed_kl","tail_kl")],f"{100*q['accuracy']:.2f}",
                f"{100*extended['accuracy']:.2f}"])+" "+suffix)
    table="\n".join([r"\begin{table*}[t]",r"\centering",r"\small",r"\setlength{\tabcolsep}{5pt}",
        r"\caption{Equal-time training with variable-length attention decoding. Six new seeds per method, 150 seconds per seed including ten full warm-up updates. Methods ran in balanced order. The two accuracy columns use the same 1,319 questions with greedy answer limits of 256 and 512 tokens. Training always stops by 256 tokens.}",
        r"\label{tab:guard}",r"\begin{tabular}{lrrrrrrr}",r"\toprule",
        r"Method & Steps & Tokens/s & Fresh KL & Fixed KL & Tail KL & Acc. 256 (\%) & Acc. 512 (\%) "+suffix,
        r"\midrule",*rows,r"\bottomrule",r"\end{tabular}",r"\end{table*}",""])
    runtime.save_text("next/figures/TABLE_guard.tex",table)
    sections.append(r"\input{figures/TABLE_guard.tex}")
    math=read("next/summary.json")["math_unit"]
    rows=[]
    for title,panel,scores in (("GSM8K, 300 seconds, 256-token evaluation",
                                 data["unit"],data["unit"]["questions"]),
                               ("Local MATH integer subset, 150 seconds, 512-token evaluation",
                                 math["panel"],math["questions"])):
        rows+=[r"\midrule",r"\multicolumn{8}{l}{\emph{"+title+"}} "+suffix]
        for m,z in panel["arms"].items():
            end=z["evaluations"][-1]
            q=scores["arms"][m]
            lo,hi=q["vs_full"]["ci95"]
            interval="--" if m=="full" else f"[{lo*100:+.2f}, {hi*100:+.2f}]"
            rows.append(" & ".join([TITLES[m],f"{z['mean_steps']:.1f}",f"{z['candidate_tps']:.0f}",
                *[f"{end[k]['mean']:.4f}" for k in ("kl","fixed_kl","tail_kl")],
                f"{100*q['accuracy']:.2f}",interval])+" "+suffix)
    table="\n".join([r"\begin{table*}[t]",r"\centering",r"\small",r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Equal-time training under the analytic policy and its controls. Each panel has six matched seeds per method. Intervals compare greedy accuracy against full generation in percentage points by resampling seeds and questions. GSM8K uses 1,319 test questions. The 1,024 MATH problems were held out locally from the training source and scored by the final boxed integer. This is a local transfer evaluation.}",
        r"\label{tab:coverage}",r"\begin{tabular}{lrrrrrrr}",r"\toprule",
        r"Method & Steps & Tokens/s & Fresh KL & Fixed KL & Tail KL & Acc.\ (\%) & 95\% CI (pp) "+suffix,
        *rows,r"\bottomrule",r"\end{tabular}",r"\end{table*}",""])
    runtime.save_text("next/figures/TABLE_coverage.tex",table)
    sections.append(r"\input{figures/TABLE_coverage.tex}")
    runtime.save_text("next/figures/latex_includes.tex",
        "% Requires graphicx and booktabs.\n"+"\n\n".join(sections)+"\n")
