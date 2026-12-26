PLAN = """# Synchronous full-vocabulary OPD study

| ID | Question | Type | Data in next/ | Priority |
|---|---|---|---|---|
| 1 | Throughput against the paired full baseline, and conditional gradient errors | Two dot plots | paired_fast.json, conditional.json | Main |
| 2 | Validation over training time and late-token quality | Learning curves | initial-*.json, train/*.json | Main |
| 3 | Is speedup workload dependent? | Paired forest plot | pairs_*.json, paired_fast.json | Main |
| 4 | Effect on held-out math accuracy | Paired dot plot | test/*-256.json | Main |
| 5 | Worst-case variance and gradient MSE at matched depth | Risk curve and paired plots | minimax_curve.json, conditional_guard.json | Main |
| 6 | Which stopping rule observes the most tokens, and how fast is it? | Exact curves and paired intervals | token_plans.json, pairs_unit.json | Main |
| 7 | What contributes to speed at identical generated trajectories? | Paired cumulative and marginal intervals | ladder_gsm.json, ladder_math.json | Main |
| 8 | What changes with weights alone at matched cutoffs and updates? | Individual seed dots and paired intervals | confirm_gsm.csv, confirm_math.csv | Main |
| 9 | Which workloads benefit from a shorter horizon? | Predicted and observed paired gains, plus separate cost and token changes | pilot_route_*.json, balance_speed.json, cross_*.json | Main |
| 10 | Does the effect on fixed prefixes extend beyond the training horizon? | Paired crossed intervals | extension_checks.json, extension_*.json | Main |
| 11 | How much acceleration remains with the final full decoder? | Paired seed points and intervals | direct_summary.json, direct_*_*.json | Main |
| 12 | At what batch size can training both factors save communication? | Analytic coordinate ratios | headprobe_protocol.json, head_theory.json | Communication paper |
| 13 | How much of the split-training throughput change comes from earlier release or from moving KL? | Paired seed forest plot with payload column | stream/summary.json, stream/seeds.csv | Communication paper |
| A | Comparison of all 100-step training arms | LaTeX table | train/*.json, test/*-256.json | Main |
| B | Risk-constrained policies with equal training time | LaTeX table | train/guard-*.json, test/guard-*.json | Main |
| C | Does the analytic rule transfer at equal training time? | LaTeX table | train/unit*.json, test/unit-*.json, math/unitmath-*.json | Main |

Use raw, observed, supervised tokens. Draw the speed gate only on the throughput plot.
Separate paired steps, independent training runs and held-out test questions.
All comparison intervals are paired and the captions identify the sampling unit.
"""
