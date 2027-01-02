# Plan: m36vA

## Objective

- task: **null**
- target: score >= 2.0

> **Binding contract.** This plan is the campaign's source of truth.
> It is updated with measured progress after every experiment and
> re-pushed to the campaign repository; a stage moves to Done only on
> frozen-bench evidence.

## Headroom

The best verified systems are cheat-protocol results on unrelated auto-annotated benchmarks (86.5% AlpacaEval 2.0 LC, 83.0 Arena-Hard-Auto, 9.55 MT-Bench) [1][2][3] and unconstrained small-model baselines (Phi-3-mini 69% MMLU) [9]; none operate under a <10M-parameter constraint and none define a metric on which score >= 2.0 is a meaningful point. Because the brief's task is null, the headroom between the best verified system and the required 2.0 under <10M params is formally undefined; no cited sub-10M baseline exists to anchor it.

## Analysis

The goal is not evaluable as stated: 'task': null means score >= 2.0 has no metric, scale, or baseline, so reachability cannot be honestly asserted either way. What is established: (1) if the eventual target benchmark is auto-annotated, null-model attacks [1][2][3] could hit a low numeric target spuriously, so the campaign must optimize genuine capability and include a null-model control; (2) the 10-iteration budget is far below the 30-100 trials recommended for Bayesian optimization [26], so search must be greedy/prior-driven; (3) single-seed scores on small test sets carry wide 95% intervals (~7.5 points on n=164 sets [12]) and scoring-pipeline choices swing numbers by points [11], so pass/fail at a 2.0 threshold within 10 iterations is noise-prone and requires 3-seed variance reporting. Feasibility becomes assessable only after Stage 0 pins the task, metric, and nearest published baseline; if no resolvable task is supplied, the campaign must declare the target unverifiable rather than ship a vacuous number. The binding constraint is informational up front, and evaluation-budget noise (search + seeds + pipeline sensitivity within max_iterations=10) thereafter.

## Strategy

### Stage 1: Stage 0 — Objective resolution and protocol lock

- goal: Turn the unexecutable brief (task: null) into a concrete, evaluable objective statement: task, dataset, exact metric, scale position of 2.0, and nearest published baseline, written down before any model is built.
- steps:
  1. If a task specification is supplied by the harness at runtime, parse it into (dataset, split, metric string, higher-or-lower is better); if not, halt and emit a BLOCKED report — do not silently invent a metric, since a 2.0 reached on an invented metric is unverifiable.
  2. Determine where 2.0 sits on the metric's scale using the harness's documented range; compute achieved-by-a-null-model score (constant output, no training) on 20 held-out examples as a gaming check in the spirit of [1][2][3].
  3. Search the literature and leaderboards [9][14] for the closest published parameter-bounded baseline; record its params/score/metric verbatim.
  4. Write the campaign protocol: evaluation seeds (3 seeds), decoding config (greedy or fixed temperature), prompt template, and answer-extraction regex, fixed before training, per pipeline-sensitivity guidance [11].
- measurable checkpoints: A one-page objective spec with dataset link, exact metric, and scale endpoints for 2.0 exists.; Null-model control score recorded; if null score >= 2.0 with zero capability, flag the benchmark as gameable and require capability-based interpretation.; Nearest published baseline recorded with exact params/score, or documented 'none found'.
- fallback: If no task can be resolved from the harness or docs, abort with a BLOCKED delivery stating the target is undefined, citing the survey's open questions; do not proceed to training.

### Stage 2: Stage 1 — Data preparation under the <10M constraint

- goal: A deterministic, versioned training/eval data pipeline sized to a model that can be trained within <10M parameters, with leakage checks per [9].
- steps:
  1. Build the training set from the resolved task's official dataset; cap sequence length and vocabulary so a model <10M params is architecturally feasible (e.g., vocab ≤ 16k and hidden ≤ 256 or an equivalent domain-appropriate footprint, computed and checked with an automatic param counter).
  2. Split train/val/test; verify no test-example overlap with train (n-gram + exact-match dedup), since test-set leakage into small-model training is documented [9].
  3. Freeze the scoring pipeline (prompt format, extraction regex, decoding) as code with a unit test that scores a reference answer identically twice [11].
  4. Report dataset stats: sizes, class/label distribution, metric-scale sanity check on a trivial heuristic baseline (e.g., majority class) so the 2.0 threshold has a floor to beat.
- measurable checkpoints: Param counter reports max feasible config < 10M (e.g., ≤ 9.5M).; Leakage check: 0 overlapping test/train examples.; Trivial-baseline score recorded; checkpoint: trivial baseline < 2.0, else the target is below-hopeless and escalate to re-scope in Stage 0 fallback.
- fallback: If the dataset cannot fit a <10M model at usable sequence length (e.g., vocab/length forced above budget), shrink to a domain-specific sub-vocabulary or subsample the task; if the trivial baseline already scores >= 2.0, return to Stage 0 to re-scope the target as vacuous.

### Stage 3: Stage 2 — Baseline training run

- goal: Train the baseline configuration and hit a defensible floor score, establishing that the pipeline, not luck, produces the recorded number.
- steps:
  1. Train the default config (fixed epochs = 3, fixed lr = 3e-4 with warmup, single architecture from Stage 1 budget check) with 3 fixed seeds.
  2. Evaluate each seed with the frozen pipeline; report mean and per-seed scores; compare mean against the Stage 1 trivial baseline and any published baseline from Stage 0.
  3. Log train/val curves and parameter count to the campaign ledger.
- measurable checkpoints: Baseline mean score recorded with 3-seed spread; checkpoint: mean > trivial baseline by more than the observed seed spread (i.e., a real, not noise, improvement), per variance guidance [12].; All seeds' param counts < 10M confirmed.; Total Stage 2 wall-clock within campaign budget; iterations consumed of max_iterations=10: ≤ 2.
- fallback: If baseline fails to train (OOM/divergence), halve hidden size or epochs and retrain once; if mean is not above the trivial baseline beyond noise after that retry, record the floor and route remaining budget to Stage 3's highest-prior lever only.

### Stage 4: Stage 3 — Improvement cycles (greedy, ≤ 6 iterations)

- goal: Close the gap from baseline to score >= 2.0 using a greedy, prior-driven search suited to a 10-iteration budget, not population-based search [26].
- steps:
  1. Rank candidate levers by prior strength given the <10M regime: (1) longer/fewer-epochs training schedule tuned on val, (2) learning-rate sweep over {1e-4, 3e-4, 1e-3} chosen by val score, (3) data augmentation/dedup improvements, (4) architecture widening within the 9.5M budget from the Stage 1 param counter. Run ONE lever per iteration, greedy: keep a change only if val mean improves beyond seed noise [12][26].
  2. Use a null-model control re-check after each accepted change to confirm gains are capability, not evaluator gaming [1][2][3].
  3. Reserve the final 2 iterations of the 10 for Stage 4 confirmation runs of the single best config; never spend them on exploration.
  4. Stop early once val mean >= 2.0 + noise margin (one seed-spread unit) — the extra margin protects against test-set shrinkage at confirmation.
- measurable checkpoints: Each iteration logs lever tried, before/after val mean, and param count (all < 10M); at least 4 distinct levers or a documented early-stop by iteration 8.; Val mean >= 2.0 + 1 seed-spread by iteration 8, or explicit escalation.; Null-model control remains below 2.0 at every accepted change.
- fallback: If by iteration 8 val mean < 2.0 - noise margin, declare the target likely unreachable under <10M and 10 iterations; ship the best verified config with an honest headroom statement rather than threshold-gaming or spending the reserve iterations on exploration.

### Stage 5: Stage 4 — Confirmation and SOTA evaluation

- goal: A test-set score for the best config that is statistically defensible and interpretable against the cited baselines, plus proof the result is not a gaming artifact.
- steps:
  1. Run the best config on the held-out test set with 3 seeds under the frozen pipeline; report mean, per-seed scores, and a 95%-style interval using the seed spread and the metric's test-set resolution guidance [11][12].
  2. Check the null-model control stays below 2.0 on test (explicitly ruling out the [1][2][3] attack path).
  3. Compare against the Stage 0 published baseline (Phi-3-mini-style small-model references [9], leaderboard anchors [14]) with the parameter constraint stated; write the headroom sentence: best verified score vs constraint-feasible score.
  4. If test mean >= 2.0 with interval excluding a gaming explanation, mark the target MET; else mark NOT MET with the interval shown.
- measurable checkpoints: Test mean and 3-seed interval reported for the final config; param count < 10M confirmed at test time.; Null-model test score < 2.0.; Target verdict (MET / NOT MET) recorded with interval, not a single point.
- fallback: If test mean < 2.0 but interval overlaps 2.0, report NOT MET AT REPORTED PRECISION with the interval and recommendation for a larger eval budget; do not re-run test repeatedly to fish for a pass (that is threshold-gaming).

### Stage 6: Stage 5 — Delivery

- goal: A complete, reproducible package: code, frozen pipeline, data manifest, ledger of all 10 iterations, score with uncertainty, and an honest headroom statement.
- steps:
  1. Package final checkpoint (params verified < 10M), training script, frozen scoring pipeline with unit test, data manifest with dedup log, and per-iteration ledger.
  2. Write the delivery summary: objective as resolved in Stage 0, final test score + interval, verdict vs 2.0, comparison against the nearest published baseline, and the risk register (undefined-objective history, gaming control results, variance notes) [11][12].
  3. If Stage 0 BLOCKED, deliver the BLOCKED report instead, with the specific missing specification needed (dataset, metric, scale) to make the campaign executable.
- measurable checkpoints: Delivery artifact runs end-to-end from a clean checkout: train -> eval -> report in one command.; Summary states verdict and interval explicitly, and all citations used in decisions are present.; Ledger shows exactly max_iterations=10 or fewer consumed, with each iteration's lever and outcome.
- fallback: If any artifact fails the clean-checkout run, fix and re-verify; if unfixable within remaining budget, deliver code + partial results with an explicit reproducibility caveat rather than omitting them.

## Risks

- Undefined objective: with 'task': null, any score >= 2.0 claim is unverifiable and the campaign may optimize a wrong or arbitrary metric.
- Metric gaming: if the eventual benchmark is auto-annotated, a null-model attack in the mold of [1][2][3] could reach 2.0 spuriously, producing a vacuous pass unless a null-model control is run and reported.
- Statistical unreliability: single-seed scores on small test sets carry ~7.5-point 95% intervals at n=164 [12] and pipeline choices swing scores by points [11]; threshold-pass at 2.0 is likely noise within 10 iterations.
- Search starvation: max_iterations=10 is far below the 30-100 BO trials recommended [26]; a fixed numeric target may be reachable only by strong priors or luck.

## Review notes (planner self-critique)

**Verdict**: Not ready to execute: the plan is process-honest about the undefined task, but it defers rather than resolves the blocking ambiguity, and its fixed iteration/seed accounting doesn't survive arithmetic scrutiny.

Missing:

- The draft is truncated mid-Stage 5 (delivery spec, ledger schema, report format unfinishable).
- No definition of what counts as one 'iteration' — is it one training run, one lever application, or one seed? Stage 2 claims 'iterations consumed <= 2' for 3-seed training, which implies 3 training runs fit in 2 iterations; that accounting is never defined.
- Iteration budget arithmetic doesn't close: 10 total, Stage 2 uses 2, Stage 4 needs 2 reserved confirmations, leaving 6 for Stage 3 — but each accepted Stage 3 lever requires 3-seed evaluation, and the null-model control re-check after each accepted change is extra runs with no budget line.
- The fallback 'shrink to a domain-specific sub-vocabulary or subsample the task' (Stage 1) can silently change the task the 2.0 target was defined on; there is no rule forbidding target-redefinition drift.
- No compute/wall-clock budget: Stage 2 checkpoints reference 'within campaign budget' but no budget was ever specified in the brief.
- No specification of who/what supplies the task at Stage 0 (the harness), or what happens if the harness supplies a task after research was done against a different implicit one.
- Stopping early at 'val mean >= 2.0 + noise margin' uses val-set seed spread to bound test-set shrinkage — val/test noise is not the same quantity and the document itself cites test-set resolution differences [12].
- The '95%-style interval' from 3 seeds is statistically incoherent — 3 seeds cannot yield a defensible 95% interval; the plan should specify bootstrap over test examples instead.
- No ablation/anti-cheat measure beyond the null-model control: prompt-injection, format exploitation, and metric-edge exploits (the survey's own [1][2][3] warnings) need a concrete adversarial audit step, not just a null check.
- sota tables carry 'params: unknown/null' for cited systems while the campaign's core constraint is parameters; a sub-10M literature search (e.g., published small-model benchmarks) was not actually attempted or evidenced in the survey.

Improvements:

- Finish and include Stage 5, with a concrete delivery artifact: final config, code, data hashes, ledger, and a MET/NOT MET verdict with interval.
- Define 'iteration' precisely and re-tabulate the full 10-iteration budget across Stages 0–4 including seeds and null-control runs; show it sums to <= 10 or state that seeds/controls are free-standing evals.
- Replace the 3-seed 95% interval with test-set bootstrap CIs; keep 3 seeds for training variance only.
- Add an explicit invariant: the task, dataset, split, and metric frozen in Stage 0 may never be changed by any fallback without a BLOCKED/red-flag escalation.
- Before iterating Stage 3 levers, spend iteration 1 on a manual adversarial audit of the scoring pipeline (format hacks, length/verbosity bias, extraction regex exploits) so gaming is closed by construction, not detected after the fact.
- Make Stage 0's halt condition stronger: if the harness supplies no task, BLOCKED immediately — the plan should not be shippable in any state that involves inventing a proxy task; currently Stage 1's subsample fallback leaves that door open.
- Add a checkpoint in Stage 3 that distinguishes 'val improvement beyond seed spread' from test-transfer risk: require periodic validation of accepted levers on a held-out fold, since greedy accept-on-val with 6 tries overfits the val set.
- Cite at least one concrete sub-10M-parameter prior result or explicitly record 'none found after search of X sources' — the current survey admits it never looked for the constraint class the whole campaign is defined by.

## Progress

<!-- progress:start -->
- status: **running** -- resuming: plan published, entering the iterate loop
- iteration: 39 / 110
- best: 0.9743589743589743 (iteration 38, metric score)
- spend: {'gpu_hours': 0.38000000000000017, 'usd': 0.0, 'wall_s': 149.45354349905392}

| iter | score | status |
| --- | --- | --- |
| 39 | - | running |
| 38 | 0.9744 | ok |
| 37 | 0.9737 | ok |
| 36 | 0.9730 | ok |
| 35 | 0.9722 | ok |
<!-- progress:end -->
## References

- [1] LLM Benchmarks Fooled by Null Models -- https://www.youtube.com/watch?v=W4BEC8F-Pok
- [2] 2410.07137 | Harvey Yorke -- https://www.linkedin.com/posts/harveyyorke_241007137-activity-7252060803409821697-aT-f
- [3] (논문 요약) CHEATING AUTOMATIC LLM BENCHMARKS; NULL MODELS ACHIEVE HIGH WIN RATES | Jaemin’s Arxiv -- https://jaeminson.github.io/docs/Language%20Model/Analysis/null_model
- [4] State-of-the-art Results on GLUE Benchmark :: Haoming Jiang -- https://hmjianggatech.github.io/news/smart
- [5] Opportunity Gesture Recognition Leaderboard: state of the art results | Papers with Code -- https://paperswithcode.co/benchmark/opportunity-gesture-recognition
- [6] Extended Data Fig. 5: Benchmark results against state-of-the-art supervised classification methods. | Nature Methods | Nature Methods -- https://www.nature.com/articles/s41592-024-02200-1/figures/10
- [7] LLM-Based Repair of Static Nullability Errors | Proceedings of the ACM on Software Engineering -- https://dl.acm.org/doi/abs/10.1145/3832114
- [8] A Study of 60 AI Benchmarks Found Nearly Half Have Saturated — Which Is Why 'State of the Art' Keeps Meaning Less — On The Wire -- https://onthewire.ai/article/a-study-of-60-ai-benchmarks-found-nearly-half-have-saturated-which-is-why-state-
- [9] How to read benchmark scores when choosing a small model -- https://safeguard.sh/resources/blog/how-to-read-small-model-benchmark-scores
- [10] GitHub - rwandantechy/clmpi-benchmark: CLMPI Benchmark is a lightweight, transparent framework for evaluating small-to-mid LLMs across five core dimensions: Accuracy, Contextual Understanding, Coheren -- https://github.com/rwandantechy/clmpi-benchmark
- [11] Small scoring choices can swing a benchmark by points | Model Field Guide -- https://modelfieldguide.com/record/reproducible-evaluation-lessons-2024
- [12] Evaluating SLMs, in depth: what each public benchmark measures, which still separate small models, how many items you need, and the practical tests that decide — Belgavi.AI Lab -- https://aicassindra.com/blogs/slm/evaluation_slm_benchmarks.html
- [13] Medium -- https://melindablau@medium.com/@sanjaydwivedi67/how-do-we-know-when-a-small-language-model-is-good-enough-to-replace-a-large-language-model-689f3227e034
- [14] LLM Benchmark Comparison – Price vs Performance (2026) -- https://aiapicostcalc.com/benchmarks
- [15] Making Sense of Model Benchmarks: What Scores Actually Mean -- https://kozikow.com/making-sense-of-model-benchmarks-what-scores-actually-mean
- [16] Why LLM Benchmark Scores Plateau: Rethinking Model Evaluation -- https://intl.cloud.baidu.com/en/article/11660671
- [17] https://hal.science/hal-04155507v2/file/sn-article.pdf -- https://hal.science/hal-04155507v2/file/sn-article.pdf
- [18] https://arxiv.org/pdf/2012.00037v1 -- https://arxiv.org/pdf/2012.00037v1
- [19] On minimal subspace Z<sub>p</sub>-null designs<sup>∗</sup> -- https://arxiv.org/pdf/2012.00037
- [20] On minimal subspace 𝑍_𝑝-null designs -- https://arxiv.org/html/2012.00037v1
- [21] Null Object design pattern -- https://colinchswift.github.io/2023-10-26/09-49-49-495720-null-object-design-pattern
- [22] 6.7.4.3.4. statsmodels.sandbox.regression.gmm.spec_hausman — Statsmodels API v1 -- https://tedboy.github.io/statsmodels_doc/generated/statsmodels.sandbox.regression.gmm.spec_hausman.html
- [23] Pharokeepers Blog -- https://pharokeepers.github.io/pharo/2019/07/28/Null-Object-Pattern.html
- [24] Null Object Design Pattern - GeeksforGeeks -- https://www.geeksforgeeks.org/system-design/null-object-design-pattern
- [25] Objectives, constraints, and budget | Strands Agents -- https://strandsagents.com/docs/user-guide/evals-sdk/optimization/objectives
- [26] Bayesian Optimization - LLM Autotuner 1.0 documentation -- https://novitalabs.github.io/autotuner/features/bayesian-optimization.html
- [27] Dse loop - RISE — Research Information Systems Engineering -- https://bhanneke.github.io/RISE/skills/aris/dse-loop
- [28] Solver debugging - CasADi Python Tutorial -- https://mohamedelmistiri.github.io/tutorials/casadi/generated/notebooks/18_solver_debugging
- [29] Add budget constraint — add_constraint_budget • multiscape -- https://josesalgr.github.io/multiscape/reference/add_constraint_budget.html
- [30] Reading Input Constraints to Pick the Right Complexity | DSA Course | Data Structures and Algorithms Tutorial -- https://www.invezoro.in/learn/dsa/reading-input-constraints-to-pick-the-right-complexity
- [31] Ad Campaign Optimization with Black-Box Optimization — JijZept Tools Documentation -- https://jij-inc.github.io/JijZeptTools/tutorial/ad_opt_bbo_en.html
- [32] utils.optimizer - LLM Autotuner 1.0 documentation -- https://novitalabs.github.io/autotuner/_modules/utils/optimizer.html


_(planner: LLM; passes: web_research, survey, analysis, planning, critique; web results: 32)_
