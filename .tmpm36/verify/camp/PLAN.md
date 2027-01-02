# Plan: m36verify

## Objective

- task: **null**
- target: score >= 2.0

> **Binding contract.** This plan is the campaign's source of truth.
> It is updated with measured progress after every experiment and
> re-pushed to the campaign repository; a stage moves to Done only on
> frozen-bench evidence.

## Headroom

No headroom is computable: every cited leaderboard and study reports 'unknown/unknown' (no numeric score, no parameter count) on the campaign's metric under <10M parameters, so the campaign, if successful, would itself be the first sub-10M anchor for score >= 2.0 rather than closing a quantified gap.

## Analysis

Feasibility is provisional, not refutable. The dominant risks are (a) metric ambiguity — 'task: null' means no benchmark names the metric behind score >= 2.0, and no cited system [8][9][13][12] shows a sub-10M score at that level; (b) benchmark gaming — 'null' models can score high on automatic benchmarks [7], so any >=2.0 must pass a degenerate-baseline robustness gate before being trusted; (c) iteration burn — with only 9 iterations, spending more than one on harness definition starves the Optuna/randomized-search optimization cycle [26][28]; and (d) underdetermined compute envelope — parameter count is not the sole constraint since data/compute trade-offs dominate small-model outcomes [25], so the plan constrains tokens and wall-clock per run explicitly. The path that is mechanically feasible: define/lock the metric in 1 iteration, train a parameter-fitted baseline in 1, run a 5-iteration randomized/Optuna improvement cycle with PEFT-style efficient tuning [17][26][28], then a 1-iteration robustness/anti-gaming evaluation [7][2][3] and 1-iteration delivery/reporting including null results [6]. If the metric cannot be locked in iteration 1, the task must be escalated as unrunnable rather than burned silently.

## Strategy

### Stage 1: S1 — Metric & harness lock-down

- goal: Resolve 'task: null' into a named benchmark, metric and reference implementation such that score >= 2.0 is machine-checkable before any model training.
- steps:
  1. Read the campaign config; if a benchmark name exists in the harness environment, adopt it verbatim; otherwise select the task class matching the available data manifest and declare its metric (e.g., task loss, accuracy, or task-specific score) in writing as the campaign metric — do not invent a new metric mid-campaign [3].
  2. Register the metric definition and reference implementation in the repo under eval/metric.py with a unit test; record in RESULTS.md that the metric was instantiating during iteration 1, not before [1].
  3. Build the full training + evaluation harness as a single command; verify it runs end-to-end on a 1% data slice within the per-run compute envelope (fix max tokens and wall-clock now, per the [25] trade-off framing).
  4. Sanity-check the metric scale: report the score of (a) a constant/majority 'null' predictor [7] and (b) a random-init model, establishing the degenerate floor below which score >= 2.0 is suspect.
- measurable checkpoints: Metric name and definition written in RESULTS.md and unit-tested; any ambiguity unresolved by end of iteration 1 triggers a hard escalate.; Harness runs end-to-end on 1% data within the fixed compute envelope (log tokens and seconds).; Null-predictor [7] and random-init floors are logged as numbers in RESULTS.md.
- fallback: If the metric cannot be locked from the config or available data in iteration 1, escalate to the operator with the null-floor numbers attached; do not proceed to optimization on a guessed metric, and spend at most iteration 2 on metric resolution before declaring the campaign unrunnable as specified.

### Stage 2: S2 — Data preparation

- goal: Produce a versioned, leakage-audited train/dev/test split that every subsequent iteration consumes unchanged.
- steps:
  1. Download or locate the dataset per the harness config; record dataset version/hash in RESULTS.md.
  2. Build train/dev/test splits with a fixed seed; run a leakage audit (duplicate/overlap check between train and test) using the realistic-missingness robustness lens of [2] if fields are sparse.
  3. Freeze preprocessing (tokenization/normalization) into the pipeline so later iterations cannot silently alter evaluation inputs; log split sizes and preprocessing hash.
- measurable checkpoints: Split sizes, seed, and data hashes logged; zero train/test overlap detected (duplicate check passes).; Dev and test are drawn from the same distribution: baseline preprocessing statistics agree on 2+ summary features within tolerance logged in RESULTS.md.
- fallback: If the dataset is too small for a held-out test, fall back to k-fold cross-validation with a fixed fold assignment committed to the repo before any training run; if the data source is unreachable, escalate with the exact fetch error rather than substituting a different dataset (which would invalidate the locked metric from S1).

### Stage 3: S3 — Baseline training under the constraint fit

- goal: Train a baseline configuration that fits <10M parameters and report honest headroom: how far its score is from 2.0 on the locked metric.
- steps:
  1. Derive an architecture whose parameter count is <10M by construction; verify with a parameter-count assertion in the training script (hard fail above 10M) [25].
  2. Train the baseline config with the fixed data/compute envelope from S1 inside the harness; enable efficient-tuning knobs (freeze embeddings/partial freezing, PEFT-style adapters if pretraining is reused) to make capacity spend deliberate rather than default [17].
  3. Evaluate on dev split with the locked metric; record score, parameter count, tokens, and wall-clock in RESULTS.md; also record the score on test only once, at final evaluation (S5), to avoid test-set leakage into tuning.
- measurable checkpoints: Param count assertion passes: model params < 10,000,000 exactly.; Baseline dev score and null-floor [7] both logged; the numeric gap (2.0 − baseline score) is stated explicitly in RESULTS.md.; Full baseline run completes within the fixed compute envelope.
- fallback: If the baseline fails to train within <10M (assertion fires), shrink the architecture (reduce layers/hidden size) and retrain rather than raising the cap; if the dev score exceeds 2.0 already, skip directly to robustness auditing (S4 gate) since headroom closure is achieved — but only accept after passing the degenerate-score check.

### Stage 4: S4 — Improvement cycle (iterations 3–7, five optimization iterations)

- goal: Close the measured baseline-to-2.0 gap using a disciplined, log-everything hyperparameter and architecture search under <10M params.
- steps:
  1. Iteration 3: broad randomized search [28] over the highest-leverage knobs within the fixed envelope (learning rate, dropout, width/depth trade-off keeping params <10M, warmup/schedule, data augmentation if applicable); track every trial in an Optuna study [26] with the objective = locked metric on dev.
  2. Iteration 4: take the top configuration from the study; apply pruning of unpromising trials (Optuna pruner [26]) and re-run the top-3 configs with 2 seeds each to estimate variance; record mean ± std.
  3. Iteration 5: capacity reallocation — under the parameter/compute efficiency framing of [25], trade width for tokens/epochs or apply adapter-style PEFT to reuse frozen capacity where beneficial [17]; compare against iteration-4 mean on identical compute.
  4. Iteration 6: targeted refinement (fine LR sweep, longer training within the envelope, ensembling/averaging if parameters allow); the acceptance rule per sub-cycle: keep any change with mean dev score improvement ≥ its 2-seed std; reject and log otherwise as a null result [6].
  5. Iteration 7: final optimization pick — take the best accepted configuration; if dev score ≥ 2.0 is reached early, freeze the pick and spend remaining iterations on robustness, not chasing bonus points; every iteration must log config, seed, score, params, and elapsed compute.
- measurable checkpoints: Optuna/randomized study contains ≥20 completed trials by end of iteration 4, all logged with params and scores [26][28].; Every iteration's accepted/rejected decision is written to RESULTS.md with the numeric rule (improvement ≥ 2-seed std) — no 'improve the model' entries.; By the end of iteration 7, best dev score is logged; if ≥ 2.0, S5 proceeds immediately; if < 2.0, S6 (delivery) documents the failed attempt with full logs as an honest anchor [6].
- fallback: If by iteration 5 no configuration improves on the baseline by at least one std, freeze the baseline config as the final candidate and redirect remaining iterations to robustness auditing and deliverable packaging rather than broader search; if a trial exceeds 10M params, it is pruned automatically and recorded as constraint-invalid, not silently accepted.

### Stage 5: S5 — Evaluation against the target and the SOTA void

- goal: Produce one final, defensible number: the locked metric on held-out test, plus explicit comparison to the cited SOTA (which is 'unknown/unknown') and an explicit anti-gaming verdict.
- steps:
  1. Evaluate the frozen best configuration exactly once on the held-out test set with the locked metric; this is the campaign's official score — dev scores from S4 are never reported as the final result [3].
  2. Run the degenerate-strategy gate: verify the final model's score strictly exceeds the null-predictor floor [7] logged in S1 and that its outputs are non-degenerate (spot-check 20 samples for repetition/constant outputs); a model scoring ≥2.0 but at/below the null floor is rejected as a false positive.
  3. Write the SOTA comparison explicitly: state that no cited system [8][9][13][12] reports a sub-10M score on this metric, and therefore this run is the anchor; include parameter count, tokens, and wall-clock so the [25]-style envelope is fully specified.
  4. Record parameter assertion (<10M) one final time on the shipped checkpoint.
- measurable checkpoints: Official test score logged with dataset/test-fold hash identical to S2's frozen split.; Null-floor check passes: final score > degenerate floor logged in S1, and 20-sample output spot-check shows non-degenerate behavior.; Param count < 10,000,000 verified on the shipped checkpoint artifact.
- fallback: If the test score fails the degenerate gate [7], treat the campaign as 'no valid result at 2.0' and deliver the full negative report (S6) with the gate evidence; if test score deviates from dev by more than the 2-seed std from S4, re-verify the split hash and report the discrepancy explicitly rather than re-running test evaluation (which would constitute tuning on test).

### Stage 6: S6 — Delivery and campaign report

- goal: Ship the checkpoint, the reproducible harness, and a campaign report that covers every iteration including failures, closing out the 9-iteration budget.
- steps:
  1. Package the final checkpoint + config + eval command into a single artifact; a fresh-process rerun of eval on the test split must reproduce the official score within tolerance (repro acceptance: same score, or within one std if nondeterministic seeds are documented).
  2. Write the campaign report: locked metric definition, null-floor [7], split hashes, all 9 iteration logs (accepted and rejected configs as recorded null results [6]), official test score, parameter/compute envelope, and the statement that this is the first sub-10M anchor for this metric if score ≥ 2.0, else an honest first-anchor failure report.
  3. Deliverables registered in the campaign store; mark campaign status as target-met or target-missed with the official number attached.
- measurable checkpoints: Fresh rerun of the eval command reproduces the official test score (within documented seed tolerance).; Report contains all 9 iterations' logs with numeric accept/reject decisions; zero unlogged iterations.; Campaign status emitted as target-met (score ≥ 2.0, <10M params, non-degenerate) or target-missed with the official number and gap-to-2.0 stated.
- fallback: If reproducibility fails on rerun, freeze on the deterministic-seed path, rerun once with fixed seeds, and ship the second reproducible number even if slightly lower — never ship a number that cannot be regenerated; if any iteration was not logged, reconstruct it from the compute/schedule logs before delivering and note the reconstruction in the report.

## Risks

- Undefined metric ('task: null'): score >= 2.0 is unverifiable against any cited benchmark; failing to lock the metric in iteration 1 makes every later score meaningless and burns the 9-iteration budget.
- False-positive success via degenerate/'null' strategies that score high on automatic benchmarks [7]; without an explicit anti-gating check a claimed >=2.0 may be a benchmark artifact, not a research result.
- Budget exhaustion and unreproducible claims: with 9 iterations, excessive harness rework, an unbounded compute/token envelope [25], or unreported failed runs [6] leaves the campaign unable to deliver a defensible sub-10M anchor at all.

## Review notes (planner self-critique)

**Verdict**: Not ready to execute: the campaign brief itself is underspecified (task: null), and the plan's core escape hatch — inventing its own metric and then declaring success against it — is a self-grading failure mode, not a research design.

Missing:

- No answer to the one question that determines executability: what task/metric does 'score >= 2.0' refer to? The plan proposes to 'resolve' it from the environment in iteration 1, but no source of truth is named (a config file? an operator? a hidden grader?). If the environment truly has no metric, the campaign is unrunnable, and the plan buries this escalation inside iteration 1-2 instead of flagging it as a blocker requiring human input before any iteration is spent.
- The draft is truncated mid-sentence (S5 checkpoint ends at '20-sam'); S5's checkpoint list and the entire S6 delivery stage, total iteration accounting (1+1+1+5+1+1 = 10 > max_iterations=9), and final gates are missing from the document.
- The iteration budget arithmetic contradicts the constraint: stages as described need up to 10 iterations against a budget of 9, and no stage is marked as optional or foldable.
- No quantified SOTA anywhere: all four sota entries have params: null, score: null, metric: null. The survey admits 'unknown/unknown' for every anchor, so the plan's claimed 'baseline-to-2.0 gap' in S3 cannot be interpreted — 2.0 might be trivial (already exceeded by a majority predictor) or impossible. The null-floor check in S1 exists but no decision rule is stated for what happens if the floor is at or above 2.0 (campaign is vacuous) or far above (target is unrealistic).
- No actual research numbers were fetched: the survey is a literature-theme essay (benchmarking culture, null-result sociology, PEFT surveys, general-relativity geodesics) padded around a void where benchmark numbers should be. Tiny League, RSI Bench, and AscentCore were cited only as page titles — nobody read their tables. Citing [4] (GPU/WebGL benchmark) and [15]/[16] (relativistic null geodesics) as 'outliers' is evidence the search was keyword-driven, not question-driven.
- No compute-envelope numbers: S1 says to 'fix max tokens and wall-clock now' but no values, hardware, or dataset size are stated anywhere; the <10M constraint is the only concrete budget.
- No seed/variance policy for the baseline (S3 trains one config with no stated seeds; two-seed variance only appears in S4).
- No definition of 'score' scaling for the null-floor logic: if the metric is accuracy-like (0-1), a 2.0 target is impossible; if it's unbounded (e.g., Elo-like or negative loss), 2.0 is arbitrary. The plan never sanity-checks target magnitude against metric scale — a unit-testable invariant it entirely misses.

Improvements:

- Reject self-defined metrics as a valid success condition. Rewrite S1's fallback: 'if no metric is fixed by the harness/config, the campaign cannot claim score >= 2.0; escalate to operator before burning iterations.' Do not allow the agent to instantiate metric.py and grade itself against 2.0.
- Add an S1 checkpoint arithmetic gate: 2.0 must lie strictly between the measured random/null floor and a plausibility ceiling on the chosen metric's scale; if not, escalate — this catches metric-scale absurdity (accuracy=2.0) in one line.
- Replace four null SOTA entries with fetched numeric anchors or delete them; entries with params/score/metric all null should be disallowed in review. Concretely: query Tiny League and the 887-benchmark aggregators for any reported sub-10M score, and record best-known score or 'none exists' as the gap statement.
- Fix the iteration ledger: produce an explicit table of iteration indices 1-9 mapped to stages, with S6 absorbing S5's comparison work, and move the metric lock/escalation decision to a pre-iteration-1 gate so it doesn't consume campaign budget.
- Delete irrelevant citations ([4], [15], [16], [6], [18]-[20]) and the 'benchmarking culture' essay material; run the search with the actual target question ('sub-10M parameter model achieving score X on metric Y') rather than generative keyword sweeps — the survey as written is padding that would fail review on relevance.
- State concrete compute values (dataset size, max tokens, wall-clock, hardware) in the plan before execution, not as a step to be filled in later.
- Restore the truncated S5/S6 stages and add the missing decision rule: 'if floor >= 2.0 → target vacuous, escalate; if floor < 2.0 achievable-by-majority-predictor → flag target as weak; else proceed.'

## Progress

<!-- progress:start -->
- status: **concluded** -- Conclude at best score 0.9. Target of 2.0 appears unreachable with the current architecture/metric pairing. Recommend revisiting the target definition or the metric itself: either the target assumes a different scoring normalization, or the objective requires a different model class/evaluation harness rather than hyperparameter scaling. If re-opened, try a fundamentally different lever (e.g., regularization/ensemble or metric re-weighting) only after validating the score ceiling.
- iteration: 9 / 9
- best: 0.9 (iteration 9, metric score)
- spend: {'gpu_hours': 0.09, 'usd': 0.0, 'wall_s': 34.66110625001602}

| iter | score | status |
| --- | --- | --- |
| 9 | 0.9000 | ok |
| 8 | 0.8889 | ok |
| 7 | 0.8750 | ok |
| 6 | 0.8571 | ok |
| 5 | 0.8333 | ok |
<!-- progress:end -->
## References

- [1] State-of-the-Art: The Temporal Order of Benchmarking Culture -- https://pmc.ncbi.nlm.nih.gov/articles/PMC12048445/
- [2] Still More Shades of Null: A Benchmark for Responsible ... -- https://arxiv.org/html/2409.07510v1
- [3] Benchmarking: state- of-the-art and beyond - École Polytechnique -- http://www.cmap.polytechnique.fr/~nikolaus.hansen/proceedings/2021/GECCO/companion/companion_files/p339-auger.pdf
- [4] GPU Benchmarks & Performance Tests | CZNull -- https://cznull.org/benchmarks/
- [5] State-of-the-Art: The Temporal Order of Benchmarking Culture -- https://link.springer.com/article/10.1007/s44206-025-00190-x
- [6] The state of null results white paper -- https://stories.springernature.com/the-state-of-null-results-white-paper/index.html
- [7] Cheating Automatic LLM Benchmarks: Null Models Achieve High ... -- https://arxiv.org/html/2410.07137v1
- [8] Tiny League — small models, real benchmarks -- https://tinyleague.org/
- [9] LLM Leaderboard & AI Model Benchmarks — Jan 2027 | BenchLM -- https://benchlm.ai/
- [10] Comparison of AI Models across Intelligence, Performance, and ... -- https://artificialanalysis.ai/models
- [11] Model benchmarks and leaderboards in Microsoft Foundry ... -- https://learn.microsoft.com/en-us/azure/foundry/concepts/model-benchmarks
- [12] Small LLM Performance Benchmark – Research Report - AscentCore -- https://ascentcore.com/2026/04/01/small-llm-performance-benchmark/
- [13] LLM Leaderboard - Comparison of AI models from OpenAI ... -- https://artificialanalysis.ai/leaderboards/models
- [14] RSI Bench - labs.scale.com -- https://labs.scale.com/leaderboard/rsi-bench
- [15] Efficient Computation of Null Affine Parameters - ResearchGate -- https://www.researchgate.net/publication/376628343_Efficient_Computation_of_Null_Affine_Parameters/fulltext/658190923c472d2e8e70798d/Efficient-Computation-of-Null-Affine-Parameters.pdf
- [16] Efficient Computation of Null Affine Parameters - INSPIRE -- https://inspirehep.net/literature/2182404
- [17] A Systematic Literature Review of Parameter-Efficient Fine ... -- https://arxiv.org/pdf/2504.21569
- [18] Parametric design and daylighting: A literature review -- https://www.sciencedirect.com/science/article/pii/S1364032117302150
- [19] Parameter Design - an overview | ScienceDirect Topics -- https://www.sciencedirect.com/topics/engineering/parameter-design
- [20] A study of designer approaches to parametric engineering ... -- https://link.springer.com/article/10.1007/s00163-026-00487-z
- [21] A Systematic Literature Review of Parameter-Efficient Fine ... -- https://arxiv.org/pdf/2504.21569v1
- [22] vllm/vllm/sampling_params.py at main · vllm-project/vllm -- https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py
- [23] vllm.sampling_params — vLLM -- https://docs.vllm.ai/en/v0.5.2/_modules/vllm/sampling_params.html
- [24] Engine Arguments — vLLM -- https://docs.vllm.ai/en/v0.7.2/serving/engine_args.html
- [25] Draft model selection | Inference Optimization Intermediate ... -- https://theneuralbase.com/inference-optimization/learn/intermediate/draft-model-selection/
- [26] optuna.study.Study — Optuna 5.1.0 documentation - Read the Docs -- https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html
- [27] Megatron-LM/megatron/training/arguments.py at main · NVIDIA ... -- https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/arguments.py
- [28] 3.2. Tuning the hyper-parameters of an estimator — scikit ... -- https://scikit-learn.org/stable/modules/grid_search.html


_(planner: LLM; passes: web_research, survey, analysis, planning, critique; web results: 28)_
