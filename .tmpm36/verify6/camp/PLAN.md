# Plan: m36v6

## Objective

- task: **null**
- target: score >= 2.0

> **Binding contract.** This plan is the campaign's source of truth.
> It is updated with measured progress after every experiment and
> re-pushed to the campaign repository; a stage moves to Done only on
> frozen-bench evidence.

## Headroom

Undefined headroom: no cited system achieves a 2.0 score on the campaign's (undefined) task under <10M parameters, so headroom cannot be quantified from the literature; the plan must first pin down task/metric/datapath in Stage 0 and treat the 2.0 target as an absolute threshold on a fixed evaluation harness validated for non-gaming [1-3][9][11].

## Analysis

Feasibility is indeterminate as specified: task=null and an undefined metric mean no baseline exists to interpret 2.0 against. The <10M constraint and 10-iteration budget are workable if the harness, data, and search protocol are fixed up front (hard <10M filter with zero score on violation [25][31]; ~2 random-seed iterations (~15-20% of budget) before guided search [26][32]; one frozen evaluation configuration across all 10 iterations [9][11]; a held-out anti-gaming check given demonstrably gameable auto-metrics [1-3]; and multi-seed or large-n evaluation because small-n scores carry wide intervals [12]). If Stage 0 resolves the metric as auto-annotated or the n too small to resolve a ~2.0-scale difference, the campaign must either switch to a leakage-free held-out protocol or declare 2.0 statistically unresolvable. Main risks: gamed/spurious metric, non-comparable iterations, budget exhaustion (only ~8 effective guided trials), and no external baseline for sub-10M models.

## Strategy

### Stage 1: Stage 0: Resolve task, metric, and data path

- goal: A written, executable problem statement: exact task, exact metric definition that 2.0 maps onto, train/validation/holdout splits, and a <10M-feasible model family, before any iteration is spent.
- steps:
  1. Inspect the campaign artifact/task source to extract the task definition, data files, and scoring function (including whether scoring is auto-annotated or human/programmatic).
  2. Fix the metric definition verbatim and write a reimplementation of the scorer; assert agreement with the reference scorer on >=100 sample outputs.
  3. Classify metric gameability: run a null model (constant output) and a constant-output-plus-trivial-prefix variant through the scorer [1-3]; if a null model scores >=1.5 (75% of target), flag the metric as weak and designate a manual/holdout verification gate.
  4. Estimate statistical resolution: compute the 95% interval of the metric at the available n [12]; if the interval exceeds 20% of the 2.0 threshold (i.e. >±0.4), enlarge n (more items or 3+ seeds per evaluation) until it is <=±0.4.
  5. Choose 2-3 candidate architectures with <10M trainable params feasible for the task (e.g., small transformer/CNN sized 1-8M) and confirm each instantiates without OOM on available hardware.
- measurable checkpoints: Scorer agreement >=99% with reference scorer on the audit set (~100 outputs).; Null-model score <1.5 on the primary metric, else metric flagged weak and holdout gate mandatory.; Eval 95% interval <=±0.4 at chosen n and seeds.; All candidate architectures verified <10,000,000 trainable parameters.
- fallback: If task/scorer cannot be extracted programmatically, halt before spending iterations and return a stage-0 failure report specifying exactly what was missing (task, data, scorer), rather than searching against a guessed metric.

### Stage 2: Stage 1: Data preparation and fixed harness

- goal: A frozen preprocessing pipeline and evaluation harness such that every subsequent iteration's score is comparable and leakage-free.
- steps:
  1. Build train/validation/test-holdout splits; holdout is excluded from any iteration-time querying and used only for final verification (guards against optimizer-side leakage/gaming [9]).
  2. Freeze preprocessing (tokenizer/normalization/augmentation) in a single versioned pipeline script; hash pipeline config and record it in every iteration log.
  3. Freeze the evaluation configuration: one prompt format, fixed example count, fixed decoding parameters, fixed answer extraction regex [9][11] — identical for all 10 iterations.
  4. Publish the parameter-budget checker: script that counts trainable parameters and returns score=0 on >=10M [25][31].
  5. Smoke test: train the smallest candidate (e.g., ~1-2M) for 1 epoch end-to-end and score it, confirming pipeline, scorer, and budget checker run without intervention.
- measurable checkpoints: Single end-to-end smoke run completes and produces a score with recorded pipeline+eval config hashes.; Config hashes of harness identical across a repeated run of the same checkpoint (determinism, or bounded determinism with documented seed).; Budget checker verified: artificially inflated model (>10M) scores 0.; Holdout fully isolated: no iteration-log write access.
- fallback: If determinism fails (data-order/hash instability), pin seeds and reduce nondeterministic ops to a documented tolerance; if preprocessing cannot be frozen in this stage, freeze it at iteration 1 and never touch it again, noting any change invalidates prior scores.

### Stage 3: Stage 2: Baseline under the constraint

- goal: A reproducible sub-10M baseline score on the fixed harness that anchors the 2.0 target — i.e., the campaign now knows how far 2.0 is.
- steps:
  1. Train the mid-size candidate (~3-5M params) with a standard, cited-consistent baseline recipe (conventional training hyperparameters, no tricks) for the fixed epoch/step budget within one iteration slot.
  2. Apply the hard <10M filter via the budget checker; record params and score [25][31].
  3. Evaluate on the fixed harness (frozen decode/extraction [9][11]); evaluate on holdout separately for verification but do not optimize against it.
  4. Compute the gap: target 2.0 minus baseline score; classify as (a) already >=2.0, (b) small gap <=20% of threshold, or (c) large gap >20% of threshold — this determines Stage 3 intensity.
- measurable checkpoints: Baseline train/eval run completes within one iteration slot with params <10M recorded by checker.; Baseline score reported with its 95% interval at the stage-0 n/seed protocol [12].; Gap-to-target classification documented with a decision line recorded before Stage 3 begins.
- fallback: If baseline is far below 2.0 (gap >60% of threshold) and scaling within <10M cannot plausibly close it (parameter headroom exhausted), reclassify target feasibility, shrink scope to 'best sub-10M score within budget' and continue optimizing frontier-best rather than blocking; if baseline already >=2.0 with non-gamed holdout verification, skip Stage 3 search and spend remaining iterations on robustness/verification only.

### Stage 4: Stage 3: Iteration budget 1-2 — random seed configs

- goal: Two random-seed trials over the config space to warm up search [26][32], establishing score variance across seeds.
- steps:
  1. Define the search space explicitly before sampling: architectures (1, 3, 7M), learning rate (log-uniform 1e-4 to 1e-2), depth/width ratios, regularization, within fixed epoch budget.
  2. Run 2 uniformly random configs from the space, each trained and scored on the frozen harness [9][11].
  3. Record per-config: params (checker-verified), metric, 95% interval, wallclock [12].
  4. Update the gap classification using the best random result.
- measurable checkpoints: Exactly 2 random configs trained, scored, logged with full config hashes; 0 constraint violations.; Seed-to-seed score spread measured and compared with the ±0.4 resolution budget; search-space prior updated accordingly.; Best random score documented as warmup frontier for the guided phase.
- fallback: If either trial crashes or violates <10M, its recorded score is 0 per the constraint handling convention [25][31] and one replacement random draw is taken from the remaining iteration budget, keeping guided-phase trials >=7; if spread across seeds exceeds ±0.4, force 3-seed averaging for all later evaluations and shrink the search space accordingly.

### Stage 5: Stage 4: Iteration budget 3-6 — guided improvement cycles

- goal: Best score pushed toward >=2.0 using the remaining ~4 trials with a model-guided selection (fit a simple GP/random-forest surrogate or greedy around best config), each accepted or rejected on the frozen harness.
- steps:
  1. Fit a surrogate (GP or random forest) on the 3 logged trials ([26][32] style); propose config for iteration 3.
  2. Execute iteration 3: train, budget-check (<10M, else score 0 [25][31]), score on frozen harness; log.
  3. Iteration 4: propose from surrogate posterior; additionally, apply the single highest-evidence lever for small models, e.g., increased effective capacity via regularization-tuned depth/width or task-appropriate pretraining initialization if a compatible small checkpoint exists [9]; score and log.
  4. Iteration 5: greedy local refinement around the best-so-far config (one hyperparameter perturbed at a time from the incumbent, per DSE-loop practice with an early-stop patience rule [27]).
  5. Iteration 6: final surrogate-guided candidate; after each iteration apply the accept/reject rule: keep incumbent if new score is not better beyond the ±0.4 resolution interval [12].
  6. After every accepted improvement, run the gameability check: verify output diversity (null-model comparison [1-3]) and holdout agreement within resolution of validation score.
- measurable checkpoints: 4 guided trials completed with logged configs, params, scores, and 95% intervals; zero silent constraint violations.; Improvement monotonicity of incumbent best (only accepted-on-evidence updates) documented per iteration.; If best score >=2.0 at any point: trigger holdout verification within the same iteration rather than spending further search budget.
- fallback: Patience rule: if 2 consecutive guided trials add no improvement beyond the resolution interval [12][27], stop search early rather than exhaust the budget; reserve any unused trials; if the incumbent regresses, permanently revert to the last verified best config and its artifacts.

### Stage 6: Stage 7 (iteration 7-8): Consolidation and best-config retrain

- goal: Best config retrained with seeds to produce a verified artifact whose score meets or approaches 2.0 with confidence intervals.
- steps:
  1. Retrain the incumbent best config with 3 fixed seeds; average and report mean score with 95% interval [12].
  2. If mean <2.0 but interval overlaps 2.0: run one extra targeted lever from the reserved budget (e.g., longest-viable training schedule or one capacity adjustment still <10M) and re-score.
  3. Run the full anti-gaming battery on the consolidated model: null-model score comparison [1-3], output-similarity check vs. the null baseline, holdout evaluation.
- measurable checkpoints: Consolidated artifact: params <10M verified, mean score and 95% interval recorded.; Null-model score remains <75% of the campaign model's score (gameability margin).; Holdout score within one resolution interval of validation score (no gaming/leakage signal).
- fallback: If consolidation score regresses from the single-run best beyond the interval, deliver the original best single artifact with its interval and an explicit reproducibility caveat; if the anti-gaming battery fails, the score is rejected as an artifact and the campaign reports the honest verified score plus the failure mode.

### Stage 7: Stage 8: Final evaluation and delivery

- goal: A delivered artifact pack: model checkpoint (<10M), frozen pipeline/harness configs, iteration logs, final verified score vs. 2.0, and an explicit claim statement.
- steps:
  1. Final one-time holdout evaluation scored by both the reference scorer and the reimplemented scorer [Stage 0]; report both and their agreement.
  2. Write the claim: 'score X (95% interval Y) on metric M vs target 2.0 under params P (<10M), with anti-gaming verification status' — claim >=2.0 only if the interval lower bound is >=2.0; otherwise claim 'approaches 2.0 within resolution'.
  3. Assemble delivery: checkpoint, config hashes, budget-checker report, all iteration logs, gap classification history, and risks realized.
  4. Post-delivery note: whether the 2.0 target was resolvable at the chosen n [12] and whether the metric family was vulnerable to null-model gaming [1-3], so the next campaign starts from a defined baseline.
- measurable checkpoints: Reference-vs-reimplementation scorer agreement >=99% on final outputs.; Declared claim strictly follows the interval rule (lower bound >=2.0 or 'unresolved/approaches').; Delivery pack contains: checkpoint, param report <10M, harness config hashes, per-iteration log with 10/10 budget accounted (incl. any reserved/unused), and final claim.
- fallback: If the final score misses 2.0 at delivery, deliver the verified best artifact with the explicit gap statement (best score, interval, and the identified binding constraint: undefined metric resolution, param ceiling, or exhausted budget) rather than reporting an unverifiable >=2.0 claim.

## Risks

- Task and metric undefined: 2.0 may be trivial, unreachable, or meaningless until Stage 0 establishes task/metric/baseline.
- Auto-annotated metrics are gameable by constant outputs with adversarial prefixes [1-3]; a >=2.0 score could be an annotation artifact, so every accepted score must pass a holdout/manual-verification check.
- Small evaluation sets give wide 95% intervals (~±7.5 points at n=164 [12]); 2.0-vs-baseline may be statistically unresolvable within the budget — mitigate by enlarging n or multi-seed averaging.
- Prompt format, extraction, and decoding choices swing scores by points [9][11]; any variation across iterations conflates search progress with harness noise.
- Only 10 iterations: after a 2-iteration random warmup [26], ~8 guided trials remain, insufficient to approach a frontier beyond incremental gains; early stopping and shrink-to-fit fallbacks are mandatory.

## Review notes (planner self-critique)

**Verdict**: No - the draft is commendably honest about the task=null problem, but it is unfinished (Stage 4/truncated mid-sentence), spends too much of its budget on meta-work, commits iterations to a search whose search space is pure guesswork, and never says what a successful iteration or the final deliverable actually is.

Missing:

- The document is truncated: Stage 4 cuts off mid-step, and Stages 5+ (remaining iterations, final holdout verification, reporting) are absent - the plan literally has no ending.
- No definition of what one 'iteration' consumes or costs: does an iteration include training from scratch, how many steps/epochs, what wallclock/hardware budget? Without this, '10 iterations' is unverifiable.
- Total parameter count claim is hand-waved: the plan counts 'trainable params' <=10M but never states the model, dataset size, or whether training from scratch in <10 iterations is even plausible for a transformer on real data (e.g. 1-7M params trained in one iteration slot may not reach any meaningful score).
- The target metric is assumed to be a continuous ~2.0 scale but the thresholds built into checkpoints (null model <1.5, interval <=±0.4, gap >60%) are all arbitrated against an undefined metric - these constants are not justified and would not survive review.
- No plan for what happens if Stage 0 cannot resolve the task: the fallback says 'halt and report failure', which means the entire 10-iteration campaign can be burned on zero iterations of actual work - no escalation path or requester query is specified.
- Surrogate modeling on 3-5 data points (a GP/random forest over 3 trials, then 4 guided trials) is statistically meaningless; the plan dresses up 4 greedy tries as principled Bayesian optimization.
- No compute/hardware spec, no seed/determinism policy beyond 'pin seeds', no data provenance check (Is the dataset licensed? Is there any data at all if task is null?).
- No definition of the final artifact the campaign delivers: best model? weights? report? reproducibility package? Nothing is committed.
- sota entries list 'No system for campaign's stated task' with score 2.0 and source null - a placeholder masquerading as a citation that would immediately fail review.
- Several SOTA sources are not literature (a LinkedIn post, two personal GitHub pages); no peer-reviewed citation backs the central anti-gaming claim.

Improvements:

- Complete the document: add Stage 5 (final holdout verification + anti-gaming audit), Stage 6 (reporting/deliverable spec), and an explicit iteration-cost model (steps per iteration, wallclock, hardware) before calling this executable.
- Replace 'halt and report failure' in Stage 0 with a concrete escalation: define the exact question sent back to the campaign owner, a timeout, and a pre-registered default task/metric assumption that lets work continue if no answer arrives.
- Merge or drop stages so the campaign spends <=2 iterations on setup: currently Stages 0-2 could consume 3+ of 10 iterations' slots with no score produced; State explicitly how many of the 10 iterations Stages 0-2 consume.
- Replace the 4-trial surrogate with honest greedy/local search: with n<=8 effective trials a GP is decorative; specify 1-D sweeps from the incumbent baseline instead and justify it as such.
- Justify or parameterize every hardcoded threshold (1.5, ±0.4, 60%, 20%) as a function of the actual metric scale once Stage 0 resolves it, or mark them as provisional placeholders to be revised - do not present invented constants as checkpoints.
- Remove the placeholder 'No system for campaign's stated task, score: 2.0' from sota and replace LinkedIn/blog sources with the underlying papers; if a claim has no primary source, delete it.
- Add a Stage-2 'kill criterion' with numbers: the fallback triggers at gap >60%, but never states what evidence would justify declaring 2.0 unreachable vs. continuing - specify the decision rule.
- Add a final-verification protocol section: heldout evaluation run exactly once, multi-seed best-config reruns, and a written statement distinguishing 'score >=2.0 on primary metric' from 'capability demonstrated' given the documented gaming literature.

## Progress

<!-- progress:start -->
- status: **running** -- plan published; iterating (PLAN.md is the binding contract)
- iteration: 7 / 10
- best: 0.8571428571428571 (iteration 6, metric score)
- spend: {'gpu_hours': 0.060000000000000005, 'usd': 0.0, 'wall_s': 21.611637917958433}

| iter | score | status |
| --- | --- | --- |
| 7 | - | running |
| 6 | 0.8571 | ok |
| 5 | 0.8333 | ok |
| 4 | 0.8000 | ok |
| 3 | 0.7500 | ok |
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
