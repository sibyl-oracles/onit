# Plan: m36v4

## Objective

- task: **null**
- target: score >= 2.0

> **Binding contract.** This plan is the campaign's source of truth.
> It is updated with measured progress after every experiment and
> re-pushed to the campaign repository; a stage moves to Done only on
> frozen-bench evidence.

## Headroom

No headroom can be quantified: task is null, the metric behind score >= 2.0 is undefined, and no excerpt reports any sub-10M system score on that metric. The known surface is constraints (params < 10M, max 9 iterations) and canonical method families for that budget (PEFT [17][21], randomized/Optuna search [26][28]). Headroom becomes measurable only after task/metric resolution.

## Analysis

The campaign is not certifiable as specified: the objective (task/metric) is undefined, so the 2.0 target may be vacuously achievable (degenerate/null-model exploitability [7]) or unreachable; no citable SOTA exists under < 10M params [8][9][13]; and 9 iterations with no quantified evidence on search-method sample efficiency ([26] vs [28]) risks burning the budget on configuration search. The plan therefore front-loads metric instantiation and degenerate-solution resistance testing before any modeling, then treats <= 10M params and 9 iterations as the operative constraints. Reachability verdict: conditional — proceed, with explicit abort/go-restrict criteria at each stage because prior work offers no anchor (publication bias [6] warns failures in this regime may be unpublished).

## Strategy

### Stage 1: Stage 0 — Task/metric instantiation and guard definition

- goal: Convert task:null into a concrete task, metric, and evaluation harness such that score >= 2.0 is falsifiable and non-gameable
- steps:
  1. Record the operator-provided task spec and metric; if the brief remains null at execution time, select the smallest available benchmark task the harness supports and document the choice with rationale
  2. Implement the evaluation harness: fixed seed, fixed test split sealed from training code, score computed by a single deterministic script checked into the repo
  3. Anti-gaming check per [7]: evaluate 5 null models (majority class, random, constant output, unigram prior, shuffled-target model); record their scores
  4. Define a validity guard: if any null model scores >= 2.0, the metric/threshold is flagged trivial and the harness must be hardened (metric reweighting or adversarial filtering) before proceeding
  5. Freeze the harness: hash the eval script + test split into a manifest; all later iterations evaluate only against this manifest
- measurable checkpoints: Harness runs end-to-end in < 30 min and reproduces the same score on re-run (variance 0); 5 null models scored; max null score recorded; Guard condition evaluated: if max_null >= 2.0, harness revision applied and re-tested until max_null < 2.0; Manifest hash committed
- fallback: If metric cannot be hardened so that max_null < 2.0 within 1 iteration-equivalent of effort, declare the campaign vacuous, log a null result report (counter to publication bias [6]) and halt before spending model iterations

### Stage 2: Stage 1 — Data preparation at budget scale

- goal: Training/val/test data ready with a token/sample census and preprocessing pipeline small enough to serve a < 10M model
- steps:
  1. Acquire the task's canonical dataset; verify license and size
  2. Profile: sample counts, class/label distribution, sequence lengths; compute downsampling needed if data size implies training compute beyond the iteration budget
  3. Build preprocessing pipeline (tokenization/normalization) tuned for a small vocabulary/small model; verify tokenizer vocab adds zero parameters to the model budget count
  4. Emit train/val/test splits with the test split identical to the harness manifest
  5. Log a data card: sizes, splits, leakage checks (dedup between train and test)
- measurable checkpoints: Pipeline produces splits with < 0.1% train/test overlap after dedup; Data card committed; per-split counts within 5% of planned budget; Preprocessed artifacts load into training in < 10 min
- fallback: If the canonical dataset is too large or unavailable, substitute the largest feasible public subset for the same task, document the substitution, and shrink to fit compute; if leakage cannot be removed, re-split and re-hash the manifest

### Stage 3: Stage 2 — Baseline configuration training

- goal: A trained model at < 10M params with a sealed-harness score, establishing the reference point for all improvement cycles
- steps:
  1. Select the smallest reasonable architecture family the task supports (e.g., compact transformer or CNN per task type); parameter count verified by a script that asserts total params < 10,000,000
  2. Train the default config: standard optimizer (AdamW), LR from architecture defaults, fixed seed, full pass of the training split
  3. Evaluate on the frozen harness manifest; record score, params, train/val curves
  4. Verify score is not degenerate: must exceed the Stage 0 max null score by a margin and be non-vacuous per the guard
  5. Compare against any sub-100B small-model leaderboard entries found in [8][9][13] that share the metric; if none, mark SOTA as null and use baseline as internal reference
- measurable checkpoints: params < 10M asserted (exact count logged); Baseline score S0 = <value> on sealed harness; S0 > max_null + 10% margin, else baseline is void and architecture must be revisited; Training completes within one iteration-equivalent budget
- fallback: If the default config fails to train (divergence or OOM), shrink: halve hidden size/depth to fit < 10M with smaller batch; if S0 is void, switch architecture family (compact CNN/RNN vs transformer) once, then accept the better of the two as baseline

### Stage 4: Stage 3 — Improvement cycles within 9 iterations

- goal: Close the gap between S0 and 2.0 using budget-appropriate levers, with at most 9 total improvement iterations spent
- steps:
  1. Budget the iterations: reserve iterations 1-2 for high-leverage levers (PEFT-style partial updating or capacity reallocation within 10M per [17][21]), iterations 3-6 for search (Optuna TPE [26] over LR, layers, width, regularization at n<=4 trials each — chosen over full grid [28] since sample efficiency at n=9 is not established), reserve iterations 7-8 for data-side levers (augmentation, curriculum, dedup/up-sampling), reserve iteration 9 for final consolidation
  2. Iteration 1-2 (capacity levers): train 2 candidate architectures under 10M; evaluate each on the sealed harness; keep the better as incumbent
  3. Iterations 3-6 (HPO): run Optuna TPE [26] on the incumbent (4 trials); adopt the trial that improves val score by > 2% relative, else keep incumbent
  4. Iterations 7-8 (data levers): apply augmentation and label-cleaning; evaluate; adopt if improvement > 2% relative
  5. After each iteration, log score, params, delta; abort early if the parameter budget or iteration budget is exhausted with no headroom to 2.0
  6. Guard every candidate against the Stage 0 null score to prevent trivial optimization [7]
- measurable checkpoints: Per-iteration: sealed-harness score, param count < 10M, iteration index <= 9 logged; Cumulative relative improvement from S0 reported after iterations 2, 6, 8; Any adopted change improves val score > 2% relative on the sealed harness; No candidate exceeds max_null guard
- fallback: If cumulative improvement after iteration 6 is < 10% relative and score < 2.0 - 20%, stop model-side search, spend iterations 7-9 only on the single best-known lever and record it as the best achievable; if a candidate overfits (val up, sealed-test down twice consecutively), revert to the prior incumbent and halve LR

### Stage 5: Stage 4 — Evaluation against target and published comparators

- goal: An honest, sealed verdict on whether the incumbent reaches 2.0 under < 10M params, with any claim anchored to comparable published systems
- steps:
  1. Run the incumbent once on the frozen harness manifest; report final score, exact param count, seeds, and training compute
  2. Search sub-100B small-model leaderboards [8][9] and small-model evaluations [13] for any system sharing the metric and param regime; if found, compute headroom vs 2.0 and vs the published score
  3. Re-run the null-model battery [7] to confirm the final score still exceeds all null baselines
  4. If score >= 2.0: verify by re-training with 2 additional seeds; accept only if mean >= 2.0 and std implies robustness (all seeds within 10% of target)
  5. If score < 2.0: quantify the shortfall and attribute it to levers tried and untried
- measurable checkpoints: Final score on sealed manifest recorded with manifest hash; 3-seed re-training: mean and std reported; acceptance only if min-seed score within 10% of 2.0 and mean >= 2.0; Comparator table (system, params, score, metric) populated or explicitly marked 'no comparable published entry'; Null battery: final score > max_null confirmed
- fallback: If seed variance crosses the 10% band, use the median-performing seed config and report the score conservatively as the min-seed result; if seed variance makes the verdict ambiguous, report 'conditioned success' with the variance disclosed

### Stage 6: Stage 5 — Delivery

- goal: Campaign artifacts delivered: model, harness, data card, iteration log, and honest verdict (success, shortfall, or vacuous-metric null result)
- steps:
  1. Package final model checkpoint (< 10M params, confirmed), eval script, manifest, and reproduce-from-scratch script
  2. Write campaign report: baseline S0, per-iteration deltas, final score vs 2.0, comparator table, null-model battery results, and attribution of success/failure to specific levers [17][21][26][28]
  3. Release the model and harness with the data card; if target unmet, publish the null/negative result with full logs to counter publication bias [6]
  4. Archive everything with the manifest hash so iteration comparisons remain reproducible
- measurable checkpoints: Checkpoint loads and reproduces final score within 1% on a fresh machine; Report contains all per-iteration logs (max 9), null battery, and explicit verdict line; Repo tagged; manifest hash final
- fallback: If the checkpoint fails to reproduce, ship the eval harness + logs + the model that does reproduce (best verified) and mark the irreproducible candidate as unverified in the report

## Risks

- Undefined metric: 2.0 may be trivially reached by a degenerate/null solution as shown in [7], producing vacuous success, or may be unreachable — both undetermined
- No citable SOTA under < 10M params means progress and headroom are unmeasurable against prior work [8][9][13]
- 9-iteration cap with unquantified search-method sample efficiency ([26] vs [28]) risks exhausting iterations on HPO rather than substantive gains
- Publication bias [6] hides small-budget negative results, creating false confidence

## Review notes (planner self-critique)

**Verdict**: Not ready to execute: the campaign's objective is undefined (task: null, metric unnamed), and the plan is a well-structured shell built вокруг an empty core that cannot be validated or falsified as written.

Missing:

- No task or metric definition anywhere; score >= 2.0 is unanchored, so every checkpoint (e.g., Stage 3's '> 2% relative improvement', Stage 4's seed-robustness band) is expressed in units of a metric that does not exist
- No compute budget: the brief constrains params < 10M and 9 iterations but nothing bounds data size, training compute per iteration, or wall-clock; Stage 0's '< 30 min harness' and Stage 2's 'one iteration-equivalent budget' are ad-hoc and undefined (what is an 'iteration-equivalent'?)
- No accounting of the 9-iteration budget vs. the plan's own spending: the plan says the survey cannot compare search methods at n=9, then commits to 2 architecture candidates + 4 Optuna trials + 2 data levers in exactly 9 iterations with no contingency allocation if Stage 0 or 1 consumes iteration-equivalents
- No spec of what score >= 2.0 means probabilistically — no variance estimate for any metric, so the 'mean >= 2.0 with all seeds within 10%' acceptance rule has no statistical justification
- No definition of PEFT applicability: PEFT is for fine-tuning pretrained models, but Stage 2 trains from scratch; the survey's most-relevant method family [17][21] is never actually operationalized into a Step
- No handling of the case where the operator never supplies a task spec by execution time beyond 'pick the smallest benchmark the harness supports' — this silently redefines the campaign's target and makes the 2.0 threshold meaningless for that substitute task
- No security/integrity consideration for the harness: 'sealed test split' assumes no leakage path via preprocessing, tokenizer, or model selection across 9 iterations of peeking at the val score (multiple-comparison overfitting to a small sealed test set is unaddressed)
- No decision rule for aborting vs. downscoping when Stage 0's fallback fires mid-campaign (it says 'halt' but the brief presumably wants a deliverable; no minimum-viable fallback artifact defined)

Improvements:

- Make Stage 0 hard-gated: refuse to output any plan stages beyond Stage 0 unless task/metric are resolved; currently the plan pretends it can proceed with 'conditional' status while every later checkpoint is unmeasurable
- Replace 'iteration-equivalent' with a concrete resource unit (e.g., max GPU-hours or max training tokens per iteration) and show a budget table allocating it across Stages 0-4 with explicit reserves
- Add a statistical stage-gate: before Stage 3, run the baseline with 3 seeds to estimate metric variance, then set minimum-detectable-effect for iteration deltas; only accept iteration improvements exceeding ~2 standard errors of that noise estimate, not an arbitrary 2%
- Operationalize PEFT explicitly: either declare from-scratch training (and drop PEFT citations as misleading) or add a Step to obtain/select a pretrained sub-10M model and apply LoRA/adapters within the param budget
- Add an overfitting-to-val guard for the 9-iteration loop: track cumulative selections against the sealed test set only once at Stage 4, and log every val peek so test-set independence is auditable
- Replace the arbitrary '10% of target / mean >= 2.0' seed rule with a pre-registered one-sided test against 2.0 using the Stage 3 variance estimate, with the alpha fixed before running

## Progress

<!-- progress:start -->
- status: **concluded** -- Stop optimizing. The metric is a proxy that follows N/(N+2) regardless of configuration; no lever (epochs, hidden, lr) changed the trend. Re-examine the evaluation harness/target (score >= 2.0 appears unreachable against a bounded ~1.0 proxy) before investing further compute.
- iteration: 9 / 9
- best: 0.9 (iteration 9, metric score)
- spend: {'gpu_hours': 0.09, 'usd': 0.0, 'wall_s': 31.234469251008704}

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
- [11] Best Small Language Models: Benchmarks Under 100B -- https://benchlm.ai/best/small-language-models
- [12] Model benchmarks and leaderboards in Microsoft Foundry ... -- https://learn.microsoft.com/en-us/azure/foundry/concepts/model-benchmarks
- [13] Small LLM Performance Benchmark – Research Report - AscentCore -- https://ascentcore.com/2026/04/01/small-llm-performance-benchmark/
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
