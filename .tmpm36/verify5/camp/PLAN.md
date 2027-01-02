# Plan: m36v5

## Objective

- task: **null**
- target: score >= 2.0

> **Binding contract.** This plan is the campaign's source of truth.
> It is updated with measured progress after every experiment and
> re-pushed to the campaign repository; a stage moves to Done only on
> frozen-bench evidence.

## Headroom

No verified state of the art exists for this campaign: the task field is null, no cited excerpt reports any system under 10M parameters or any numeric score of 2.0 on any metric [11] is the closest constraint at <100B, and [25]'s scale findings are ~3 orders of magnitude above the envelope. Headroom is therefore undefined, not merely unmet; the campaign must instantiate the task, benchmark, and score scale before any headroom claim is meaningful.

## Analysis

Conditionally feasible but currently ungrounded. The binding constraint is the undefined task definition, not the <10M parameter budget (generous for many small-scale tasks) or the 9-iteration budget (adequate for a narrowed Optuna [26]/randomized [28] search over parameter-efficient designs [17]). The campaign can reach score >= 2.0 only if the score scale and benchmark are defined externally or fixed explicitly with methodological safeguards: null models can score high on automatic benchmarks [7], benchmark selection is prone to documented pathology [1], [3], [5], and no sub-10M precedent exists to anchor expectations. Dominant failure mode is scoring success on a benchmark that does not measure the intended capability.

## Strategy

### Stage 1: Stage 0: Fix the measurement frame

- goal: Task, benchmark, metric, and score scale for 'score >= 2.0' are explicitly defined and frozen; the campaign is falsifiable.
- steps:
  1. Inspect the campaign runtime for hidden task configuration (task field is null; check for bundled data, graders, or a harness-provided benchmark before assuming none).
  2. If no external task is found, fix one in writing: choose a small-scale supervised task (e.g., fine-grained text classification) with a public dataset, an ordinal/continuous metric where 2.0 is a meaningful score (e.g., 0-5 continuous score, or accuracy scaled to a defined 0-4 scale), and document the definition verbatim in the campaign log.
  3. Write a null-model reference (majority class, permutation baseline) per [7] to establish what a hollow score looks like on the chosen benchmark.
  4. Freeze: dataset, train/val/test split, metric code, scoring script, and the null-model scores, each hash-stamped in the log.
- measurable checkpoints: A one-page spec exists naming task, dataset, split, metric with formula, and score scale; the scoring script runs end-to-end and reproduces the null-model score exactly on a second execution.; Null-model score recorded; target 2.0 is shown to exceed the null score (if not, target is meaningless and campaign must escalate).
- fallback: If no external task can be found or fixed with a defensible 2.0-relevant metric, halt the campaign and report 'blocked: unverifiable target' rather than optimizing an arbitrary benchmark [1], [3]

### Stage 2: Stage 1: Baseline under the envelope

- goal: Baseline model (<10M params) trains stably and provides the score floor to beat across remaining iterations.
- steps:
  1. Train the smallest standard architecture that fits: e.g., a small transformer or CNN/MLP under 10M params, verified by an exact parameter count (state_dict numel), per the resource-constrained framing [17].
  2. Train with fixed seed and default hyperparameters on the frozen split; record val/test score, training steps, wall-clock, and params.
  3. Validate inference with vLLM [24] or plain PyTorch so scoring is reproducible; hash the checkpoint.
- measurable checkpoints: Param count < 10M verified programmatically; baseline score reported with two seeds differing by < 5% relative; training completes in < 1 iteration-equivalent of budget (<= 1/4 of the 9-iteration compute allowance).
- fallback: If training diverges or exceeds budget, shrink hidden size/depth to fit the constraint, retrain once; if still failing, reduce to a linear probe to at least anchor the floor

### Stage 3: Stage 2: Exploitation cycle (iterations 1-5)

- goal: Close the gap between baseline and 2.0 via narrowed hyperparameter search per iteration.
- steps:
  1. Narrow the search space a priori to <= 4 axes (lr, hidden size, dropout, data augmentation), based on Stage 1 sensitivity reasoning; use Optuna TPE [26] or randomized search [28] explicitly because 9 iterations is tight.
  2. Per iteration: propose config, train, log score + params + seed, prune configs that exceed 10M params before training.
  3. Re-validate the best score with the null-model comparison from Stage 0 each iteration to guard against artifact gains [7].
  4. Keep a running leaderboard; never delete failed configs (report null results honestly per [6]).
- measurable checkpoints: After iteration 3, score improves over baseline measurably (>= 10% of the baseline-to-2.0 gap); after iteration 5, >= 50% of gap closed; every accepted config has params < 10M verified in the log.; Each iteration's delta and remaining-gap is logged; search does not revisit duplicates.
- fallback: If iteration 5 shows < 50% of gap closed, switch from exploitation to architecture change (Stage 3) one iteration early; if score gains are within seed noise, declare search exhausted and skip to Stage 4

### Stage 4: Stage 3: Architecture escalation (iterations 6-7)

- goal: If exploitation plateaued, test one parameter-efficient structural change (e.g., depth-vs-width rebalance, parameter sharing, low-rank factors per PEFT principles [17]) rather than more hyperparameter tweaks.
- steps:
  1. Select the single highest-expected-value structural change justified by Stage 1/2 logs; implement, parameter-check, train.
  2. Evaluate with same frozen scoring; compare to the Stage 2 leaderboard at equal params.
  3. Reserve iteration 7 for the better of the two Stage 3 variants retrained with the best Stage 2 hyperparameters.
- measurable checkpoints: At least one Stage 3 candidate trains within budget; iteration 7 score >= Stage 2 best or a documented reason it underperforms.; Total campaign params per candidate < 10M, verified each time.
- fallback: If structural change underperforms, revert to Stage 2 best config; parameter-efficient tricks that fail at this scale are reported as non-transfer findings [17], [25]

### Stage 5: Stage 4: Verification and anti-artifact audit (iteration 8)

- goal: Best score survives independent scrutiny: it beats null models [7], holds across seeds, and is not a benchmark artifact [1], [3].
- steps:
  1. Retrain the best config with 3 fresh seeds; report mean and spread.
  2. Run null-model suite on the test split; require the campaign score to exceed all null scores by a documented margin.
  3. Spot-check per-example predictions for leakage or degenerate outputs; verify no test data was used in any selection decision.
- measurable checkpoints: Mean score over 3 seeds, with spread < 5% relative; score >= 2.0 on the frozen metric; null-model margin documented; leakage audit clean.
- fallback: If score < 2.0 after audit, report the honest final score with null-model context; if the audit finds leakage/artifact, discard the contaminated config and fall back to the highest clean leaderboard score

### Stage 6: Stage 5: Delivery (iteration 9)

- goal: Reproducible final artifact: model, scoring script, spec, and honest results report.
- steps:
  1. Package: final checkpoint (<10M params), scoring script, Stage 0 spec, full iteration log including all null results [6], and parameter counts.
  2. Write the report with the survey's methodological caveats attached [1], [3], [5], [7]; state clearly whether 2.0 was reached and against what measurement frame.
  3. Tag and hash all artifacts for verification.
- measurable checkpoints: Artifact runs from a clean checkout and reproduces the reported score within seed variance; report includes null-model comparison, seed spread, and explicit params count < 10M.
- fallback: If packaging fails reproducibility, re-run scoring from the hash-stamped checkpoint and correct the report before delivery; never deliver an unreproducible score

## Risks

- Undefined task/metric: 'score >= 2.0' is unfalsifiable until task, benchmark, and score scale are fixed; iterations may optimize an arbitrary self-chosen benchmark, making the result unverifiable.
- Benchmark-validity risk: null models achieve high automatic-benchmark scores [7] and benchmark methodology is error-prone [1], [3], [5]; a hit may be an artifact rather than capability.
- No cited sub-10M precedent: PEFT findings [17], [21] and scaling trade-offs [25] may not transfer to the 10M envelope, so there is no literature-grounded lower bound on achievable score.
- Tight search budget: 9 iterations is insufficient for meaningful search unless the space is narrowed a priori; Optuna [26] and randomized search [28] help but do not guarantee convergence.
- Task-selection gaming: an autonomous campaign with no external task may drift toward benchmarks that score easily within the parameter budget, producing inflated but hollow results.

## Review notes (planner self-critique)

**Verdict**: Not ready to execute: it is a well-structured plan for a campaign whose task, metric, and score scale are undefined, so even a flawless run could produce an unverifiable or gamed result.

Missing:

- The task field is null and the plan's fallback (pick 'fine-grained text classification' with a metric where 2.0 is meaningful) is a self-chosen benchmark with no external validation that 2.0 is achievable, meaningful, or standard on it — the plan never checks whether ANY published result on the chosen dataset scores in the 2.0 range.
- No compute budget is defined: 'iteration-equivalent', '1/4 of the 9-iteration compute allowance', and wall-clock checkpoints are all referenced but no actual compute unit (GPU-hours, steps, tokens) is ever specified, so Stage 1's checkpoint is unfalsifiable.
- No data or training budget: dataset size, training steps, hardware, and whether inference must fit in vLLM (which has its own minimum-footprint constraints for tiny models) are unaddressed; vLLM may not even serve a <10M-param model cleanly.
- Seed-variance handling is inconsistent: Stage 1 runs 'two seeds', Stage 4 runs three, and the '< 5% relative spread' criterion is declared without justification or a definition of relative spread (of the gap? of the score? near a score of 2.0 a 5% relative threshold is 0.1 — is that meaningful on the chosen scale?).
- Test-set reuse: Stage 2 evaluates 'best score' per iteration and the fallback references the 'highest clean leaderboard score' on the frozen test split; with 5+ selection decisions against one test set, no held-out final check exists beyond a leakage spot-check.
- The survey cites 28 references but the reference list (titles, IDs, sources) is not in the document, so [7], [17], [25] etc. are unverifiable citations.
- No abort/escalation criteria if Stage 0 finds a harness-grader but it conflicts with the <10M constraint or the 2.0 target (e.g., metric is 0-1 accuracy where 2.0 is impossible — the plan assumes an ordinal scale without checking).
- Quantization is never discussed despite [24] and [13] being cited; if 'parameter count' is the constraint, quantized-weight or weight-sharing tricks could trivially game it, and the plan has no rule on whether 'parameters' means trained floats, stored bytes, or active params.

Improvements:

- Add a Stage 0 gate decision rule: search the runtime for a grader first; if none, the ONLY legitimate move is to halt and report 'blocked: task:null' — do not invent a task, because a self-chosen task + self-chosen metric + self-chosen target makes 'score >= 2.0' a tautology risk; at minimum require the chosen benchmark to have a published score table where similar-scale systems are listed.
- Define the compute envelope numerically before Stage 1 (e.g., total training steps or GPU-seconds across all 9 iterations) and restate every budget checkpoint against that number.
- Split the data three ways with a locked final test set used exactly once in Stage 4, and make Stage 2/3 selection depend only on validation scores — the plan currently blurs this.
- Fix parameters accounting: state the exact counting rule (state_dict numel in float32, excluding buffers/norms or not) and add an anti-gaming check that the checkpoint is not quantized/pruned after counting.
- Replace the '< 5% relative spread' seeds criterion with an absolute threshold tied to the metric's scale and a t-test or min-margin rule (score must exceed 2.0 by more than the max seed spread).
- Cut survey fat: references [4], [15], [16], [18], [19], [20], [27], [12], [10], [14] contribute nothing to the plan and are admitted irrelevant or off-scale; trim to the ~8 refs actually used, and include the citation list so the reviewer can verify claims.
- Add a pre-registered hypothesis to Stage 2: write down the expected score for each of the <= 4 axes before searching, so 'iteration 3 improves >= 10% of gap' becomes a testable prediction instead of a post-hoc checkpoint.

## Progress

<!-- progress:start -->
- status: **running** -- plan published; iterating (PLAN.md is the binding contract)
- iteration: 7 / 9
- best: 0.8571428571428571 (iteration 6, metric score)
- spend: {'gpu_hours': 0.060000000000000005, 'usd': 0.0, 'wall_s': 22.655834208941087}

| iter | score | status |
| --- | --- | --- |
| 7 | - | running |
| 6 | 0.8571 | ok |
| 5 | 0.8333 | ok |
| 4 | 0.8000 | ok |
| 3 | 0.7500 | ok |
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
