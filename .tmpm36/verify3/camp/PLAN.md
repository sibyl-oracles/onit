# Plan: m36v3

## Objective

- task: **null**
- target: score >= 2.0

> **Binding contract.** This plan is the campaign's source of truth.
> It is updated with measured progress after every experiment and
> re-pushed to the campaign repository; a stage moves to Done only on
> frozen-bench evidence.

## Headroom

No verifiable external system exists in the literature corpus (survey returned empty), so the headroom between the best known result and the 2.0 target cannot be quantified from evidence. The only quantifiable statement is internal: 9 iterations at <10M params must cover baseline establishment, ~3-4 architecture variants, one refine cycle, and delivery. The campaign must self-baseline in iterations 1-2 and treat the observed score-vs-parameters curve as the evidence-backed gap.

## Analysis

Reachability of score >= 2.0 at <10M params is unvalidated, not falsifiable: with the survey corpus empty and the task underspecified (task: null), no metric semantics or score ceiling is known. Feasibility must be established empirically before iteration 3 — an in-house baseline at the parameter cap defines the curve, and the 2.0 target is confirmed, revised, or flagged unreachable against it. The parameter budget is the binding constraint (capacity-finite, cannot be traded for iterations); 9 iterations admit one pilot measurement, 3-4 substantive variants, and one refinement, so each must yield a clean evaluation or the campaign exhausts its exploration budget. Dominant risks are measurement risk (self-referential progress without an external anchor) and budget-exhaustion risk (2-3 wasted evaluations eliminate architecture comparison).

## Strategy

### Stage 1: Stage 0: Metric and data lock

- goal: Resolve task/metric ambiguity and prepare a canonical evaluation dataset so all later scores are comparable.
- steps:
  1. Confirm with the campaign operator (or the task harness, since task: null) the exact scoring metric definition, units, and bounds; write it to a spec file metric.md that every later stage cites.
  2. If clarification is unavailable, define the metric operationally from the harness/scoring script itself and log the assumption as a campaign-level risk.
  3. Assemble the evaluation dataset: if the harness ships data, use it verbatim; otherwise select a dataset that is small enough that one full evaluation runs in < 1 iteration-equivalent of compute, and freeze it (fixed split, checksummed) as eval-v1.
  4. Write a single function evaluate(model_path) -> (score, params) that computes the metric and counts trainable parameters under the <10M cap; validate it on a random-init model to confirm it executes end-to-end.
  5. Record eval variance: run evaluate() twice on an untrained model and log nondeterminism (if score is noisy, add fixed seeds; if still noisy, define score as mean of 3 runs for all later stages).
- measurable checkpoints: metric.md exists with an unambiguous scoring definition traceable to either operator confirmation or the harness script.; eval-v1 dataset exists with a recorded checksum and fixed split.; evaluate() runs on a random-init model and returns a numeric score and param count in one execution.; Eval variance recorded; if run-to-run |Δscore| > 5% of the range, the 3-run-mean protocol is active.
- fallback: If the metric cannot be confirmed, proceed with the harness-derived metric and flag the campaign as at-risk in every subsequent report; if dataset assembly fails, evaluate on the single smallest usable subset and record the reduced coverage as a caveat; if evaluate() does not run, debugging takes priority over any training iteration (this consumes at most 1 of the 9).

### Stage 2: Stage 1: In-house baseline at the parameter cap (iterations 1-2)

- goal: Produce a verified baseline score at <10M params and a preliminary score-vs-parameters curve to validate or revise the 2.0 target before iteration 3.
- steps:
  1. Train a smallest-defensible baseline: a compact, well-understood architecture appropriate to the now-known metric (e.g., a small transformer if the metric is generative/sequence-based, a small CNN if perception-based), sized at ~2M params so a second, larger run is possible within budget.
  2. Standard training recipe: fixed LR with one cosine decay, fixed epochs chosen as the smallest that converges (early-stop when held-out loss plateaus for 2 consecutive checkpoints), fixed seed; log training curve and final eval score via evaluate().
  3. Train a second baseline at ~7M params (still <10M) with the identical recipe; record score.
  4. Fit the two points into a preliminary score-vs-params curve (linear or log-linear fit) and extrapolate score at the 10M cap.
  5. Target gate: if extrapolated score >= 2.0, commit to the >=2.0 goal. If extrapolation lands in [1.5, 2.0), the target is tight-but-plausible and proceeds with elevated risk. If < 1.5, escalate to the campaign lead that the 2.0 target appears unattainable at <10M params before spending iterations 3-9.
- measurable checkpoints: Baseline-2M trains to convergence with eval score recorded and param count verified < 10M.; Baseline-7M trains to convergence with eval score recorded and param count verified < 10M.; Preliminary curve fit exists with extrapolated score-at-cap and a target verdict (commit / tight / escalate) written down.; Both baseline evals are variance-clean per Stage 0 protocol (1 clean run, or 3-run mean).
- fallback: If the 2M baseline fails to converge, diagnose with an overfit-to-100-samples test (model should reach near-zero training loss); if it still fails, reduce depth/width to 500K params and retest once — losing at most 2 iterations. If the curve extrapolates far below 2.0, do not silently proceed: escalate with the curve evidence and continue remaining iterations maximizing score within the cap (best-effort delivery), preserving the 2.0 commitment as documented-unmet rather than unreached.

### Stage 3: Stage 2: Improvement cycle (iterations 3-6)

- goal: Close the gap between the 7M baseline and the extrapolated 2.0 target using capacity-safe, evidence-backed levers, one lever per iteration with a clean evaluation each time.
- steps:
  1. Iteration 3 — Regularization and optimization tuning (cheapest, lowest risk): tune learning rate over 2 candidate values and add standard regularization (weight decay, dropout sized to capacity) on the 7M baseline, selected by held-out score. Rationale: LR/schedule misfit is the most common gap between naive and tuned baselines.
  2. Iteration 4 — Knowledge from scale: distillation. Train an unconstrained teacher (>10M params is allowed for the teacher since only the deliverable is capped) using the Stage 1 recipe, then distill into a 7M student; keep if held-out score beats the best Stage 1-3 model.
  3. Iteration 5 — Architecture efficiency variant: replace the baseline backbone with a capacity-efficient design at matched ~7M params (e.g., depthwise-separable or attention-efficient variant depending on the domain locked in Stage 0), using the same recipe; keep if it beats the incumbent.
  4. Iteration 6 — Ensembling/self-distillation within budget: if two competitive models exist, evaluate whether averaging predictions (at inference, keeping the largest single model < 10M if the cap counts only deliverable params) improves score; keep whatever configuration is best and cap-compliant.
  5. Each iteration: run incumbent and challenger on the identical frozen eval-v1, adopt the challenger only if it wins by more than the Stage 0 noise threshold, and log both scores.
- measurable checkpoints: Each of iterations 3-6 records a (config, score, param count) triple in the campaign log — 4 triples minimum.; At least one iteration yields a challenger beating the iteration-2 baseline by more than the noise threshold; otherwise all four levers are documented as not effective at this scale.; No adopted model exceeds 10M trainable params (verified by evaluate() param count).; End-of-stage score is recorded and compared against the 2.0 gate with a stated gap-to-target number.
- fallback: If a challenger fails or underperforms, the incumbent carries forward unchanged — no iteration re-runs a failed eval. If by end of iteration 5 the score has not improved at all over Stage 1, skip the ensemble attempt and reallocate iteration 6 to the single highest-plausibility untried lever from the log (e.g., an additional distillation round at a different temperature).

### Stage 4: Stage 3: Final evaluation against target (iteration 7)

- goal: Deliver one adjudicated final score on a held-out protocol and an explicit pass/fail verdict against score >= 2.0.
- steps:
  1. Freeze the winning model from Stage 2; re-verify param count < 10M from its serialized checkpoint (not from code inspection).
  2. Hold out a final evaluation split not used in any selection decision during Stages 1-2 (carve it now from eval-v1 if none was reserved; flag this selection-bias caveat in the report if carving now is impossible).
  3. Run the full Stage 0 evaluation protocol (fixed seeds, 3-run mean if noise protocol is active) on the frozen split; record score, param count, and full config.
  4. Verdict: score >= 2.0 → target met; score in [best-known, 2.0) → target unmet, deliver best-verified result with the gap number from Stage 2; never re-select models after seeing the frozen-split score.
- measurable checkpoints: Frozen checkpoint param count verified < 10M.; Final score recorded on held-out data under the locked protocol, with run-level values if the noise protocol applies.; Explicit pass/unmet verdict written with the numeric gap to 2.0.
- fallback: If the frozen-split score collapses relative to selection-split scores (overfit to eval-v1), revert to the runner-up model from Stage 2 and re-evaluate immediately — this costs no new iteration since it is a re-score, not a retrain. If no reserved split exists, report the selection-bias caveat prominently alongside the score.

### Stage 5: Stage 4: Delivery and campaign closure (iterations 8-9, held as buffers)

- goal: Ship a reproducible artifact and a complete evidence trail; iterations 8-9 exist only as contingency for any retrain or re-score forced by earlier fallbacks.
- steps:
  1. Package the final model: exact config, seed, training script, evaluate() code, and the serialized checkpoint (< 10M params verified).
  2. Write the campaign report: metric spec (Stage 0), baseline curve (Stage 1), per-iteration lever results (Stage 2), final verdict vs 2.0 (Stage 3), and every documented risk including the empty-literature and task-null caveats.
  3. Verify reproducibility: re-run evaluate(checkpoint) one final time and confirm the reported score reproduces within the noise threshold.
  4. Buffer use: if any earlier stage consumed > 1 fallback iteration, or the Stage 1 escalation forced a replan, use iteration 8 for the highest-value untried change and iteration 9 strictly for re-scoring and packaging; if all is resolved, close at iteration 7 plus packaging.
- measurable checkpoints: Deliverable archive contains checkpoint, config, seeds, training and eval scripts, and one-command reproduction of the final score.; Report states the final score, param count, and pass/unmet verdict against 2.0 with the numeric gap.; No deliverable artifact exceeds 10M trainable params.; Reproducibility run matches the reported final score within the Stage 0 noise threshold.
- fallback: If the reproducibility run deviates beyond the noise threshold, re-run the full 3-protocol evaluation and report the variance honestly rather than the best single number; if packaging reveals a param-count discrepancy, downsize the model per the Stage 1 curve and use the iteration-9 buffer for a final retrain-and-rescore at the compliant size.

## Risks

- No cited baseline: 2.0 may be trivially easy or unreachable at <10M params; indistinguishable until the in-house baseline exists in iterations 1-2.
- Budget exhaustion: failed/noisy evaluations cannot be repeated cheaply; a wasted iteration directly removes an architecture slot.
- Metric ambiguity: with task: null, the scoring definition is underspecified — optimizing the wrong metric invalidates all 9 iterations.
- Capacity binding: if the metric rewards scale, <10M params caps achievable score regardless of iteration count.

## Review notes (planner self-critique)

**Verdict**: Not ready to execute: the plan's empirical scaffolding is strong, but it defers every load-bearing decision (metric definition, task semantics, target validity) to stages that cannot begin without them, and the two-iteration, two-point 'curve' cannot support the extrapolation-based target gate it rests on.

Missing:

- The 2.0 target is never validated by anyone outside the campaign: Stage 1's gate lets the plan 'commit' or 'escalate' to itself, but the escalation path has no defined recipient, deadline, or response contract — if the campaign lead does not respond before iteration 3, the plan deadlocks or silently proceeds.
- Stage 1's target gate uses a linear or log-linear fit through exactly two points to extrapolate to the 10M cap; two points cannot distinguish any curve shape, so 'extrapolated score >= 2.0' is not an evidentiary criterion — the plan treats a line through {(2M, s1), (7M, s2)} as if it were a curve.
- compute/CPU-hours budget is entirely absent: only iterations and parameters are bounded, but Stage 2's distillation teacher (>10M), the 7M training runs, and re-scores all consume unquantified compute that may be the real scarce resource; no step checks it.
- Teacher training (Stage 2, iteration 4) is planned inside one iteration despite the teacher being larger than anything else in the campaign; no fallback exists if the teacher itself fails to converge within that single iteration.
- Stage 3's 'reserve a held-out split' is contradicted by Stage 0, which freezes eval-v1 as the canonical evaluation dataset used for all selection; the plan acknowledges carving-then-carve-late as a caveat but never specifies at which iteration the final split is carved, so selection-bias contamination is structurally guaranteed rather than contingent.
- No data-quality or data-sufficiency check exists: nothing verifies eval-v1 is large enough that a 2.0-scale score difference is even measurable, nor that it matches the (null) task domain.
- No abort criterion: every fallback continues or best-efforts forward; there is no condition under which the campaign is terminated early rather than spending iterations 7-9 on a known-hopeless target.
- No intermediate reporting cadence or artifact is specified between Stage 0 and delivery — a single mid-campaign review point (e.g., after iteration 2) is absent, which is exactly where the target-validity decision happens.
- The plan assumes iterations map 1:1 to 'one clean evaluation' but never defines what an iteration actually is in this harness (one training run? one eval? wall-clock?), so the iteration arithmetic underpinning the whole plan is unverifiable.

Improvements:

- Replace the two-point extrapolation gate with a three-point design within iterations 1-2 (e.g., ~2M, ~4.5M, ~9M trained with shortened recipes) and make the gate a bracketing argument (interval containing 2.0), not a curve fit; if only two runs fit, state the gate as a lower bound on score-at-cap rather than an estimate.
- Insert an explicit operator-decision checkpoint at end of Stage 1 with a hard rule: if no verdict on the 2.0 target arrives, default to best-effort-maximize-score-within-cap and demote 2.0 to aspiration, so the plan never blocks or silently proceeds.
- Add a compute budget column: estimate CPU-hours for each training run (baselines, teacher, distillation rounds), cap total spend, and add a fallback that reduces teacher size or epochs if the teacher run overruns its iteration.
- Carve the held-out final split in Stage 0 at freeze time (e.g., eval-v1 split into sel-70/final-30), so no Stage 2 selection decision touches the final-split data and the Stage 3 collapse caveat disappears.
- Define 'iteration' precisely in Stage 0 (what operations count, what a wasted iteration is) and recheck the 9-iteration arithmetic against that definition; add an abort rule: if end of iteration 4 score < 50% of target on selection split, terminate architecture exploration and spend remaining budget on one high-variant run plus delivery.
- Add a mid-campaign review artifact after iteration 2 (baseline curve + target verdict + updated risk register) so the campaign lead confronts the empty-literature and task-null issues before two-thirds of the budget is spent.
- Bound teacher training explicitly: give the teacher a fixed parameter ceiling (e.g., <=50M) and a fixed epoch budget, and pre-register the distillation loss/temperature so iteration 4 is a single decision rather than open-ended tuning inside one slot.

## Progress

<!-- progress:start -->
- status: **running** -- plan published; iterating (PLAN.md is the binding contract)
- iteration: 7 / 9
- best: 0.8571428571428571 (iteration 6, metric score)
- spend: {'gpu_hours': 0.060000000000000005, 'usd': 0.0, 'wall_s': 18.779577833978692}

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


_(planner: LLM -- survey: reply contained no JSON object; passes: web_research, analysis, planning, critique; web results: 28)_
