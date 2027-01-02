# Plan: m36dbg5

## Objective

- task: **tts-ljspeech**
- target: score >= 2.0

> **Binding contract.** This plan is the campaign's source of truth.
> It is updated with measured progress after every experiment and
> re-pushed to the campaign repository; a stage moves to Done only on
> frozen-bench evidence.

## Headroom

No cited system reports an exact numeric score on LJSpeech with a verified parameter count under a common metric, so numeric headroom cannot be stated from the survey; however, EfficientSpeech-tiny at 266k params [15][20] and LE2E at '90% smaller' [21] demonstrate that sub-10M TTS with near-baseline quality exists, meaning the <10M constraint is not the binding limitation — the open questions are the exact metric behind 'score >= 2.0', the vocoder's share of the budget, and whether a small model can be trained to that score within 10 iterations.

## Analysis

Reachable, with conditions. The parameter budget is generous: the best cited small system uses 266k params (~2.7% of budget) [15][20], leaving ~9.7M headroom that can host a compact vocoder (WaveRNN/HiFIGAN scale, cf. torchaudio's reference pipeline [26]) or a larger acoustic model. The binding constraints are (1) metric ambiguity — '2.0' is unbound to MOS/CMOS/UTMOS, so the first experiment must establish which metric and measure a real system against it; (2) training budget — cited full-quality recipes run ~1,500 epochs [26], infeasible as 10 scratch training runs, so the plan warm-starts from public checkpoints (SpeechBrain Tacotron2 [22], ESPnet FastSpeech2 [27]) and distills into a small non-AR model (EfficientSpeech [15][20] / LEF-TTS [19] lineage); (3) vocoder cost — must be counted and shrunk if it eats the budget. The highest-probability path: small shallow non-AR pyramid model, teacher-distilled from a pretrained LJSpeech checkpoint, with a compact vocoder, validated against the real metric by iteration 3.

## Strategy

### Stage 1: S1 — Metric disambiguation & eval harness

- goal: Fix the exact metric and protocol for 'score >= 2.0' and build a reproducible evaluation script.
- steps:
  1. Implement UTMOS, MOS-proxy (UTMOS via speechMOS), and CMOS-style A/B evaluation on the LJSpeech test split (10 held-out utterances per run).
  2. Score outputs of two public LJSpeech checkpoints (SpeechBrain Tacotron2 + HiFIGAN [22], torchaudio Tacotron2 + WaveRNN [26]) with each candidate metric.
  3. Compare resulting values against the plausible reading of target 2.0 (normalized MOS/CMOS scale) and pick the metric whose published-model values land in the 1.5–3 range around it.
  4. Log parameters of each scored system by summing all modules including vocoder; save the harness so every later stage reports the same triple (metric, params, checkpoint).
- measurable checkpoints: Harness scores both public checkpoints on the chosen metric with fixed seed and split; values are reproducible within ±0.05.; A written decision record states the metric, test split, and parameter-counting rule (vocoder included).
- fallback: If ambiguity persists (no metric places public systems near 2.0), adopt UTMOS as primary with human-style CMOS spot-check as secondary, and record both from then on — no iteration of the 10 is spent on further debate.

### Stage 2: S2 — Parameter-budget accounting & vocoder selection

- goal: Prove a full pipeline (acoustic model + vocoder) fits under 10M before any training.
- steps:
  1. Enumerate candidate vocoders: compact HiFIGAN variants and WaveRNN at reduced dims; count parameters exactly from the code, not the paper.
  2. Select the smallest vocoder scoring within 0.2 UTMOS of the full HiFIGAN on 20 test utterances.
  3. Fix the acoustic-model parameter ceiling = 10M minus chosen vocader params, minus 5% safety margin.
- measurable checkpoints: A table lists ≥2 viable (acoustic ceiling, vocoder) splits, all summing < 9.5M.; Selected vocoder's quality delta vs full HiFIGAN measured and ≤ 0.2 on the S1 metric.
- fallback: If no compact vocoder is within 0.2, fall back to Griffin-Lim-derived or larger-share vocoder (up to 4M) and shrink the acoustic ceiling accordingly; a model that exceeds budget is disqualified before training.

### Stage 3: S3 — Baseline instantiation (warm-start, no training)

- goal: Get a sub-10M system producing intelligible speech on the S1 metric before any tuning.
- steps:
  1. Instantiate an EfficientSpeech-style shallow non-AR pyramid model [15][20] configured to the acoustic ceiling from S2.
  2. Initialize its output/embedding layers from the ESPnet FastSpeech2 checkpoint (or SpeechBrain Tacotron2 encoder [22][27]) where dimensions allow.
  3. Run greedy inference + S2 vocoder on 20 test utterances; score with S1 harness.
- measurable checkpoints: Model parameters < acoustic ceiling (verified in code).; Baseline score recorded on S1 metric; intelligibility sanity: a forced-aligner/ASR WER on 10 utterances < 45%.
- fallback: If the pyramid architecture cannot be warm-started, switch to a FastSpeech2-shallow variant initialized from ESPnet weights [27]; if WER > 45% and score is near-random, reduce scope to a smaller hidden size and re-run once (still within this stage, not a new iteration).

### Stage 4: S4 — Distillation training cycle (iterations 1–7)

- goal: Train the S3 student to >= 2.0 on the S1 metric using the teacher's outputs, with a fixed improvement loop.
- steps:
  1. Teacher: SpeechBrain Tacotron2 [22]; pre-generate mel spectrograms for the full LJSpeech train split as distillation targets.
  2. Iteration protocol (one per iteration): train student on distilled mels for a fixed compute slab (~40k steps at the per-iteration compute budget), evaluate on S1 metric + WER; accept the iteration only if score improves ≥ 0.05, else revert to the previous checkpoint.
  3. Levers in fixed order across iterations: (a) alignment/length-predictor loss weight tuning (FastSpeech2 recipe guidance [27]); (b) increase pyramid depth/width within the S2 ceiling [15]; (c) add pitch/energy conditioning (FastSpeech2 [27]); (d) switch from distilled-mel-only to mixed real-mel + distilled-mel (LJ-TTS synthetic pairs as augmentation data [1]); (e) LEF-TTS-style single-head linear attention replacing Transformer blocks to free parameters [19]; (f) vocoder fine-tune on student mels; (g) LR schedule/EMA weight averaging.
  4. Track per-iteration: score, WER, params, wall-clock; reject any checkpoint exceeding the S2 ceiling.
- measurable checkpoints: Iteration 3: score ≥ 1.5 on S1 metric (early viability gate).; Iteration 5: score ≥ 1.8, WER ≤ 15%.; Iteration 7: score ≥ 2.0, params < 10M, or the best-so-far checkpoint recorded with a documented residual gap.
- fallback: If iteration 3 fails the 1.5 gate: shrink architecture, keep distilled-mel-only training, and switch lever order to (b) capacity first — one recovery iteration is allowed within the S4 budget; if the gate still fails, move S5 to evaluate the best checkpoint honestly and report the gap to 2.0.

### Stage 5: S5 — SOTA-anchored evaluation

- goal: Place the best checkpoint against the cited systems on a common footing.
- steps:
  1. Score best checkpoint plus SpeechBrain Tacotron2 [22] and torchaudio Tacotron2+WaveRNN [26] on the same S1 harness, same split.
  2. Compose a one-page comparison: our score/params vs EfficiientSpeech-tiny (266k) [15][20], LE2E claims [21], Clip-TTS claims [7], explicitly noting which numbers are measured vs reported.
  3. Listen-test spot-check: 10 utterances, 3 raters, 5-point MOS, to sanity-check the automated metric.
- measurable checkpoints: Comparison table published with measured score ≤ 0.3 of the strongest measured teacher system at < 10M params.; Human spot-MOS recorded; discrepancy between automated and human score < 0.5.
- fallback: If human spot-MOS diverges > 0.5 from the automated metric, re-anchor the campaign's reported score on the human protocol for the remaining evaluation; if the measured score trails the teacher by > 0.3, return to S4 for one further distillation iteration with the single highest-correlation lever (capacity) before finalizing.

### Stage 6: S6 — Delivery

- goal: Ship a reproducible artifact that satisfies the brief.
- steps:
  1. Package: final checkpoint (< 10M verified), vocoder, inference script, S1 eval harness, and per-iteration training log with all scores/params.
  2. Write the run report: metric decision (S1), budget accounting (S2), distillation recipe, SOTA comparison, residual gaps and known risks.
  3. Verify the artifact runs end-to-end on a clean checkout from a fresh clone with a single command.
- measurable checkpoints: Fresh-clone inference reproduces the reported score within ±0.05.; Final params printed by the model constructor < 10M; all 10-iteration logs included.
- fallback: If clean-clone reproduction fails, pin exact dependencies and re-run S5 scoring to regenerate the report; deliver the best verified checkpoint with the gap to 2.0 explicitly documented rather than an unreproducible claim.

## Risks

- Metric mismatch: optimizing for the wrong objective (MOS vs UTMOS vs composite) wastes the 10-iteration budget; must be resolved empirically by iteration 2.
- Vocoder parameter cost consumes the <10M budget, leaving insufficient acoustic-model capacity; requires early counting and a compact-vocoder fallback.
- Training-budget mismatch: from-scratch small models may need far more epochs than 10 iterations allow; mitigated only by warm-start/distillation from pretrained checkpoints [22][27].

## Review notes (planner self-critique)

**Verdict**: Not ready to execute: the plan is structured and self-aware, but its central premise — reaching score >= 2.0 within 10 iterations — rests on unstated compute budgets, an unresolved metric, and unverified claims about warm-starting a student model whose architecture shares no parameters with any cited teacher.

Missing:

- Per-iteration compute budget is never specified: '~40k steps' in S4 is meaningless without GPU hours, batch size, and whether 10 iterations of training time is actually affordable — the plan gestures at the 1,500-epoch problem but never states the actual compute envelope for the campaign.
- Teacher quality is unmeasured: the plan builds everything on SpeechBrain Tacotron2 as teacher, but never verifies that Tacotron2+HiFiGAN even reaches >= 2.0 on the target metric; if the teacher itself scores below target, distillation can never reach 2.0, and this kill-test is missing.
- Warm-start claim in S3 is hand-waved: 'initialize its output/embedding layers from ESPnet FastSpeech2 where dimensions allow' — an EfficientSpeech pyramid student and a FastSpeech2 teacher have different architectures, layer counts, and hidden sizes; the plan does not say which modules can actually inherit weights or what to do when they don't, and this is the highest-risk mechanical step.
- No attention/alignment failure plan for the student: non-AR length-predictor training from distilled mels (teacher outputs, not ground-truth alignments) can produce degenerate durations; no diagnostic (e.g., duration-error histogram, attention maps) or mitigation is specified.
- Target metric >= 2.0 may be impossible on 0-5 MOS-like scale (2.0 is sub-human, near 'poor'); the plan never states whether 2.0 is plausibly a normalized/composite score before betting the design on it — or, conversely, that if it IS raw MOS, 2.0 is trivial and the whole distillation is overkill.
- Test split and utterance selection for S1 is arbitrary ('10 held-out utterances') — far too small for UTMOS/CMOS variance; no confidence intervals or minimum-N justification, so accept/reject at +/- 0.05 gates (iterations 3/5/7) is statistically meaningless.
- No baseline of the constraint accounting for text frontend (tokenizer/embeddings/normalizer) in the < 10M parameter count.
- LJ-TTS synthetic pairs and S4 lever (d) are mentioned but never scoped; no plan for what happens if synthetic data hurts.
- No hardware/environment spec, no seed control beyond S1, no explicit definition of one 'iteration' (S4 says one protocol but S3/S5 fallbacks claim to fold work 'within a stage, not a new iteration' — the iteration accounting is inconsistent).

Improvements:

- Add an S0 'teacher kill-test': score SpeechBrain Tacotron2+HiFiGAN on the chosen metric FIRST; if the teacher scores < 2.2, switch teacher (e.g., ESPnet FastSpeech2 checkpoint) before committing — this single measurement resolves whether the target is reachable via distillation at all.
- Specify the compute envelope explicitly: max GPU hours per iteration, batch size, total wall-clock for 10 iterations, and downsize the distilled-target set (e.g., subset of LJSpeech train) to match — otherwise lever (b) 'increase pyramid depth/width' is unactionable.
- Replace the vague S3 warm-start step with a concrete module-heritage table: exactly which student modules (phoneme embedding, duration predictor, decoder input projection) inherit which teacher weights, what happens for non-overlapping ones (random init? distill-only?), and a fallback that trains the student from scratch on ground-truth mels before switching to distilled mels.
- Split S1's 10 utterances into >= 50-100 test utterances with bootstrap CIs, and make accept/reject gates use CI overlap rather than a point-delta of 0.05.
- Audit parameter count including tokenizer/embeddings and print per-module breakdown in S2, not just vocoder vs acoustic split.
- Tighten the S4 lever list to 3-4 highest-expected-value levers with a stated decision rule for choosing between them (e.g., per-iteration score delta per compute hour), rather than a 7-option menu that will not fit in 7 iterations.
- Resolve the 'within-a-stage vs iteration' accounting contradiction across S3/S4/S5 fallbacks so the hard budget of 10 is actually enforceable in logs.

## Progress

<!-- progress:start -->
- status: **running** -- plan published; iterating (PLAN.md is the binding contract)
- iteration: 10 / 10
- best: -2.661571 (iteration 5, metric score)
- spend: {'gpu_hours': 0.011841999999999998, 'usd': 0.0, 'wall_s': 379.635851790983}

| iter | score | status |
| --- | --- | --- |
| 10 | - | running |
| 9 | -3.2851 | ok |
| 8 | -4.7249 | ok |
| 7 | -4.4742 | ok |
| 6 | -5.7750 | ok |
<!-- progress:end -->
## References

- [1] LJ-TTS: A Paired Real and Synthetic Speech Dataset for ... - MDPI -- https://www.mdpi.com/2079-9292/15/1/169
- [2] TTS Benchmarks 2027: 24 Text-to-Speech Models Tested -- https://benchmarks.cekura.ai/text-to-speech
- [3] LJSpeech benchmark: state-of-the-art results — HypePaper -- https://hypepaper.app/datasets/ljspeech
- [4] TTS Arena: Benchmarking Text-to-Speech Models in the Wild -- https://huggingface.co/blog/arena-tts
- [5] Text-to-Speech on LJSpeech (test) benchmark leaderboard -- https://www.sota2.com/research/sota/text-to-speech-on-ljspeech-test
- [6] TTSDS2: Resources and Benchmark for Evaluating Human-Quality ... -- https://arxiv.org/html/2506.19441v1
- [7] arXiv:2502.18889v1 [cs.SD] 26 Feb 2025 -- https://arxiv.org/pdf/2502.18889v1
- [8] Tiny League — small models, real benchmarks -- https://tinyleague.org/
- [9] LLM Leaderboard & AI Model Benchmarks — Jan 2027 | BenchLM -- https://benchlm.ai/
- [10] Comparison of AI Models across Intelligence, Performance, and ... -- https://artificialanalysis.ai/models
- [11] Model benchmarks and leaderboards in Microsoft Foundry ... -- https://learn.microsoft.com/en-us/azure/foundry/concepts/model-benchmarks
- [12] Small LLM Performance Benchmark – Research Report - AscentCore -- https://ascentcore.com/2026/04/01/small-llm-performance-benchmark/
- [13] LLM Leaderboard - Comparison of AI models from OpenAI ... -- https://artificialanalysis.ai/leaderboards/models
- [14] RSI Bench - labs.scale.com -- https://labs.scale.com/leaderboard/rsi-bench
- [15] EfficientSpeech: An On-Device Text to Speech Model -- https://www.researchgate.net/publication/370981741_EfficientSpeech_An_On-Device_Text_to_Speech_Model
- [16] [2012.03500] EfficientTTS: An Efficient and High-Quality Text ...EfficientTTS: An Efficient and High-Quality Text-to-Speech ...(PDF) EfficientTTS: An Efficient and High-Quality Text-to ...LEF-TTS: Lig -- https://arxiv.org/abs/2012.03500
- [17] EfficientTTS: An Efficient and High-Quality Text-to-Speech ... -- https://proceedings.mlr.press/v139/miao21a.html
- [18] (PDF) EfficientTTS: An Efficient and High-Quality Text-to ... -- https://www.researchgate.net/publication/346701608_EfficientTTS_An_Efficient_and_High-Quality_Text-to-Speech_Architecture
- [19] LEF-TTS: Lightweight and Efficient End-to-End Text-to-Speech ... -- https://ieeexplore.ieee.org/document/10888129
- [20] GitHub - roatienza/efficientspeech: PyTorch code ... -- https://github.com/roatienza/efficientspeech
- [21] [2505.07701] Lightweight End-to-end Text-to-speech Synthesis ... -- https://arxiv.org/abs/2505.07701
- [22] speechbrain/tts-tacotron2-ljspeech · Hugging Face -- https://huggingface.co/speechbrain/tts-tacotron2-ljspeech
- [23] Need help with ljspeech\\xtts_v1\\train_gpt_xtts.py - GitHub -- https://github.com/coqui-ai/TTS/discussions/3167
- [24] single-speaker-tts/LJSPEECH.md at master · yweweler ... - GitHub -- https://github.com/yweweler/single-speaker-tts/blob/master/LJSPEECH.md
- [25] README.md · speechbrain/tts-tacotron2-ljspeech at main -- https://huggingface.co/speechbrain/tts-tacotron2-ljspeech/blob/main/README.md
- [26] TACOTRON2_WAVERNN_PHONE_LJSPEECH — Torchaudio 2.0.1 documentation -- https://docs.pytorch.org/audio/2.0.1/generated/torchaudio.pipelines.TACOTRON2_WAVERNN_PHONE_LJSPEECH.html
- [27] ljspeech.fastspeech.v2 | espnet-tts-sample -- https://espnet.github.io/espnet-tts-sample/egs/ljspeech/fastspeech.v2/
- [28] Taco2.ipynb - Colab -- https://colab.research.google.com/github/NVIDIA/NeMo/blob/r1.0.0rc1/tutorials/tts/2_TTS_Tacotron2_Training.ipynb


_(planner: LLM; passes: web_research, survey, analysis, planning, critique; web results: 28)_
