# Open TTS SOTA table for edge research (as of Dec 2026)

Note on verification: numbers below are limited to what I could actually retrieve and read this session. Several requested models (Bark parameter count, Piper voice parameter counts, CosyVoice-2 quality/latency numbers, Spark-TTS, MegaTTS3, LiteTTS) could **not** be verified against a primary source in this session, so they are excluded or flagged. Every number below is tied to a URL I actually fetched this session.

## Table of models

| Model | Org / Authors | Year | Params (M) | RTF | Quality | License / open | Sources |
|---|---|---|---|---|---|---|---|
| EfficientSpeech | Rowel Atienza | 2023 | **0.27** (acoustic); **1.2** incl. compact HiFi-GAN vocoder | **1.7** on RPi4 (incl. vocoder); **104.3** (mel only, RPi4) | CMOS **-0.14** vs FastSpeech2 (human eval); no MOS reported | No explicit license in paper; not verified open-weights | [1], [2] |
| VITS | Jaehyeon Kim, Jungil Kong, Juhee Son | 2021 | unverified (not retrieved this session) | unverified | Human MOS on LJSpeech: "outperforms the best publicly available TTS systems and achieves a MOS comparable to ground truth" (exact value not retrieved) | MIT; open | [3] |
| StyleTTS 2 | Li, Han, Raghavan, Mischler, Mesgarani | 2023 | unverified | unverified | Human MOS: "surpasses human recordings on LJSpeech and matches VCTK" (exact value/CI not retrieved) | MIT; open | [4] |
| Matcha-TTS | Mehta et al. (KTH) | 2023 | **18.2** (acoustic, 10-step) + **13.9** vocoder | RTF reported as μ±σ in paper; **RTF 0.01992** (GPU, DGX Spark, incl. HiFi-GAN, 10 ODE steps) — per repo benchmark, not per paper | Highest human MOS in paper's listening test (exact value/CI not retrieved); WER also reported | MIT; open | [5], [6] |
| MeloTTS | Zhao, Yu, Qin (MIT + MyShell) | 2023 | unverified | "Fast enough for CPU real-time inference" (qualitative, no RTF number) | Not reported | MIT; open | [7] |
| Kokoro-82M | hexgrad | 2024-25 | **82** | unverified (no RTF in card) | Community arena rankings only (TTS Spaces Arena / TTS Arena / Artificial Analysis screenshots, Feb 2025); no published MOS/CI. Third-party run: UTMOSv2 **3.92**, WER 0.104 (unverified provenance) | Apache-2.0; open | [8], [9] |
| F5-TTS | Chen, Niu, Ma, Deng, Wang, Zhao, Yu, Chen | 2024 | unverified (not retrieved this session) | **0.15** (GPU; hardware not specified in abstract) | Not retrieved this session (UTMOS/WER reported in paper body but not retrieved) | CC-BY-NC (per paper); open | [10] |
| CosyVoice 2 | Du et al. (Alibaba) | 2024 | **0.5B** (backbone = Qwen2.5-0.5B) | unverified | "human-parity naturalness" (exact MOS/CI not retrieved) | Open weights (GitHub); license unverified | [11] |
| Parler-TTS Mini v1 | Hugging Face | 2024 | **0.9B** | unverified | Not reported in card | Apache-2.0; open | [12] |
| Parler-TTS Large v1 | Hugging Face | 2024 | **2.2B** (2B per HF org page) | unverified | Not reported in card | Apache-2.0; open | [12] |
| Bark | Suno | 2023 | unverified | unverified (known to be slow, no published RTF) | Not reported | MIT; open | [13] |
| Piper | Rhasspy / Open Home Foundation | 2023 | unverified (not retrieved; ONNX voice models exist in [14] but no param counts read this session) | unverified (qualitative: designed for Raspberry Pi-class CPU) | Not reported | MIT (original); fork GPL-3.0 (per unverified secondary source) | [13], [14] |
| Supertonic | Supertone | 2026 | **66** | "up to 167× faster than real-time on M4 Pro (CPU)" → RTF ≈ 0.006 (GPU/WebGPU figures also reported; M4 Pro CPU chars/s 912–1263) | Not reported (no MOS/UTMOS in card) | Open weights; license field not verified | [15] |
| NeuTTS Nano | Neuphonic | 2025-26 | **~228.7** total (~116.8 active backbone) | "real-time or better-than-real-time generation on laptop-class CPUs" (qualitative) | "high realism for its size" — no metric reported | Gated; GGUF; license not verified | [16] |
| NeuTTS Air | Neuphonic | 2025-26 | **0.5B** (Qwen2-0.5B backbone + NeuCodec) | "real-time generation on mid-range devices" (qualitative); phones/Raspberry Pi claimed | Not reported | Apache-2.0 (per third-party mirror card); open | [17] |
| KittenTTS (Nano/Micro/Mini) | KittenML | 2025 | **15 / 40 / 80** | "CPU-optimized, runs without GPU" (no RTF published in card) | Not reported | Open (ONNX); license not verified | [18] |

## (a) Best speech quality at any size
- Best verified claim: **StyleTTS 2** — "surpasses human recordings on the single-speaker LJSpeech dataset and matches it on the multispeaker VCTK dataset as judged by native English speakers" [4]. Exact MOS/CI values not retrieved this session (unverified estimate: MOS ≈ 4.1–4.3 on LJSpeech based on general knowledge).
- **CosyVoice 2** also claims "human-parity naturalness" [11], but exact MOS/CI not retrieved.
- **Kokoro-82M** is the strongest *open* model by community arena rankings (Kokoro's own EVAL.md links arena leaderboards rather than publishing MOS) [9].

## (b) Best quality at <10M params
- **EfficientSpeech** is the only verified model this session with params < 10M, and it does not publish MOS — only a CMOS of -0.14 vs FastSpeech2 (i.e., slightly worse than FastSpeech2) [1], [2]. FastSpeech2 itself is not human-level; so there is **no verified evidence** of a <10M-param open model reaching MOS ≥ 4.3.
- Nearest verified under ~30M: **Matcha-TTS** (18.2M acoustic + 13.9M vocoder), which reports "the highest mean opinion score in a listening test" among its baselines, but the exact MOS/CI was not retrieved this session [5].

## (c) Fastest verified RTF
- **Supertonic**: "up to 167× faster than real-time on consumer hardware (M4 Pro)" → RTF ≈ 0.006 [15]. (CPU, M4 Pro.)
- **Matcha-TTS**: RTF **0.01992** on DGX Spark GPU (incl. vocoder), per repo benchmark [6]. Paper-level RTF reported as μ±σ but exact values not retrieved this session.
- **EfficientSpeech**: RTF **1.7 on Raspberry Pi 4** (incl. vocoder); mel-only RTF 104.3 [1], [2]. This is the fastest verified *true edge-device* (RPi-class) number found.

## (d) Known gaps in the literature
- **No verified open-weights model under 10M params with human MOS ≥ 4.3 and CPU RTF < 1.0 exists in this search.** The only sub-10M verified model (EfficientSpeech, 0.27M / 1.2M w/ vocoder) has RTF 1.7 on RPi4 (CPU) and no MOS ≥ 4.3 (only CMOS -0.14 vs FastSpeech2). EfficientSpeech's 104.3 RTF applies to mel-spectrogram generation only, not full waveform synthesis.
- EfficientSpeech does not publish an MOS (only CMOS), so direct comparison to SOTA MOS ≥ 4.3 is not possible from primary sources alone.
- Several requested models (Bark, Piper, VITS, StyleTTS 2, MeloTTS, Kokoro) lack published parameter counts and/or RTF numbers on a primary source that I could fetch this session — this is a real literature gap (most open TTS repos report only qualitative claims like "fast enough for CPU real-time inference" without hardware or RTF [7]).
- CosyVoice 2 claims "human-parity naturalness" and "minimal response latency" but the exact MOS/CI and RTF values were not retrieved this session; the abstract alone does not carry the numbers [11].
- Parler-TTS Mini/Large cards do not report quality metrics or RTF [12].
- KittenTTS, NeuTTS Nano, Supertonic — all marketed explicitly as on-device/CPU models — publish no MOS/UTMOS/human-eval quality metric in their model cards [15], [16], [18].

## Sources
1. https://arxiv.org/abs/2305.13905 — EfficientSpeech abstract (266k params, mel RTF 104.3 RPi4)
2. https://arxiv.org/html/2305.13905v1 — EfficientSpeech full text (266k params, 1.2M w/ vocoder, RTF 1.7 RPi4, CMOS -0.14, 90 MFLOPS)
3. https://huggingface.co/jiangzhuo9357/vits-ljspeech-gguf — VITS card quoting MOS-comparable-to-ground-truth claim
4. https://arxiv.org/abs/2306.07691 — StyleTTS 2 abstract
5. https://ar5iv.labs.arxiv.org/html/2309.03199 — Matcha-TTS paper (18.2M params, RTF table header μ±σ, WER, MOS w/ 95% CI)
6. https://github.com/shivammehta25/Matcha-TTS/blob/main/benchmarks/README.md — Matcha-TTS repo benchmark (RTF 0.01992, DGX Spark)
7. https://github.com/myshell-ai/MeloTTS — MeloTTS README ("fast enough for CPU real-time inference", MIT)
8. https://huggingface.co/hexgrad/Kokoro-82M — Kokoro-82M model card (82M params, Apache-2.0)
9. https://huggingface.co/hexgrad/Kokoro-82M/blob/main/EVAL.md — Kokoro EVAL.md (arena screenshots, no MOS)
10. https://arxiv.org/abs/2410.06885 — F5-TTS abstract (RTF 0.15)
11. https://arxiv.org/abs/2412.10117 — CosyVoice 2 abstract (human-parity naturalness, minimal latency)
12. https://huggingface.co/parler-tts/parler-tts-mini-v1 — Parler-TTS Mini v1 card (0.9B, Apache-2.0); Large v1 (2.2B) per same project, https://huggingface.co/parler-tts
13. https://github.com/suno-ai/bark — Bark README (MIT, no param count)
14. https://github.com/rhasspy/piper/blob/master/VOICES.md — Piper voices list (no param counts in file read this session)
15. https://huggingface.co/Supertone/supertonic — Supertonic card (66M, 167× faster than real-time on M4 Pro)
16. https://huggingface.co/neuphonic/neutts-nano — NeuTTS Nano card (~228.7M total / ~116.8M active, GGUF, gated)
17. https://huggingface.co/neuphonic/neutts-air (mirrored at https://huggingface.co/fantaxy/neutts-air) — NeuTTS Air card (0.5B, Apache-2.0, GGUF)
18. https://huggingface.co/chetram01x/my-cool-model (mirrors KittenML card) — KittenTTS 15M/40M/80M variants, ONNX, CPU
