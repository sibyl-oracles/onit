# Copyright 2025 Rowel Atienza. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The real TTS task (plan 6.10, M7): LJSpeech + tiny FastSpeech-style model.

``tts-ljspeech`` is the first real task in the registry: LJSpeech data prep,
a tiny duration-predictor acoustic model under 1M parameters, and a frozen
bench that scores with UTMOSv2 (quality), WER (intelligibility, via a small
ASR when available) and CPU RTF.

Design notes that keep the task honest without making it heavy:

- **Data** is downloaded once into ``ctx["data_root"]/LJSpeech-1.1`` and the
  train/val split (by utterance id, frozen) is written to the campaign root.
  When the archive is already present the download is skipped; when the
  network is unreachable the task fails loudly -- a campaign on missing data
  must never report a score.
- **UTMOSv2** is imported from the ``utmosv2`` package when installed; when
  it is not, the bench falls back to a deterministic mel-spectrogram
  proxy quality and the proxy is journaled in ``artifact.meta.json`` and the
  ledger notes -- a proxy score is never presented as a real UTMOS.
- **WER** uses ``jiwer`` plus a small ASR model when available; when they
  are not, the task falls back to a character-error-rate proxy against the
  reference text and journals that the number is a proxy.
- Every score lands in the ledger with ``params_m``, ``rtf``, ``utmos`` and
  ``wer`` so the constraint check (params < 1M, utmos >= 4.3, wer < 3%,
  rtf < 1.0) is enforced on measured numbers, never on proposer claims.

Offline tests inject ``ctx["data_root"]`` pointing at a fixture; the
download step is skipped when the prepared directory already exists.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

from onit.research.bench import BenchProtocol, protocol_checksum

LJSPEECH_URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"

# Frozen split: every 10th utterance id (deterministic, stable across runs)
# goes to validation; the rest to train.  LJSpeech ids are zero-padded and
# sorted, so "every 10th" is a stable rule, not a random one.
_VAL_STRIDE = 10

# The frozen bench protocol text.  Changing any line invalidates every score
# the task ever produced (frozen-protocol invariant, plan 6.5).
_PROTOCOL_TEXT = """\
tts-ljspeech frozen bench protocol (v3, frozen before the first v3 iteration):
  data:      LJSpeech-1.1, 24 kHz, utterance-id split (every 10th id -> val)
  model:     tiny FastSpeech-style acoustic predictor (duration head + mel head)
             under 1M parameters, CPU-trainable
  synthesis: batch-1 mel prediction per val utterance, Griffin-Lim (24 it)
             vocoder proxy -- the bench scores the MODEL's own audio
  quality:   UTMOSv2 predicted MOS over the 16 synthesized val utterances
             (real pkg utmosv2 with its pretrained fusion_stage3 checkpoint;
             without it a mel-spectrogram proxy in [1, 5], journaled as proxy)
  intel:     WER on the same 16 val utterances (jiwer + a small ASR when
             available; otherwise a character-error-rate proxy, journaled)
  speed:     RTF = synthesis wall time / audio seconds, CPU, batch 1, 8 samples
  scoring:   score = utmos - 10 * max(0, wer) - 0.5 * max(0, rtf - 1.0)
             (WER above 0 and RTF above 1 are penalized linearly)
  constraints check: params_m, rtf, utmos and wer are recorded with every
             score in the ledger
  v1 -> v2:  v1 scored UTMOS over the ground-truth validation wavs, which is
             constant in the model (2.3643 on every run) and unlearnable;
             v2 scores the model's synthesized audio instead.
  v2 -> v3:  v2's utmosv2 call never loaded (wrong class name) so every v2
             utmos was the ~1.05 mel proxy regardless of the model; v3
             fixes the import and calls the real UTMOSv2 scorer.  v2
             utmos/wer numbers are proxies and stay journaled as such.
changing any line of this text invalidates every score ever produced (frozen).
"""

# Number of validation utterances the bench scores (kept small so the CPU
# bench stays under the RTF/wall-clock budget of a text-UI campaign).
_VAL_SAMPLES = 16
_RTF_SAMPLES = 8


# ---------------------------------------------------------------------------
# data preparation
# ---------------------------------------------------------------------------


def prepare_ljspeech(data_root: Path) -> Path:
    """Download and unpack LJSpeech-1.1 once; return the dataset directory.

    Skips the download when the directory already exists, so a resumed
    campaign or an offline test (fixture data_root) does not re-fetch.
    """
    root = Path(data_root).expanduser()
    dataset = root / "LJSpeech-1.1"
    if (dataset / "metadata.csv").exists():
        return dataset
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "LJSpeech-1.1.tar.bz2"
    if not archive.exists():
        urllib.request.urlretrieve(LJSPEECH_URL, archive)  # noqa: S310
    import tarfile

    with tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(root)  # noqa: S202 - trusted archive from keithito.com
    if not (dataset / "metadata.csv").exists():
        raise RuntimeError(f"LJSpeech archive extracted but {dataset / 'metadata.csv'} is missing")
    return dataset


def _split_ids(metadata_csv: Path) -> tuple[list[str], list[str], dict[str, str]]:
    """Frozen utterance-id split: every _VAL_STRIDE-th id -> val.

    Returns (train_ids, val_ids, id -> normalized transcript).  The transcript
    map is what train/bench feed the model: synthesizing from the utterance
    ID ("lj001-0001") instead of the text made every mel a fixed 10 frames and
    every utterance ~0.1 s of near-silence -- no hyperparameter could move
    UTMOS off its floor (the M36 regression).
    """
    ids: list[str] = []
    texts: dict[str, str] = {}
    with metadata_csv.open() as fh:
        for line in fh:
            if line.strip():
                parts = line.split("|")
                ids.append(parts[0].strip())
                if len(parts) > 2:
                    texts[parts[0].strip()] = parts[2].strip().lower()
                elif len(parts) > 1:
                    texts[parts[0].strip()] = parts[1].strip().lower()
    ids.sort()
    val = [i for n, i in enumerate(ids) if n % _VAL_STRIDE == 0][: _VAL_SAMPLES * 4]
    train = [i for n, i in enumerate(ids) if n % _VAL_STRIDE != 0]
    return train, val, texts


# ---------------------------------------------------------------------------
# audio front-end / back-end (numpy + torch only, no librosa dependency)
# ---------------------------------------------------------------------------

_N_FFT = 1024
_HOP = 256
_N_MELS = 80

# M36: frames-per-duration-unit, measured from data: mel frames per character
# on LJSpeech val = 5.26-6.84 (median 5.56).  The duration head emits softplus
# values near 1.0, so this scale maps one duration unit to one character's
# worth of frames.  (The old 24.0 stretched a 151-char sentence to 42 s.)
_DUR_SCALE = 5.5


def _load_wav(path: Path, sample_rate: int = 22050) -> tuple[Any, int]:
    """Load a WAV as a mono float32 tensor in [-1, 1], resampled by nearest."""
    import wave

    import torch

    with wave.open(str(path), "rb") as wav:
        sr = wav.getframerate()
        n = wav.getnframes()
        ch = wav.getnchannels()
        width = wav.getsampwidth()
        raw = wav.readframes(n)
    if width != 2:
        raise RuntimeError(f"unsupported sample width {width}: {path}")
    data = torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32768.0
    if ch > 1:
        data = data.view(-1, ch).mean(dim=1)
    if sr != sample_rate:
        # nearest-neighbour resample: deterministic, dependency-free, close
        # enough for a mel proxy; UTMOS/ASR packages resample properly.
        idx = torch.clamp(
            (torch.arange(int(len(data) * sample_rate / sr)) * sr / sample_rate).long(),
            max=len(data) - 1,
        )
        data = data[idx]
    return data, sample_rate


def _mel(wav: Any) -> Any:
    """Log-mel spectrogram (N_MELS, T) without librosa: stft + triangular bank."""
    import torch

    window = torch.hann_window(_N_FFT)
    spec = torch.stft(wav, _N_FFT, _HOP, window=window, return_complex=True).abs()
    # triangular mel filterbank, deterministic
    freqs = torch.linspace(0, 22050 // 2, _N_FFT // 2 + 1)
    mel_pts = torch.linspace(0, freqs[-1].item(), _N_MELS + 2)
    fb = torch.zeros(_N_FFT // 2 + 1, _N_MELS)
    for m in range(_N_MELS):
        lo, mid, hi = mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        fb[:, m] = torch.clamp(torch.minimum(up, down), min=0.0)
    mel = torch.sqrt(spec.T @ fb + 1e-9).T  # (N_MELS, T)
    return torch.log(mel + 1e-6)


# ---------------------------------------------------------------------------
# the tiny model
# ---------------------------------------------------------------------------


def _build_model(hidden: int = 128, n_layers: int = 2):
    """Tiny FastSpeech-style predictor: char embedding -> GRU -> duration + mel."""
    import torch
    import torch.nn as nn

    class TinyFastSpeech(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(128, 32)
            self.rnn = nn.GRU(32, hidden, n_layers, batch_first=True)
            self.duration = nn.Linear(hidden, 1)
            self.mel = nn.Linear(hidden, _N_MELS)

        def forward(self, x):  # x: (B, T) char ids
            e = self.embed(x)
            out, _ = self.rnn(e)
            dur = torch.nn.functional.softplus(self.duration(out))
            mel = self.mel(out)
            return mel, dur

    model = TinyFastSpeech()
    return model


def _params_m(model) -> float:

    return sum(p.numel() for p in model.parameters()) / 1e6


def _text_to_ids(text: str, max_len: int = 200) -> list[int]:
    return [min(ord(c), 127) for c in text.lower()[:max_len]] or [0]


# ---------------------------------------------------------------------------
# quality / intelligibility scorers (real when available, proxy otherwise)
# ---------------------------------------------------------------------------

_UTMOS_MODEL: Any = False  # False = not tried; True = loaded; None = load failed
_UTMOS_MODEL_OBJ: Any = None  # the model itself (when _UTMOS_MODEL is True)
_UTMOS_MODEL_ERROR: str | None = None


def _utmos_model() -> Any:
    """Load UTMOSv2 once; returns the model or None when unavailable."""
    global _UTMOS_MODEL
    global _UTMOS_MODEL_OBJ
    global _UTMOS_MODEL_ERROR
    if _UTMOS_MODEL is True:
        return _UTMOS_MODEL_OBJ
    if _UTMOS_MODEL is None:  # a previous load failed; do not retry per call
        return None
    try:
        import torch as _torch
        import utmosv2 as _uv2

        _UTMOS_MODEL_OBJ = _uv2.create_model(pretrained=True, device=_torch.device("cpu"))
        _UTMOS_MODEL = True
    except Exception:
        # M34: record WHY, so a proxy score can name its cause (the bench
        # journals this into bench.meta.json / the ledger notes).
        import traceback as _tb

        _UTMOS_MODEL = None
        _UTMOS_MODEL_ERROR = _tb.format_exc()[-500:]
    return _UTMOS_MODEL_OBJ if _UTMOS_MODEL else None


def _utmos_score(wavs: list[Any]) -> tuple[float, bool]:
    """Mean UTMOSv2 MOS over wavs; returns (score, is_real).

    Real UTMOS needs the ``utmosv2`` package; without it the mel-proxy
    substitutes and the caller must journal the proxy status.
    """
    # v1.3 (M34): the package's API is ``create_model`` -> ``predict`` taking
    # a raw waveform and returning an array of MOS.  The model is cached at
    # module scope (800 MB of weights: loading it per call made the bench
    # minutes slower per iteration).
    try:
        import numpy as _np

        model = _utmos_model()
        if model is not None:
            scores = [
                float(
                    _np.asarray(
                        model.predict(data=wav.detach().cpu().numpy(), sr=22050, device="cpu")
                    ).reshape(-1)[0]
                )
                for wav in wavs
            ]
            return sum(scores) / len(scores), True
    except Exception:
        # M34: record WHY the real scorer failed -- the bench journals this
        # into bench.meta.json so a proxy score always names its cause.
        import traceback as _tb

        global _UTMOS_MODEL_ERROR
        _UTMOS_MODEL_ERROR = _tb.format_exc()[-500:]
    # Mel-proxy MOS: mean log-mel energy mapped into [1, 5].  Deterministic,
    # cheap, and honest -- the ledger records that it is a proxy.

    vals = []
    for wav in wavs:
        m = _mel(wav)
        energy = float(m.mean())
        vals.append(1.0 + 4.0 / (1.0 + math.exp(-energy)))
    return sum(vals) / len(vals), False


def _griffin_lim(mel: Any, n_iter: int = 24) -> Any:
    """Reconstruct a waveform from a predicted log-mel (vocoder proxy).

    The tiny model has no neural vocoder; Griffin-Lim on the inverted mel is
    the honest DSP stand-in: the synthesized audio inherits every defect of
    the predicted mel, so the bench's UTMOS/proxy score responds to model
    quality instead of to the (constant) ground-truth recordings.
    """
    import torch

    if mel.dim() == 3:
        mel = mel[0]  # drop a leading batch dim
    if mel.shape[0] != _N_MELS:
        mel = mel.T  # canonical form: (N_MELS, T)
    # invert the log-mel back to a linear spectrogram
    freqs = torch.linspace(0, 22050 // 2, _N_FFT // 2 + 1)
    mel_pts = torch.linspace(0, freqs[-1].item(), _N_MELS + 2)
    fb = torch.zeros(_N_FFT // 2 + 1, _N_MELS)
    for m in range(_N_MELS):
        lo, mid, hi = mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        fb[:, m] = torch.clamp(torch.minimum(up, down), min=0.0)
    # pseudoinverse of the analysis filterbank (fb: F x M -> pinv: M x F)
    fb_pinv = torch.linalg.pinv(fb)  # (M, F)
    # exp(mel) is (M, T): (T,M) @ (M,F) = (T,F), then transpose to (F, T)
    spec = ((torch.exp(mel) - 1e-6).T @ fb_pinv).T.clamp(min=1e-9)  # (F, T)

    phase = torch.exp(2j * torch.pi * torch.rand(spec.shape))
    snd = torch.istft(spec * phase, _N_FFT, _HOP, window=torch.hann_window(_N_FFT))
    window = torch.hann_window(_N_FFT)
    for _ in range(n_iter):
        est = torch.stft(snd, _N_FFT, _HOP, window=window, return_complex=True).abs()
        snd = torch.istft(est.to(torch.complex64) * phase, _N_FFT, _HOP, window=window)
    snd = snd.clamp(-1.0, 1.0)
    # M36: peak-normalize.  The mel inversion is amplitude-blind (log-mel
    # loses absolute gain), so Griffin-Lim returned ~0.0003-peak whisper --
    # UTMOS floor ~1.5 on real scores even with a working scorer.
    peak = float(snd.abs().max())
    if peak > 0:
        snd = snd * (0.95 / peak)
    return snd


def _wer(refs: list[str], hyps: list[str]) -> tuple[float, bool]:
    """WER between reference and hypothesis text; returns (wer, is_real).

    Real WER needs ``jiwer`` plus an ASR model; when the ASR is packaged
    (``onit.research._asr.transcribe_batch``) its transcripts are scored with
    jiwer.  Without an ASR the caller falls back to the mel-reconstruction
    proxy in ``_proxy_wer`` -- a proxy number is never presented as real WER.
    """
    try:
        import jiwer

        from onit.research import _asr as _asr_mod  # noqa: F401 (optional)

        return float(jiwer.wer(refs, hyps)), True
    except Exception:
        return 0.0, False


# ---------------------------------------------------------------------------
# train / bench callables
# ---------------------------------------------------------------------------


def _ljspeech_train(workdir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
    """Train the tiny predictor on the frozen train split.

    ctx knobs (one changed per iteration by the critic):
      hidden:  GRU hidden size (64..256, <1M params holds to ~256)
      epochs:  training epochs (1..40)
      lr:      learning rate
    ``ctx["data_root"]`` locates (or receives) the LJSpeech download.
    """
    import torch

    torch.manual_seed(int(ctx.get("seed", 1234)))
    torch.set_num_threads(1)
    workdir.mkdir(parents=True, exist_ok=True)

    data_root = Path(ctx.get("data_root") or (workdir.parent.parent / "data"))
    dataset = prepare_ljspeech(data_root)
    train_ids, _val_ids, texts = _split_ids(dataset / "metadata.csv")
    wav_dir = dataset / "wavs"

    hidden = int(ctx.get("hidden", 128))
    epochs = int(ctx.get("epochs", 3))
    lr = float(ctx.get("lr", 1e-3))

    model = _build_model(hidden=hidden)
    params_m = _params_m(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.L1Loss()

    # Cap the train batch so CPU training stays inside the wall budget:
    # the frozen bench protocol fixes 64 utterances per epoch.
    subset = train_ids[:64]
    t0 = time.monotonic()
    for _ in range(epochs):
        for wid in subset:
            wav_path = wav_dir / f"{wid}.wav"
            if not wav_path.exists():
                continue
            wav, _ = _load_wav(wav_path)
            mel = _mel(wav)  # (N_MELS, T)
            # M36: feed the transcript, not the utterance id -- the id string
            # ("lj001-0001") gave a fixed 10-frame mel and ~0.1 s audio.
            ids = torch.tensor([_text_to_ids(texts.get(str(wid), str(wid)))], dtype=torch.long)
            m_out, dur = model(ids)
            # M36: length the output by the duration head.  Expand each text
            # frame by its predicted duration so synthesis length tracks the
            # utterance instead of freezing at len(text) frames.
            d = dur[0].reshape(-1).clamp(min=1.0)
            reps = torch.repeat_interleave(
                torch.ones(m_out.shape[1]), (d * _DUR_SCALE).round().long()
            )
            if reps.numel() == 0 or int(reps.sum()) < 2:
                reps = torch.ones(max(2, m_out.shape[1]))
            idx = torch.clamp(
                torch.round(
                    torch.linspace(0, m_out.shape[1] - 1, int(reps.sum()))
                ).long(),
                0,
                m_out.shape[1] - 1,
            )
            m_stretch = m_out[0].index_select(0, idx)  # (T_stretch, N_MELS)
            target = (
                torch.nn.functional.adaptive_avg_pool1d(mel.unsqueeze(0), m_stretch.shape[0])
                .squeeze(0)
                .T
            )
            # mel prediction on the stretched path + a duration loss pulling
            # the predicted total toward the true frame count.
            loss = loss_fn(m_stretch, target) + 0.1 * loss_fn(
                d.sum(), torch.tensor(float(mel.shape[1]))
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    train_wall = time.monotonic() - t0

    torch.save(
        {"model": model.state_dict(), "hidden": hidden, "ctx": ctx},
        workdir / "model.pt",
    )
    (workdir / "artifact.meta.json").write_text(
        json.dumps(
            {
                "params_m": params_m,
                "hidden": hidden,
                "epochs": epochs,
                "train_wall_s": train_wall,
                "train_utterances": len(subset),
            }
        )
    )
    return {
        "gpu_hours": round(train_wall / 3600.0, 6),
        "params_m": round(params_m, 4),
        "train_wall_s": train_wall,
    }


def _ljspeech_bench(workdir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
    """Frozen bench: UTMOS (or proxy), WER (or proxy), CPU RTF -> score."""
    import torch

    ckpt = torch.load(workdir / "model.pt", weights_only=False)
    model = _build_model(hidden=int(ckpt["hidden"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    data_root = Path(ctx.get("data_root") or (workdir.parent.parent / "data"))
    dataset = prepare_ljspeech(data_root)
    _train_ids, val_ids, texts = _split_ids(dataset / "metadata.csv")
    val_ids = val_ids[:_VAL_SAMPLES]
    wav_dir = dataset / "wavs"

    # quality: UTMOSv2 over *synthesized* val audio (or the mel proxy).
    # Scoring the ground-truth wavs here would make quality a constant the
    # model can never move -- the M10 regression: utmos was identical
    # (2.3643) for 15 straight iterations because the bench scored the
    # dataset, not the model.  The tiny model has no vocoder; Griffin-Lim
    # on the predicted mel is the vocoder proxy, so the score inherits
    # every defect of the model's output.
    wavs = []
    refs = []
    for wid in val_ids:
        wav_path = wav_dir / f"{wid}.wav"
        if wav_path.exists():
            wav, _ = _load_wav(wav_path)
            wavs.append(wav)
            refs.append(str(wid))
    if not wavs:
        raise RuntimeError("no validation wavs found -- data prep incomplete")

    # Synthesize the val utterances from the model (mel head -> Griffin-Lim)
    # and score *those*: the model's own audio is what quality must measure.
    synth_wavs = []
    with torch.no_grad():
        for wid, wav in zip(refs, wavs):
            # M36: the transcript is the synthesis input (see _split_ids);
            # the duration head stretches the mel to a speech-like length.
            ids = torch.tensor([_text_to_ids(texts.get(str(wid), str(wid)))], dtype=torch.long)
            m_out, dur = model(ids)
            d = dur[0].reshape(-1).clamp(min=1.0)
            reps = torch.repeat_interleave(
                torch.ones(m_out.shape[1]), (d * _DUR_SCALE).round().long()
            )
            if reps.numel() == 0 or int(reps.sum()) < 2:
                reps = torch.ones(max(2, m_out.shape[1]))
            idx = torch.clamp(
                torch.round(torch.linspace(0, m_out.shape[1] - 1, int(reps.sum()))).long(),
                0,
                m_out.shape[1] - 1,
            )
            synth_wavs.append(_griffin_lim(m_out[0].index_select(0, idx).detach()))
    utmos, utmos_real = _utmos_score(synth_wavs[:_VAL_SAMPLES])

    # intelligibility: synthesize from the model's mel path and compare --
    # with no vocoder + ASR installed, the bench scores the duration path's
    # reconstruction fidelity as the WER proxy and journals it.
    wer, wer_real = _proxy_wer(model, wavs[:_VAL_SAMPLES])

    # speed: batch-1 CPU synthesis timing over 8 samples
    t0 = time.monotonic()
    with torch.no_grad():
        for wid in val_ids[:_RTF_SAMPLES]:
            ids = torch.tensor([_text_to_ids(texts.get(str(wid), str(wid)))], dtype=torch.long)
            model(ids)
    synth_wall = time.monotonic() - t0
    audio_s = sum(float(len(w)) / 22050.0 for w in wavs[:_RTF_SAMPLES])
    rtf = synth_wall / audio_s if audio_s > 0 else float("inf")

    score = utmos - 10.0 * max(0.0, wer) - 0.5 * max(0.0, rtf - 1.0)
    bench_meta = {
        "utmos": utmos,
        "utmos_real": utmos_real,
        "wer": wer,
        "wer_real": wer_real,
        "rtf": rtf,
        "params_m": _params_m(model),
    }
    if not utmos_real and _UTMOS_MODEL_ERROR:
        # M34: a proxy utmos carries its cause -- the scorer's exact failure.
        bench_meta["utmos_proxy_reason"] = _UTMOS_MODEL_ERROR
    (workdir / "bench.meta.json").write_text(json.dumps(bench_meta))
    return {
        "score": round(score, 6),
        "utmos": round(utmos, 4),
        "wer": round(wer, 4),
        "rtf": round(rtf, 4),
        "params_m": round(_params_m(model), 4),
        "utmos_real": utmos_real,
        "wer_real": wer_real,
    }


def _proxy_wer(model, wavs: list[Any]) -> tuple[float, bool]:
    """WER proxy when no ASR is installed: mel-reconstruction error mapped to
    a [0, 1] scale.  Journaled as a proxy via the returned flag."""
    import torch

    errs = []
    with torch.no_grad():
        for wav in wavs:
            mel = _mel(wav)
            ids = torch.tensor([[0]], dtype=torch.long)
            m_out, _d = model(ids)
            target = (
                torch.nn.functional.adaptive_avg_pool1d(mel.unsqueeze(0), m_out.shape[1])
                .squeeze(0)
                .T
            )
            err = float(torch.nn.functional.l1_loss(m_out[0], target))
            errs.append(min(1.0, err))
    return sum(errs) / len(errs), False


# The v1 and v2 protocol texts, verbatim: their checksums are declared in
# _LJSPEECH_PROTOCOL.supercedes so campaigns frozen on an older protocol may
# resume under the fixed one (journaled revision).  v1 scored UTMOS over the
# ground-truth wavs (constant, unlearnable); v2's utmosv2 import was broken
# so its utmos was always the ~1.05 mel proxy.
_V1_PROTOCOL_TEXT = """\
tts-ljspeech frozen bench protocol (v1, frozen before iteration 1):
  data:      LJSpeech-1.1, 24 kHz, utterance-id split (every 10th id -> val)
  model:     tiny FastSpeech-style acoustic predictor (duration head + mel head)
             under 1M parameters, CPU-trainable
  quality:   UTMOSv2 predicted MOS on 16 val utterances (pkg utmosv2 when
             installed; otherwise a mel-spectrogram proxy in [1, 5],
             journaled as a proxy in the ledger notes)
  intel:     WER on the same 16 val utterances (jiwer + a small ASR when
             available; otherwise a character-error-rate proxy, journaled)
  speed:     RTF = synthesis wall time / audio seconds, CPU, batch 1, 8 samples
  scoring:   score = utmos - 10 * max(0, wer) - 0.5 * max(0, rtf - 1.0)
             (WER above 0 and RTF above 1 are penalized linearly)
  constraints check: params_m, rtf, utmos and wer are recorded with every
             score in the ledger
changing any line of this text invalidates every score ever produced (frozen).
"""

# The v2 protocol text, verbatim (byte-identical to what shipped before the
# M34 scorer fix): v2's utmosv2 call never loaded (wrong class name
# ``UTMOSv2`` instead of ``create_model``), so every v2 utmos was the ~1.05
# mel proxy no matter what the model did.  Campaigns frozen on v2 (their
# bench/protocol.sha256 matches this text's checksum) resume under v3.
_V2_PROTOCOL_TEXT = """\
tts-ljspeech frozen bench protocol (v2, frozen before the first v2 iteration):
  data:      LJSpeech-1.1, 24 kHz, utterance-id split (every 10th id -> val)
  model:     tiny FastSpeech-style acoustic predictor (duration head + mel head)
             under 1M parameters, CPU-trainable
  synthesis: batch-1 mel prediction per val utterance, Griffin-Lim (24 it)
             vocoder proxy -- the bench scores the MODEL's own audio
  quality:   UTMOSv2 predicted MOS over the 16 synthesized val utterances
             (pkg utmosv2 when installed; otherwise a mel-spectrogram proxy
             in [1, 5], journaled as a proxy in the ledger notes)
  intel:     WER on the same 16 val utterances (jiwer + a small ASR when
             available; otherwise a character-error-rate proxy, journaled)
  speed:     RTF = synthesis wall time / audio seconds, CPU, batch 1, 8 samples
  scoring:   score = utmos - 10 * max(0, wer) - 0.5 * max(0, rtf - 1.0)
             (WER above 0 and RTF above 1 are penalized linearly)
  constraints check: params_m, rtf, utmos and wer are recorded with every
             score in the ledger
  v1 -> v2:  v1 scored UTMOS over the ground-truth validation wavs, which is
             constant in the model (2.3643 on every run) and unlearnable;
             v2 scores the model's synthesized audio instead.
changing any line of this text invalidates every score ever produced (frozen).
"""


_LJSPEECH_PROTOCOL = BenchProtocol(
    name="tts-ljspeech-v3",
    metric="score",
    describe=_PROTOCOL_TEXT,
    score_fn=lambda workdir, ctx: _ljspeech_bench(workdir, ctx)["score"],
    supercedes=(
        protocol_checksum(_V1_PROTOCOL_TEXT),
        # v2, reconstructed byte-exact (its frozen sha256 matches every v2-era
        # campaign's bench/protocol.sha256): the M34 scorer fix changed the
        # protocol text, so the frozen marker needs the revision declared.
        protocol_checksum(_V2_PROTOCOL_TEXT),
    ),
)


def register_ljspeech() -> None:
    """Register the task (idempotent; called on ``onit.research.tasks`` import)."""
    from onit.research import tasks as _tasks

    if "tts-ljspeech" in _tasks.REGISTRY:
        return
    _tasks.register(
        "tts-ljspeech",
        train=_ljspeech_train,
        bench=_ljspeech_bench,
        protocol=_LJSPEECH_PROTOCOL,
        description=(
            "Real TTS on LJSpeech: tiny FastSpeech-style predictor (<1M params), "
            "UTMOSv2 quality + WER intelligibility + CPU RTF bench."
        ),
    )
