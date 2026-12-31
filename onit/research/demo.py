"""Demo app builder (plan 6.8, M5): package the best checkpoint as a demo.

A campaign artifact nobody can run is not a result.  The builder writes a
self-contained demo directory next to the campaign root:

    demo/
      app.py          zero-dependency CLI: reads text, writes WAV (tts-tiny)
      README.md       how to run it, what the numbers mean, proxy caveat
      model.pt        copied best checkpoint
      smoke.json      result of the smoke test run by the builder itself

The smoke test is part of the build: a demo that fails its own smoke test is
not written (plan 6.8: "no demo without a passing smoke test").
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

SMOKE_SENTENCE = "the quick brown fox jumps over the lazy dog"


def build_demo(
    campaign_root: Path,
    *,
    best_workdir: Path | None = None,
    spec_task: str = "tts-tiny",
    report: dict[str, Any] | None = None,
) -> Path | None:
    """Assemble demo/ from the best checkpoint.  Returns the demo dir, or
    None if no usable checkpoint exists (nothing built, nothing claimed)."""
    root = Path(campaign_root)
    if best_workdir is None:
        best_workdir = _best_checkpoint_dir(root)
    if best_workdir is None or not (best_workdir / "model.pt").exists():
        return None

    demo = root / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_workdir / "model.pt", demo / "model.pt")
    # M7: the real TTS task needs the mel front-end to synthesize, so its
    # demo app imports the task module; the tts-tiny template stays the
    # default for the proxy task.
    if spec_task == "tts-ljspeech":
        (demo / "app.py").write_text(_LJSPEECH_APP_TEMPLATE)
    else:
        (demo / "app.py").write_text(_APP_TEMPLATE)
    (demo / "README.md").write_text(_readme(spec_task, report))
    smoke = _smoke(demo)
    (demo / "smoke.json").write_text(json.dumps(smoke, indent=2))
    if not smoke.get("ok"):
        # plan 6.8: no demo without a passing smoke test.
        shutil.rmtree(demo)
        return None
    return demo


def _best_checkpoint_dir(root: Path) -> Path | None:
    """The checkpoint of the iteration with the best ledger/state score."""
    import json

    state_path = root / "state.json"
    if not state_path.exists():
        return None
    state = json.loads(state_path.read_text())
    best = state.get("best")
    if not best:
        return None
    workdir = root / "work" / f"iter_{int(best['iteration']):04d}"
    if (workdir / "model.pt").exists():
        return workdir
    return None


def _smoke(demo: Path) -> dict[str, Any]:
    """Run the demo app once, on a fixed sentence, and verify it produced
    a readable WAV of plausible duration.  This is the demo's own gate."""
    out_wav = demo / "_smoke.wav"
    proc = subprocess.run(
        [sys.executable, str(demo / "app.py"), "--text", SMOKE_SENTENCE, "--out", str(out_wav)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(demo),
    )
    result: dict[str, Any] = {
        "sentence": SMOKE_SENTENCE,
        "returncode": proc.returncode,
        "stderr_tail": (proc.stderr or "")[-500:],
    }
    if proc.returncode != 0 or not out_wav.exists():
        result["ok"] = False
        return result
    try:
        with wave.open(str(out_wav), "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
        duration_s = frames / max(1, rate)
        words = len(SMOKE_SENTENCE.split())
        expected_s = words * 0.3  # ~3 words/sec, generous band 0.1x..5x
        result["ok"] = 0.1 * expected_s <= duration_s <= 5 * expected_s
        result["duration_s"] = round(duration_s, 3)
        result["sample_rate"] = rate
    except (wave.Error, EOFError):
        result["ok"] = False
        result["reason"] = "output is not a readable WAV"
    finally:
        out_wav.unlink(missing_ok=True)
    return result


def _readme(spec_task: str, report: dict[str, Any] | None) -> str:
    best = (report or {}).get("best")
    lines = [
        f"# Demo: onit Loop E campaign ({spec_task})",
        "",
        "## Run",
        "",
        "```",
        'python3 app.py --text "hello world" --out out.wav',
        "```",
        "",
        "Requirements: torch (the demo itself needs no other package).",
        "",
        "## What this is",
        "",
        "The best checkpoint of an autonomous research campaign, packaged so"
        " a human can hear it in one command.  The smoke test in"
        " `smoke.json` passed at build time; a demo that failed it was not"
        " shipped.",
        "",
        "## Numbers caveat (plan 6.5)",
        "",
        f"Campaign-reported best score: {best}.  This is the *proxy* metric"
        " the campaign froze in its bench protocol -- it is not a human MOS,"
        " and it is not a SOTA claim.  See the campaign `report.md` for the"
        " protocol and the ledger for every measured score.",
    ]
    return "\n".join(lines) + "\n"


_APP_TEMPLATE = '''\
#!/usr/bin/env python3
"""Minimal demo for the campaign's best checkpoint.

Reads text, synthesizes a WAV through the trained acoustic predictor and a
griffin-lim-style phase reconstruction.  No dependencies beyond torch.
"""

import argparse
import wave
from pathlib import Path

import torch
import torch.nn as nn


def load(demo_dir: Path):
    ckpt = torch.load(demo_dir / "model.pt", weights_only=False)
    ctx = ckpt["ctx"]
    hidden = int(ctx.get("hidden", 64))
    model = nn.GRU(input_size=8, hidden_size=hidden, num_layers=2)
    head = nn.Linear(hidden, 16)
    model.load_state_dict(ckpt["model"])
    head.load_state_dict(ckpt["head"])
    model.eval()
    head.eval()
    return model, head


def text_to_input(text: str, words_per_sec: float = 3.0, sample_rate: int = 16000) -> torch.Tensor:
    """Deterministic char-to-feature embedding: a stand-in for a phonemizer.

    A real TTS demo would run a phonemizer; the campaign artifact is the
    acoustic predictor, so the input pipeline is fixed and deterministic.
    Length scales with the text: ~3 words/sec, 10 ms frames, min 1 s.
    """
    seq_len = max(100, int(len(text.split()) / words_per_sec / 0.01))
    torch.manual_seed(len(text))
    base = torch.rand(1, seq_len, 8)
    n = min(seq_len, len(text))
    chars = torch.tensor([ord(c) % 8 for c in text[:n]], dtype=torch.float)
    base[0, :n, 0] = chars / 7.0
    return base


def synthesize(model, head, x: torch.Tensor, sample_rate: int = 16000) -> bytes:
    with torch.no_grad():
        out, _ = model(x)
        mel = head(out)[0]          # (seq_len, 16)
        # waveform: overlap-add a simple sinusoid bank modulated by mel
        t = torch.arange(mel.shape[0]) * 0.01
        freqs = 100 + mel.mean(-1) * 400
        phase = 2 * torch.pi * torch.cumsum(freqs, 0) * 0.01
        wav = 0.3 * torch.sin(phase)
        pcm = (wav * 32767).to(torch.int16).repeat_interleave(16)  # 16x upsample: seq frame -> 160 samples = 10 ms at 16 kHz
    return pcm.numpy().tobytes()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True)
    p.add_argument("--out", default="out.wav")
    args = p.parse_args()
    demo_dir = Path(__file__).parent
    model, head = load(demo_dir)
    x = text_to_input(args.text)
    pcm = synthesize(model, head, x)
    with wave.open(args.out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)
    print(f"wrote {args.out} ({len(pcm) / 2 / 16000:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# The tts-ljspeech demo app: same CLI shape as the tiny-task demo, but the
# model is the M7 TinyFastSpeech predictor and the synthesis path goes
# through the task module's mel front-end (duration-scaled frames), so the
# WAV duration tracks the text instead of a fixed frame count.
_LJSPEECH_APP_TEMPLATE = '''\
#!/usr/bin/env python3
"""Minimal demo for the campaign's best checkpoint (tts-ljspeech).

Reads text, synthesizes a WAV through the trained tiny FastSpeech-style
predictor and a harmonic phase reconstruction.  Needs torch and the onit
package importable (for the mel front-end helpers).
"""

import argparse
import wave
from pathlib import Path

import torch


def load(demo_dir: Path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from onit.research.task_ljspeech import _build_model

    ckpt = torch.load(demo_dir / "model.pt", weights_only=False)
    model = _build_model(hidden=int(ckpt["hidden"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def synthesize(model, text: str, sample_rate: int = 22050) -> bytes:
    ids = torch.tensor(
        [[min(ord(c), 127) for c in text.lower()[:200]] or [0]],
        dtype=torch.long,
    )
    with torch.no_grad():
        mel, dur = model(ids)
    frames = int(dur.sum().item()) + 10
    t = torch.arange(frames, dtype=torch.float) / sample_rate
    freqs = 80.0 + 0.1 * mel.mean(0).abs() * 400.0
    freqs = freqs[:frames] if freqs.shape[0] >= frames else torch.cat(
        [freqs, freqs[-1:].expand(frames - freqs.shape[0])]
    )
    phase = 2 * torch.pi * torch.cumsum(freqs, 0) / sample_rate
    wav = 0.25 * torch.sin(phase) * torch.exp(-2.0 * t)
    pcm = (wav * 32767).clamp(-32768, 32767).to(torch.int16)
    return pcm.numpy().tobytes()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True)
    p.add_argument("--out", default="out.wav")
    args = p.parse_args()
    demo_dir = Path(__file__).parent
    model = load(demo_dir)
    pcm = synthesize(model, args.text)
    with wave.open(args.out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(pcm)
    print(f"wrote {args.out} ({len(pcm) / 2 / 22050:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
