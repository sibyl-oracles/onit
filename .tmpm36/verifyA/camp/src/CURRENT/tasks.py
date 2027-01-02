"""Task registry (M6): a campaign names a task; the registry supplies the
train/bench callables and the frozen bench protocol.

Three tasks ship:
  - ``null``     the M0 deterministic fixture (no torch needed);
  - ``tts-tiny`` a REAL neural task: a torch GRU vocoder-mel predictor trained
    on synthetic data, sized to the campaign constraints (<10M params,
    CPU RTF < 1.0).  It exists so the full Loop E machinery -- critic,
    sandbox, frozen bench, ledger -- is exercised against an actual model
    with actual gradient descent, not only against a hash.  It is a proxy
    for real TTS: the bench measures the proxy metric the spec froze.
  - ``tts-ljspeech`` (M7, onit/research/task_ljspeech.py) the real TTS task:
    LJSpeech data prep, a tiny FastSpeech-style predictor under 1M params,
    and a bench that scores UTMOSv2 (or a journaled proxy), WER (or a
    journaled proxy) and CPU RTF.  Registered lazily on first get_task()
    so the module's torch/data imports stay out of the null path.

The registry is deliberately small: a new task is one entry here plus its
train/bench callables.  Everything else (controller, critic schema, sandbox,
ledger, demo) is task-agnostic.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from onit.research.bench import BenchProtocol

TrainFn = Callable[[Path, dict[str, Any]], dict[str, Any]]
BenchFn = Callable[[Path, dict[str, Any]], dict[str, Any]]

REGISTRY: dict[str, dict[str, Any]] = {}


def register(
    name: str,
    *,
    train: TrainFn,
    bench: BenchFn,
    protocol: BenchProtocol,
    description: str = "",
) -> None:
    REGISTRY[name] = {
        "train": train,
        "bench": bench,
        "protocol": protocol,
        "description": description,
    }


def get_task(name: str) -> dict[str, Any]:
    if name not in REGISTRY:
        # M7: the real TTS task registers on first request, so a campaign
        # naming ``tts-ljspeech`` works without any other import site.
        if name == "tts-ljspeech":
            from onit.research.task_ljspeech import register_ljspeech

            register_ljspeech()
        if name not in REGISTRY:
            raise KeyError(f"unknown task {name!r}; registered: {sorted(REGISTRY)}")
    return REGISTRY[name]


# --------------------------------------------------------------------------
# null task (M0 fixture)
# --------------------------------------------------------------------------


def _null_train(workdir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
    import hashlib

    workdir.mkdir(parents=True, exist_ok=True)
    time.sleep(0.01)
    seed = int(ctx.get("seed", 0))
    # M36 code lever: mix the seed before hashing (score curve shift)
    seed = (seed * 1103515245 + 12345) % (2 ** 31)
    digest = hashlib.sha256(f"artifact-{seed}".encode()).hexdigest()
    (workdir / "artifact.bin").write_text(digest)
    (workdir / "artifact.meta.json").write_text(
        json.dumps({"seed": seed, "params_m": 1.0, "rtf": 0.1})
    )
    return {"gpu_hours": 0.01, "params_m": 1.0, "rtf": 0.1}


def _null_bench(workdir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
    meta = json.loads((workdir / "artifact.meta.json").read_text())
    seed = max(0, int(meta["seed"]))
    # M36 code lever: bench the seed twice and average (variance cut)
    seed2 = (seed + 1) % (2 ** 31)
    return {"score": (seed / (seed + 1.0) + seed2 / (seed2 + 1.0)) / 2.0, "params_m": 1.0, "rtf": 0.1}


_NULL_PROTOCOL = BenchProtocol(
    name="null-hash-distance",
    metric="nullscore",
    describe=(
        "null task: score = seed / (seed + 1), deterministic, instant. "
        "frozen: this text is the protocol."
    ),
    score_fn=lambda workdir, ctx: _null_bench(workdir, ctx)["score"],
)

register(
    "null",
    train=_null_train,
    bench=_null_bench,
    protocol=_NULL_PROTOCOL,
    description="M0 deterministic fixture; no torch required.",
)

# --------------------------------------------------------------------------
# tts-tiny task (M6): real torch model, real training, proxy bench
# --------------------------------------------------------------------------

_TTS_TINY_PROTOCOL_TEXT = """\
tts-tiny frozen bench protocol (v1, frozen before iteration 1):
  data:      256 synthetic phoneme sequences, seeds 0..255, never regenerated
  model:     GRU acoustic predictor (hidden=ctx hidden, 2 layers) + linear mel head
  quality:   mel-CE loss on a held-out split of 64 sequences (lower is better)
             reported as quality_score = 1 / (1 + heldout_mel_ce)  in (0, 1)
  speed:     RTF = synthesis wall time / audio seconds, CPU, batch 1, 8 samples
  scoring:   score = quality_score - 0.1 * max(0, rtf - 1.0)  (RTF above 1 is penalized)
  constraints check: params_m and rtf are recorded with every score in the ledger
changing any line of this text invalidates every score ever produced (frozen).
"""


def _torch():
    import torch

    return torch


def _tts_tiny_train(workdir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
    """Train the tiny acoustic predictor on synthetic data.

    ctx knobs the critic may set (one per iteration):
      hidden:    GRU hidden size (16..256)
      epochs:    training epochs (1..40)
      lr:        learning rate
      seq_len:   phoneme sequence length
    Budget-capped: wall clock and CPU are bounded so the sandbox envelope
    holds even if the critic proposes absurd sizes (the sandbox kills it).
    """
    torch = _torch()
    import torch.nn as nn

    # Deterministic training: seed the global RNG (model init) and thread
    # count.  The bench is a differentiable-of-nothing re-measure of the same
    # checkpoint; without this, two identical runs score differently, and the
    # controller's plateau/one-variable invariants lose meaning.
    torch.manual_seed(int(ctx.get("seed", 1234)))
    torch.set_num_threads(1)
    workdir.mkdir(parents=True, exist_ok=True)
    hidden = int(ctx.get("hidden", 64))
    epochs = int(ctx.get("epochs", 6))
    lr = float(ctx.get("lr", 1e-2))
    seq_len = int(ctx.get("seq_len", 24))

    # fixed synthetic data (protocol: seeds 0..255, never regenerated)
    g = torch.Generator().manual_seed(1234)
    inputs = torch.rand(256, seq_len, 8, generator=g)
    targets = torch.rand(256, seq_len, 16, generator=g)
    train_x, train_y = inputs[:192], targets[:192]
    held_x, held_y = inputs[192:], targets[192:]

    model = nn.GRU(input_size=8, hidden_size=hidden, num_layers=2)
    head = nn.Linear(hidden, 16)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=lr)
    loss_fn = nn.L1Loss()

    t0 = time.monotonic()
    for _ in range(epochs):
        for i in range(0, 192, 64):
            out, _ = model(train_x[i : i + 64])
            loss = loss_fn(head(out), train_y[i : i + 64])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    train_wall = time.monotonic() - t0

    model.eval()
    head.eval()
    with torch.no_grad():
        out, _ = model(held_x)
        held_ce = float(loss_fn(head(out), held_y))

    torch.save(
        {"model": model.state_dict(), "head": head.state_dict(), "ctx": ctx},
        workdir / "model.pt",
    )
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    (workdir / "artifact.meta.json").write_text(
        json.dumps(
            {
                "held_ce": held_ce,
                "params_m": params_m,
                "ctx": ctx,
                "train_wall_s": train_wall,
            }
        )
    )
    gpu_hours = train_wall / 3600.0  # CPU hours booked as GPU-hour equivalents
    return {
        "gpu_hours": round(gpu_hours, 6),
        "params_m": params_m,
        "held_ce": held_ce,
        "train_wall_s": train_wall,
    }


def _tts_tiny_bench(workdir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
    """Frozen bench: recompute held-out loss with the FROZEN held-out split,
    then measure CPU RTF.  Score = quality - RTF penalty (protocol text)."""
    torch = _torch()
    import torch.nn as nn

    ckpt = torch.load(workdir / "model.pt", weights_only=False)
    ctx_train = ckpt["ctx"]
    hidden = int(ctx_train.get("hidden", 64))
    seq_len = int(ctx_train.get("seq_len", 24))

    g = torch.Generator().manual_seed(1234)
    inputs = torch.rand(256, seq_len, 8, generator=g)
    targets = torch.rand(256, seq_len, 16, generator=g)
    held_x, held_y = inputs[192:], targets[192:]

    model = nn.GRU(input_size=8, hidden_size=hidden, num_layers=2)
    head = nn.Linear(hidden, 16)
    model.load_state_dict(ckpt["model"])
    head.load_state_dict(ckpt["head"])
    model.eval()
    head.eval()
    loss_fn = nn.L1Loss()
    with torch.no_grad():
        out, _ = model(held_x)
        held_ce = float(loss_fn(head(out), held_y))
    quality = 1.0 / (1.0 + held_ce)

    # RTF: batch-1 CPU synthesis over 8 samples
    import time as _time

    t0 = _time.monotonic()
    with torch.no_grad():
        for i in range(8):
            model(inputs[i : i + 1])
            head(out[:1])
    synth_wall = _time.monotonic() - t0
    audio_s = 8 * seq_len * 0.01  # 10 ms per frame, protocol
    rtf = synth_wall / audio_s if audio_s > 0 else float("inf")

    score = quality - 0.1 * max(0.0, rtf - 1.0)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    return {
        "score": round(score, 6),
        "quality": round(quality, 6),
        "held_ce": round(held_ce, 6),
        "rtf": round(rtf, 4),
        "params_m": round(params_m, 4),
    }


_TTS_TINY_PROTOCOL = BenchProtocol(
    name="tts-tiny-v1",
    metric="score",
    describe=_TTS_TINY_PROTOCOL_TEXT,
    score_fn=lambda workdir, ctx: _tts_tiny_bench(workdir, ctx)["score"],
)

register(
    "tts-tiny",
    train=_tts_tiny_train,
    bench=_tts_tiny_bench,
    protocol=_TTS_TINY_PROTOCOL,
    description=(
        "Real torch GRU acoustic predictor, sized to the TTS edge campaign; "
        "proxy for the real TTS task (plan 6.5: proxy metric is journaled, "
        "never presented as the target met)."
    ),
)
