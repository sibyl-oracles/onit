"""Experiment runner for the null task (plan 8, M0).

The null task is a fake model: "train" copies a data file and applies a
deterministic seed-derived perturbation; "bench" scores the artifact by hash
distance.  It exists to prove the controller, budget, resume and stop
machinery before any real ML is attempted -- the same order the harness
itself was built in (ruler first, then loop).

A real task plugs in by providing a module with ``train`` and ``bench``
callables; this module is the reference implementation and the test fixture.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable


def train_null(workdir: Path, seed: int, gpu_hours: float = 0.01) -> float:
    """Produce artifact.bin whose content is a hash of the seed.

    Deterministic: same seed -> same artifact.  Returns spend (gpu hours).
    """
    workdir.mkdir(parents=True, exist_ok=True)
    time.sleep(0.01)  # simulate a little work
    digest = hashlib.sha256(f"artifact-{seed}".encode()).hexdigest()
    (workdir / "artifact.bin").write_text(digest)
    (workdir / "artifact.meta.json").write_text(
        json.dumps({"seed": seed, "gpu_hours": gpu_hours})
    )
    return gpu_hours


def bench_null(workdir: Path, target: str) -> float:
    """Score the artifact deterministically.

    The null model's quality curve is ``seed / (seed + 1)``: it improves with
    training effort and asymptotes below 1.0, so a campaign with an
    achievable goal reaches the target and one with an impossible goal runs
    into the budget ceiling.  Deterministic and instant.
    """
    meta = json.loads((workdir / "artifact.meta.json").read_text())
    seed = max(0, int(meta["seed"]))
    return seed / (seed + 1.0)


def run_subprocess(
    cmd: list[str],
    *,
    wall_clock_s: float | None = None,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Run an experiment command with a wall-clock kill switch (M3 precursor).

    Returns {returncode, wall_s, stdout_tail, stderr_tail, killed}.
    """
    start = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(cwd) if cwd else None,
        text=True,
    )
    killed = False
    try:
        out, err = proc.communicate(timeout=wall_clock_s)
    except subprocess.TimeoutExpired:
        killed = True
        proc.kill()
        out, err = proc.communicate()
    return {
        "returncode": proc.returncode,
        "wall_s": time.monotonic() - start,
        "stdout_tail": (out or "")[-2000:],
        "stderr_tail": (err or "")[-2000:],
        "killed": killed,
    }


def budget_enforcer(
    spend: dict[str, float], budget_gpu_hours: float | None
) -> Callable[[], bool]:
    """Return a callable that reports whether the budget is exhausted."""
    if budget_gpu_hours is None:
        return lambda: False
    return lambda: spend.get("gpu_hours", 0.0) >= budget_gpu_hours
