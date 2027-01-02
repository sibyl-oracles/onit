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
"""Task-dependency auto-install (M9).

A campaign that needs real data, torch, or a real scorer should not die on
``ModuleNotFoundError`` three iterations in: before the loop starts, the
missing packages for the spec's task are installed with pip and the result is
journaled to ``deps.json`` in the campaign root.

Design:

- **required** packages (numpy, torch for the neural tasks) are installed
  automatically; a failure to install is fatal to auto-launch -- the campaign
  would only burn iterations on crash loops.
- **optional** packages (utmosv2, jiwer -- the real scorers) are attempted,
  but a failure is NOT fatal: the bench journals proxy scores instead
  (the M7 invariant: a proxy is never presented as a real score).  The reply
  names which metrics will be proxies so the user can decide to install them
  by hand.
- torch is installed from the CPU wheel index on Linux (the GPU wheels pull
  a multi-GB CUDA stack a text-UI campaign does not need); macOS/Windows
  default wheels are CPU-only already.
- Everything is idempotent: a package that imports is never reinstalled.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable

# Per-task dependency manifest.  ``required`` failing to install aborts the
# launch; ``optional`` failing downgrades that metric to its journaled proxy.
TASK_DEPS: dict[str, dict[str, Any]] = {
    "null": {},
    "tts-tiny": {"required": ["numpy", "torch"]},
    "tts-ljspeech": {
        "required": ["numpy", "torch", "torchaudio"],
        # Real scorers.  Without utmosv2 the bench scores the mel proxy;
        # without jiwer (+ an ASR) it scores the character-error proxy.
        # utmosv2 is GitHub-only (no PyPI wheel): pip needs the VCS extra.
        "optional": {
            "utmosv2": {
                "meaning": "utmos (quality would be a journaled mel proxy)",
                "pip": "utmosv2 @ git+https://github.com/sarulab-speech/UTMOSv2.git",
            },
            "jiwer": "wer (intelligibility would be a journaled proxy)",
        },
    },
}

# torch CPU wheels on Linux; other platforms' default wheels are CPU-only.
_TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
_PIP_TIMEOUT_S = 1800

Progress = Callable[[dict[str, Any]], None]


def _pip_args(pkg: str, spec: str | None = None) -> list[str]:
    """pip argv for ``pkg``; ``spec`` overrides the requirement string (a
    VCS URL like ``pkg @ git+...`` for packages PyPI does not host)."""
    args = [sys.executable, "-m", "pip", "install", "--quiet", spec or pkg]
    if pkg == "torch" and platform.system() == "Linux":
        args += ["--index-url", _TORCH_CPU_INDEX]
    return args


def _pip_available() -> bool:
    """True when ``python -m pip`` works in this interpreter."""
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-m", "pip", "--version"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode == 0


def _bootstrap_pip() -> None:
    """Make ``python -m pip`` work when the interpreter ships without it.

    Some venvs (``python -m venv --without-pip``) and distro pythons lack the
    pip module entirely, which makes every ``-m pip install`` fail with
    "No module named pip" -- a cause the user cannot see from our abort
    message.  Bootstrap in order: stdlib ensurepip, then ``uv pip install``
    targeting this interpreter, then python -m ensurepip with PEP 668
    external-management disabled (distro pythons).  Raises RuntimeError with
    the collected stderr when all paths fail.
    """
    if _pip_available():
        return
    errors: list[str] = []

    # 1. stdlib ensurepip (works inside plain venvs and most pythons).
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-m", "ensurepip", "--upgrade"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode == 0 and _pip_available():
        return
    errors.append(f"ensurepip: {(proc.stderr or proc.stdout or '').strip()[-300:]}")

    # 2. uv (fast standalone installer, no pip needed on its side).
    uv = shutil.which("uv")
    if uv is not None:
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [uv, "pip", "install", "--python", sys.executable, "pip"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode == 0 and _pip_available():
            return
        errors.append(f"uv: {(proc.stderr or proc.stdout or '').strip()[-300:]}")

    # 3. ensurepip with PEP 668 external-management disabled (distro pythons
    #    that refuse ensurepip under /usr/lib/python3.x/EXTERNALLY-MANAGED).
    env = dict(**__import__("os").environ)
    env["PIP_BREAK_SYSTEM_PACKAGES"] = "1"
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-m", "ensurepip", "--upgrade", "--user"],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    if proc.returncode == 0 and _pip_available():
        return
    errors.append(f"ensurepip --user: {(proc.stderr or proc.stdout or '').strip()[-300:]}")

    raise RuntimeError(
        "pip is not available in this interpreter "
        f"({sys.executable}) and could not be bootstrapped. "
        "Tried: " + " | ".join(errors)
    )


def _missing(pkgs: list[str]) -> list[str]:
    missing = []
    for pkg in pkgs:
        mod = pkg.replace("-", "_")
        try:
            if find_spec(mod) is None:
                missing.append(pkg)
        except (ImportError, ValueError, ModuleNotFoundError):
            # A package whose own imports break mid-scan counts as missing.
            missing.append(pkg)
    return missing


def ensure_task_deps(
    task: str,
    *,
    root: Path | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Install the missing packages a task needs; journal the result.

    Returns ``{"installed": [...], "present": [...], "failed": [...],
    "proxies": [descriptions]}``.  Raises RuntimeError only when a *required*
    package cannot be installed -- optional scorer failures degrade to
    journaled proxies, never a crash.
    """
    manifest = TASK_DEPS.get(task, {})
    required = list(manifest.get("required", []))
    optional = dict(manifest.get("optional", {}))

    result: dict[str, Any] = {
        "task": task,
        "installed": [],
        "present": [],
        "failed": [],
        "proxies": [],
        "ts": time.time(),
    }

    def _emit(**fields: Any) -> None:
        if progress is not None:
            progress({"event": "dep", **fields})

    # Present packages are recorded, never reinstalled (idempotent resume).
    for pkg in required + list(optional):
        if pkg not in _missing([pkg]):
            result["present"].append(pkg)
            _emit(pkg=pkg, phase="present")

    if len(result["present"]) == len(required) + len(optional):
        return result  # everything importable -- no pip needed at all

    # Some packages are missing, so pip must work.  A venv created with
    # --without-pip (or a distro python with ensurepip stripped) has no pip
    # module: bootstrap it once, here, instead of failing every install
    # with "No module named pip".
    try:
        _bootstrap_pip()
    except RuntimeError as exc:
        for pkg in required:
            result["failed"].append(pkg)
            result.setdefault("failed_detail", {})[pkg] = str(exc)[-300:]
        result["bootstrap_failed"] = True
        if root is not None:
            path = Path(root) / "deps.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2, sort_keys=True))
        raise RuntimeError(f"pip unavailable and could not be bootstrapped: {exc}") from exc

    for pkg in required:
        if pkg in result["present"]:
            continue
        _emit(pkg=pkg, phase="installing")
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            _pip_args(pkg), capture_output=True, text=True, timeout=_PIP_TIMEOUT_S
        )
        if proc.returncode == 0:
            result["installed"].append(pkg)
            _emit(pkg=pkg, phase="installed")
        else:
            result["failed"].append(pkg)
            result.setdefault("failed_detail", {})[pkg] = (
                proc.stderr or proc.stdout or ""
            ).strip()[-300:]
            _emit(pkg=pkg, phase="failed", detail=result["failed_detail"][pkg])

    # Optional scorers: a failure is NOT fatal -- the metric degrades to its
    # journaled proxy (M7 invariant), and the reply names the proxy.
    # M18: a package that already failed on a previous chunk of this campaign
    # is read from deps.json and skipped -- re-attempting a failing pip
    # install on every resume burned wall time and flooded the progress
    # stream.  Removing deps.json (or editing "failed" in it) retries.
    previously_failed: set[str] = set()
    if root is not None:
        depjson = Path(root) / "deps.json"
        if depjson.exists():
            try:
                prev = json.loads(depjson.read_text())
                previously_failed = set(prev.get("failed") or [])
            except (OSError, json.JSONDecodeError, AttributeError):
                previously_failed = set()
    for pkg, meaning in optional.items():
        # M34: an optional dep may carry a dict {"meaning", "pip"} -- the
        # pip override lets a GitHub-only package (utmosv2) install from
        # its VCS URL instead of failing on a missing PyPI wheel.
        pip_spec: str | None = None
        if isinstance(meaning, dict):
            pip_spec = meaning.get("pip")
            meaning = meaning.get("meaning", "")
        if pkg in result["present"]:
            continue
        if pkg in previously_failed:
            # Journaled as proxy without another pip attempt (M18).
            result["failed"].append(pkg)
            result["proxies"].append(meaning)
            _emit(pkg=pkg, phase="proxy", detail=meaning)
            continue
        _emit(pkg=pkg, phase="installing")
        try:
            proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
                _pip_args(pkg, pip_spec), capture_output=True, text=True, timeout=_PIP_TIMEOUT_S
            )
        except subprocess.TimeoutExpired:
            proc = None
        if proc is not None and proc.returncode == 0:
            result["installed"].append(pkg)
            _emit(pkg=pkg, phase="installed")
        else:
            # Not fatal: the bench journals the proxy instead (M7 invariant).
            result["failed"].append(pkg)
            result["proxies"].append(meaning)
            _emit(pkg=pkg, phase="proxy", detail=meaning)

    if root is not None:
        path = Path(root) / "deps.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        # Journal on failure too: the abort path (a required dep that will
        # not install) is exactly when the user needs the pip stderr later.
        path.write_text(json.dumps(result, indent=2, sort_keys=True))
    detail = "; ".join(
        f"{pkg}: {detail}" for pkg, detail in result.get("failed_detail", {}).items()
    )
    if detail:
        # Only *required* failures set failed_detail: optional scorer
        # failures already degraded to their journaled proxies above.
        raise RuntimeError(
            f"required packages failed to install: {', '.join(result['failed'])} ({detail})"
        )
    return result
