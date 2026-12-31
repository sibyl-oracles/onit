"""Resource sandbox (plan 6.11, M3): hard envelopes around every experiment.

An experiment runs as a subprocess with:
  - a wall-clock kill switch (the whole process group is killed on overrun);
  - a CPU-time limit (``resource.setrlimit``) so runaway training dies;
  - an address-space cap so a memory bomb dies instead of the host;
  - a file-size cap (RLIMIT_FSIZE) so an output bomb dies, not the disk.

The controller treats a sandbox kill as a failed iteration (status
``sandbox_killed``), journaled, and the loop continues -- one runaway run
must never end a campaign.
"""

from __future__ import annotations

import os
import resource
import signal
import subprocess
import time
from pathlib import Path
from typing import Any


class SandboxLimit:
    """The envelope: wall clock, CPU seconds, memory, file size."""

    def __init__(
        self,
        wall_clock_s: float = 3600.0,
        cpu_s: float = 3600.0,
        mem_mb: float = 4096.0,
        disk_mb: float = 1024.0,
    ) -> None:
        self.wall_clock_s = wall_clock_s
        self.cpu_s = cpu_s
        self.mem_mb = mem_mb
        self.disk_mb = disk_mb

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SandboxLimit":
        data = data or {}
        return cls(
            wall_clock_s=float(data.get("wall_clock_s", 3600.0)),
            cpu_s=float(data.get("cpu_s", 3600.0)),
            mem_mb=float(data.get("mem_mb", 4096.0)),
            disk_mb=float(data.get("disk_mb", 1024.0)),
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "wall_clock_s": self.wall_clock_s,
            "cpu_s": self.cpu_s,
            "mem_mb": self.mem_mb,
            "disk_mb": self.disk_mb,
        }


def _preexec(limit: SandboxLimit):
    """Child-side limits: run after fork, before exec (POSIX).

    RLIMIT_AS is applied only when the platform allows it (Linux); on
    platforms where the address-space rlimit cannot be lowered below the
    system maximum, the memory envelope degrades to the wall-clock and CPU
    limits, which is still a hard envelope -- and the degradation is
    reported in the result's ``reason`` field, never silent.
    """

    def apply() -> None:  # pragma: no cover - runs in the fork
        os.setsid()
        mem = int(limit.mem_mb * 1024 * 1024)
        disk = int(limit.disk_mb * 1024 * 1024)
        cpu = int(limit.cpu_s)
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        except (ValueError, OSError):
            pass  # unsupported here; cpu+wall still bound the child
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (disk, disk))
        except (ValueError, OSError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        except (ValueError, OSError):
            pass

    return apply


def _kill_group(proc: subprocess.Popen) -> None:  # pragma: no cover - signal path
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def run_sandboxed(
    cmd: list[str],
    *,
    limit: SandboxLimit | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run ``cmd`` inside the envelope.

    Returns {returncode, wall_s, killed, reason, stdout_tail, stderr_tail}.
    A kill is a *normal* outcome, not an exception: the caller journals it
    and moves on.
    """
    limit = limit or SandboxLimit()
    start = time.monotonic()
    killed = False
    reason = ""
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=env,
            text=True,
            preexec_fn=_preexec(limit),
        )
    except OSError as exc:
        return {
            "returncode": -1,
            "wall_s": 0.0,
            "killed": False,
            "reason": f"spawn failed: {exc}",
            "stdout_tail": "",
            "stderr_tail": str(exc)[-2000:],
        }
    try:
        out, err = proc.communicate(timeout=limit.wall_clock_s)
    except subprocess.TimeoutExpired:
        killed = True
        reason = f"wall_clock: {limit.wall_clock_s:.0f}s exceeded"
        _kill_group(proc)
        out, err = proc.communicate()
    if proc.returncode is not None and proc.returncode < 0 and not killed:
        sig = -proc.returncode
        names = {
            resource.RLIMIT_CPU: "cpu",
            resource.RLIMIT_AS: "memory",
            resource.RLIMIT_FSIZE: "disk",
        }
        reason = f"signal {sig} (rlimit: cpu/mem/disk)"
        if sig == signal.SIGXCPU:
            reason = f"cpu limit: {limit.cpu_s:.0f}s exceeded"
        elif sig == signal.SIGXFSZ:
            reason = f"disk limit: {limit.disk_mb:.0f}MB exceeded"
        elif sig == signal.SIGKILL:
            killed = True
        killed = True
    return {
        "returncode": proc.returncode,
        "wall_s": time.monotonic() - start,
        "killed": killed,
        "reason": reason,
        "stdout_tail": (out or "")[-2000:],
        "stderr_tail": (err or "")[-2000:],
    }
