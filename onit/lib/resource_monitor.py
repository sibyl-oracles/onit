"""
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

Background resource monitor for the text UI.

One daemon thread samples system CPU, this process tree's CPU and memory,
and (when present) NVIDIA GPU utilization, at a fixed interval.  The UI
never samples inline: ``psutil.cpu_percent`` needs time between calls to
mean anything, and a per-render subprocess probe (nvidia-smi) would put a
fork on every agent response.  Instead the thread keeps the latest snapshot
in a slot the UI reads for free.

Deliberately *not* a `serve` process: the monitor is one loop over two
cheap reads, in-process is fewer moving parts, and it dies with the UI
instead of outliving it.  A serve process would earn its keep only if the
numbers had to survive the client.

Everything degrades to absence, never to a crash: no psutil, no GPU, a
dead sampler -- the footer just drops the corresponding field.
"""

import os
import shutil
import subprocess
import threading
import time

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a hard dep of onit, but the footer must not assume
    psutil = None

# Sample cadence.  Two seconds: fast enough that a footer reflects the turn
# just finished, slow enough that the thread is invisible next to any real
# work.  psutil's cpu_percent needs >=100ms between calls to be meaningful.
SAMPLE_INTERVAL_S = 2.0

# nvidia-smi lives here when a GPU is present; probed once, not per sample.
_NVIDIA_SMI = shutil.which("nvidia-smi")

# One sample of every GPU: index, name, util %, mem used/total in MiB.
_NVIDIA_QUERY = "index,name,utilization.gpu,memory.used,memory.total"


class ResourceSample:
    """One reading.  Fields are None when unknown -- absence is information."""

    __slots__ = ("ts", "cpu_sys_pct", "proc_cpu_pct", "proc_mem_mb",
                 "gpu_index", "gpu_name", "gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb")

    def __init__(self):
        self.ts = 0.0
        self.cpu_sys_pct: "float | None" = None
        self.proc_cpu_pct: "float | None" = None
        self.proc_mem_mb: "float | None" = None
        self.gpu_index: "int | None" = None
        self.gpu_name: str = ""
        self.gpu_util_pct: "float | None" = None
        self.gpu_mem_used_mb: "float | None" = None
        self.gpu_mem_total_mb: "float | None" = None


def _sample_gpu(sample: ResourceSample) -> None:
    """Fill GPU fields from nvidia-smi, or leave them None when there is none.

    The first GPU only: the footer is one line, and a multi-GPU host wants a
    summary, not a table -- aggregate across devices if this grows.
    """
    if not _NVIDIA_SMI:
        return
    try:
        out = subprocess.run(
            [_NVIDIA_SMI, f"--query-gpu={_NVIDIA_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if not out:
            return
        first = out.splitlines()[0]
        idx, name, util, used, total = [f.strip() for f in first.split(",")]
        sample.gpu_index = int(idx)
        sample.gpu_name = name
        sample.gpu_util_pct = float(util)
        sample.gpu_mem_used_mb = float(used)
        sample.gpu_mem_total_mb = float(total)
    except Exception:
        # GPU busy, driver hiccup, timeout: leave the last fields None rather
        # than killing the sampler.  The next tick usually succeeds.
        pass


class ResourceMonitor:
    """Sample system/process/GPU usage on a daemon thread; UI reads snapshots."""

    def __init__(self, interval: float = SAMPLE_INTERVAL_S, pid: "int | None" = None):
        self._interval = interval
        self._pid = pid if pid is not None else os.getpid()
        self._latest = ResourceSample()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: "threading.Thread | None" = None

    def start(self) -> "ResourceMonitor":
        if self._thread is None and psutil is not None:
            self._thread = threading.Thread(
                target=self._loop, name="onit-resource-monitor", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        # First cpu_percent call establishes the baseline and returns 0.0;
        # sample once before looping so the first real reading is not 0%.
        try:
            proc = psutil.Process(self._pid)
            proc.cpu_percent(interval=None)  # prime
            psutil.cpu_percent(interval=None)  # prime
        except Exception:
            proc = None
        while not self._stop.wait(self._interval):
            s = ResourceSample()
            s.ts = time.time()
            try:
                s.cpu_sys_pct = psutil.cpu_percent(interval=None)
            except Exception:
                pass
            try:
                if proc is None:
                    proc = psutil.Process(self._pid)
                s.proc_cpu_pct = proc.cpu_percent(interval=None)
                # Process tree: children come and go (MCP servers, serve jobs),
                # so re-walk each tick and fold their CPU/memory in.
                kids = proc.children(recursive=True)
                for k in [proc, *kids]:
                    try:
                        s.proc_cpu_pct += k.cpu_percent(interval=None)
                        s.proc_mem_mb = (s.proc_mem_mb or 0.0) + k.memory_info().rss / (1024 * 1024)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
            except (psutil.NoSuchProcess, psutil.AccessDenied, Exception):
                pass
            _sample_gpu(s)
            with self._lock:
                self._latest = s

    def snapshot(self) -> ResourceSample:
        """The newest reading.  Never None; fields may be None if not yet sampled."""
        with self._lock:
            return self._latest


def format_resource_line(sample: ResourceSample) -> str:
    """One dim footer segment: ``⚡ sys 34% · onit 12% 1.2 GB · GPU0 45% 3.2/8.0 GB``.

    Drops absent fields instead of printing blanks or ``--``, so a box
    without a GPU gets a CPU/RAM-only line and a dead sampler gets ''.
    """
    parts = []
    if sample.cpu_sys_pct is not None:
        parts.append(f"sys {sample.cpu_sys_pct:.0f}%")
    if sample.proc_cpu_pct is not None or sample.proc_mem_mb is not None:
        cpu = f"{sample.proc_cpu_pct:.0f}%" if sample.proc_cpu_pct is not None else "?"
        mem = f"{sample.proc_mem_mb / 1024:.1f} GB" if sample.proc_mem_mb is not None else ""
        parts.append(f"onit {cpu}{(' ' + mem) if mem else ''}")
    if sample.gpu_util_pct is not None:
        mem = ""
        if sample.gpu_mem_used_mb is not None and sample.gpu_mem_total_mb:
            mem = f" {sample.gpu_mem_used_mb / 1024:.1f}/{sample.gpu_mem_total_mb / 1024:.1f} GB"
        label = f"GPU{sample.gpu_index}" if sample.gpu_index is not None else "GPU"
        parts.append(f"{label} {sample.gpu_util_pct:.0f}%{mem}")
    if not parts:
        return ""
    return "⚡ " + " · ".join(parts)
