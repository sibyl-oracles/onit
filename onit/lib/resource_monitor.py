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

import re
import os
import shutil
import subprocess
import threading
import time

try:
    import psutil
except (
    ImportError
):  # pragma: no cover - psutil is a hard dep of onit, but the footer must not assume
    psutil = None

# Sample cadence.  Two seconds: fast enough that a footer reflects the turn
# just finished, slow enough that the thread is invisible next to any real
# work.  psutil's cpu_percent needs >=100ms between calls to be meaningful.
SAMPLE_INTERVAL_S = 2.0

# nvidia-smi lives here when a GPU is present; probed once, not per sample.
_NVIDIA_SMI = shutil.which("nvidia-smi")

# One sample of every GPU: index, UUID, name, util %, mem used/total in MiB.
_NVIDIA_QUERY = "index,uuid,name,utilization.gpu,memory.used,memory.total"
# Per-process compute apps: which pid is on which GPU, and how much memory.
_NVIDIA_APPS_QUERY = "pid,gpu_uuid,used_memory"

# Env var stamped into every process onit spawns (resource_guard). A pid
# carrying our marker is ours even after being reparented to init.
_TREE_PID_ENV = "ONIT_TREE_PID"


class GpuSample:
    """One GPU onit is using.  Fields None when unknown."""

    __slots__ = ("index", "name", "util_pct", "mem_used_mb", "mem_total_mb")

    def __init__(self, index, name="", util_pct=None, mem_used_mb=None, mem_total_mb=None):
        self.index = index
        self.name = name
        self.util_pct = util_pct
        self.mem_used_mb = mem_used_mb
        self.mem_total_mb = mem_total_mb


class ResourceSample:
    """One reading.  Fields are None when unknown -- absence is information.

    ``gpus`` lists only the GPUs onit's process tree is actually using
    (matched via nvidia-smi's per-process compute apps), not merely the
    first GPU on the host.
    """

    __slots__ = (
        "ts",
        "cpu_sys_pct",
        "proc_cpu_pct",
        "proc_mem_mb",
        "gpus",
        "disk_used_pct",
        "disk_free_gb",
        "disk_read_mbs",
        "disk_write_mbs",
    )

    def __init__(self):
        self.ts = 0.0
        self.cpu_sys_pct: "float | None" = None
        self.proc_cpu_pct: "float | None" = None
        self.proc_mem_mb: "float | None" = None
        self.gpus: "list[GpuSample]" = []
        self.disk_used_pct: "float | None" = None
        self.disk_free_gb: "float | None" = None
        self.disk_read_mbs: "float | None" = None
        self.disk_write_mbs: "float | None" = None


def _pids() -> set:
    """PIDs belonging to onit: live descendants, plus processes tagged as
    spawned by onit even when the kernel has reparented them (their
    intermediate shell exited and they now hang off init, invisible to any
    parent walk while they may still be burning a GPU).

    A marker counts when it names onit itself OR any live descendant of
    onit: the marker is stamped by the bash/serve MCP servers, which are
    onit's own children -- their pid never equals onit's, so an exact
    equality check matches nothing in production and every reparented
    worker becomes invisible to attribution."""
    mine = {os.getpid()}
    try:
        proc = psutil.Process(os.getpid())
        mine |= {k.pid for k in proc.children(recursive=True)}
    except Exception:
        pass
    try:
        for pid in psutil.pids():
            if pid in mine:
                continue
            try:
                env = psutil.Process(pid).environ()
            except Exception:
                continue
            tag = env.get(_TREE_PID_ENV, "").strip()
            if not tag.isdigit():
                continue
            owner = int(tag)
            if owner == os.getpid():
                mine.add(pid)
                continue
            # The stamping server is a descendant of onit; accept markers
            # naming any live process in onit's own tree.
            try:
                ancestors: set = set()
                p = psutil.Process(owner)
                while True:
                    p = p.parent()
                    if p is None:
                        break
                    if p.pid == os.getpid():
                        ancestors.add(owner)
                        break
            except Exception:
                continue
            if ancestors:
                mine.add(pid)
    except Exception:
        pass
    return mine


def _visible_gpu_uuids(by_uuid: dict) -> "list | None":
    """UUIDs of the devices onit's children may use, or None when uncapped.

    Mirrors the resource guard's device cap: an explicit
    CUDA_VISIBLE_DEVICES in the environment wins (integer indices, or
    device UUIDs when the operator uses UUID form), else the
    ONIT_MAX_GPUS cap applies.  A cap narrows the busy-GPU fallback to
    devices onit could actually be using; None keeps the old whole-host
    fallback.  Lazy import + exceptions on purpose: the footer must keep
    working even if the guard module is absent.
    """
    try:
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            parts = [p.strip() for p in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if p.strip()]
            if parts:
                if all(p.lstrip("-").isdigit() for p in parts):
                    idxs = {int(p) for p in parts}
                    if -1 in idxs:  # CUDA convention: -1 = no device at all
                        return []
                    return [u for u, v in by_uuid.items() if v[0] in idxs]
                # UUID/MIG form: match directly against the sweep's UUIDs.
                return [u for u in by_uuid if u in parts]
        from onit.mcp.servers.tasks import resource_guard as _rg

        max_gpus = _rg.MAX_GPUS
    except Exception:
        return None
    if max_gpus <= 0:
        return None
    return [u for u, v in by_uuid.items() if v[0] < max_gpus]


def _fd_gpu_indices(mine: set) -> "set | None":
    """Physical GPU indices a tree process actually holds open, or None.

    The strongest evidence available: a CUDA process keeps
    /dev/nvidiaN (and /dev/nvidiactl, /dev/nvidia-uvm) open for exactly
    the physical devices it initialized on.  This is what the kernel says,
    not what any environment variable claims -- it cannot be confused by
    the resource guard's blanket CUDA_VISIBLE_DEVICES=0 injection into
    every spawned process, and it works through container pid namespaces
    where per-pid compute-app queries fail.  Read-only walk of
    /proc/<pid>/fd; None (not empty) when /proc is unavailable, so later
    fallbacks still run.
    """
    try:
        if not os.path.isdir("/proc"):
            return None
        found: set = set()
        for pid in mine - {os.getpid()}:
            fd_dir = f"/proc/{pid}/fd"
            try:
                fds = os.listdir(fd_dir)
            except OSError:
                continue
            for fd in fds:
                try:
                    target = os.readlink(os.path.join(fd_dir, fd))
                except OSError:
                    continue
                m = re.match(r"^/dev/nvidia(\d+)$", target)
                if m:
                    found.add(int(m.group(1)))
        return found
    except Exception:
        return None


def _env_cvd_uuids(mine: set, by_uuid: dict) -> "list | None":
    """UUIDs named in CUDA_VISIBLE_DEVICES of onit's own running children.

    Third-line evidence, used only when neither the per-pid compute-app
    query nor the /dev/nvidiaN file-descriptor walk yields anything: the
    environment onit gave its children.  The resource guard injects
    CUDA_VISIBLE_DEVICES into every spawned process, so a blanket "0"
    from the cap is indistinguishable here from a real device choice --
    which is exactly why this evidence ranks below the fd walk.  An
    integer-index list is mapped to the sweep's physical indices; a
    UUID/MIG form matches directly.  Returns None when no child carries
    the variable, leaving later fallbacks to decide.
    """
    seen: "list | None" = []
    for pid in sorted(mine - {os.getpid()}):
        try:
            env = psutil.Process(pid).environ()
        except Exception:
            continue
        val = env.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not val:
            continue
        parts = [p.strip() for p in val.split(",") if p.strip()]
        if not parts:
            continue
        if all(p.lstrip("-").isdigit() for p in parts):
            idxs = {int(p) for p in parts}
            if -1 in idxs:  # CUDA convention: -1 = no device at all
                return []
            seen.extend(u for u, v in by_uuid.items() if v[0] in idxs)
        else:
            # UUID/MIG form: match directly against the sweep.
            seen.extend(u for u in by_uuid if u in parts)
    return seen or None


def _sample_gpu(sample: ResourceSample) -> None:
    """Fill ``sample.gpus`` with the GPUs onit is actually using.

    Two nvidia-smi reads per tick:

      * a device sweep (all GPUs: util, memory), and
      * a per-process query mapping pids to GPU UUIDs.

    A GPU enters the footer only when one of onit's own pids shows up on
    it, so on a shared multi-GPU host the line reflects our devices, not
    whichever card nvidia-smi lists first.  If the per-process query comes
    back empty (older driver, busy GPU), the CUDA_VISIBLE_DEVICES carried
    by onit's own children (guard-injected or set inline) identifies the
    exact device, e.g. GPU7.  If that too is absent, we fall back to any
    GPU with nonzero utilization within the device set the resource guard
    allows (CUDA_VISIBLE_DEVICES / ONIT_MAX_GPUS); if no compute process
    exists anywhere on the host (a successful sweep proves a GPU is
    present), the footer shows card 0 at its real -- likely zero --
    utilization rather than dropping the GPU segment: "idle" and "no GPU"
    are different states, and the blank segment cannot tell them apart.
    """
    if not _NVIDIA_SMI:
        return
    try:
        sweep = subprocess.run(
            [_NVIDIA_SMI, f"--query-gpu={_NVIDIA_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        if not sweep:
            return
        by_uuid = {}
        for line in sweep.splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 6:
                by_uuid[f[1]] = (int(f[0]), f[2], float(f[3]), float(f[4]), float(f[5]))
        if not by_uuid:
            return

        # Idle-host short circuit, before any attribution attempt: every
        # device at zero util and zero memory means nothing is running on
        # any GPU.  A successful sweep proves hardware is present, so the
        # footer shows card 0 ("GPU0 0%") instead of dropping the GPU
        # segment -- "idle" and "no GPU" are different states the reader
        # must be able to tell apart.  Env/cap heuristics are irrelevant
        # here: nothing is on the cards regardless of what onit may use.
        if all(util == 0 and used == 0 for (_, _, util, used, _) in by_uuid.values()):
            first = min(by_uuid.items(), key=lambda kv: kv[1][0])
            idx, name, util, used, total = first[1]
            sample.gpus = [GpuSample(idx, name, util, used, total)]
            return

        ours: "dict[str, None]" = {}
        mine = _pids()
        apps = subprocess.run(
            [
                _NVIDIA_SMI,
                f"--query-compute-apps={_NVIDIA_APPS_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if apps.returncode == 0 and apps.stdout.strip():
            for line in apps.stdout.strip().splitlines():
                f = [x.strip() for x in line.split(",")]
                if len(f) >= 2:
                    try:
                        pid = int(float(f[0]))
                    except ValueError:
                        continue
                    if pid in mine and f[1] in by_uuid:
                        ours.setdefault(f[1])
        if not ours:
            # Per-process attribution unavailable: ask the kernel which
            # devices onit's children actually hold open (/dev/nvidiaN).
            # This is ground truth -- the agent's task initialized on these
            # physical cards -- and cannot be confused by environment
            # variables.  Empty (not None) is real evidence: no device.
            fd_idxs = _fd_gpu_indices(mine)
            if fd_idxs:
                for u, v in by_uuid.items():
                    if v[0] in fd_idxs:
                        ours.setdefault(u)
            if not ours and fd_idxs is not None:
                # Kernel says no /dev/nvidiaN is open by our tree.  That is
                # decisive ONLY when the host itself has no compute process
                # at all: a job inside a container (docker run --gpus) keeps
                # its fds inside the container's pid namespace, invisible
                # to the host /proc walk, while nvidia-smi still lists the
                # workload under compute apps.  Empty fd evidence plus live
                # compute apps means "we cannot see it", not "it is not
                # running" -- fall through to the weaker heuristics instead
                # of blanking the footer.
                if not apps.stdout.strip() and apps.returncode == 0:
                    # No compute process on the host this tick, but the
                    # sweep shows nonzero util/memory (a workload the app
                    # list cannot see -- e.g. a container): "we cannot see
                    # it" is not "it is not running".  Do NOT fall through
                    # to env/busy heuristics, which would resurrect a
                    # stale GPU0 claim on a card onit may not be using.
                    return
            if not ours:
                # /proc unreadable: try CUDA_VISIBLE_DEVICES carried by
                # our own children (guard-injected or set inline by the
                # agent).  Weakest of the attributions -- a blanket
                # guard-injected "0" is indistinguishable from a real
                # choice -- hence ranked below the fd walk.
                env_uuids = _env_cvd_uuids(mine, by_uuid)
                if env_uuids is not None:
                    for u in env_uuids:
                        ours.setdefault(u)
                elif not ours:
                    # No attribution of any kind: fall back to GPUs that
                    # are visibly busy, narrowed to the devices the
                    # resource guard lets onit's children use
                    # (CUDA_VISIBLE_DEVICES or the ONIT_MAX_GPUS cap), so
                    # a shared 8-GPU host shows onit's one card, not every
                    # busy card on the box.  Without a cap the whole-host
                    # fallback stays as before.
                    allowed = _visible_gpu_uuids(by_uuid)
                    for uuid, (idx, name, util, used, total) in by_uuid.items():
                        if (util > 0 or used > 0) and (allowed is None or uuid in allowed):
                            ours.setdefault(uuid)

        sample.gpus = [
            GpuSample(idx, name, util, used, total)
            for uuid, (idx, name, util, used, total) in sorted(
                by_uuid.items(), key=lambda kv: kv[1][0]
            )
            if uuid in ours
        ]
    except Exception:
        # GPU busy, driver hiccup, timeout: leave gpus empty rather than
        # killing the sampler.  The next tick usually succeeds.
        pass


# Disk sampling state, shared across ticks.  Throughput is a rate, so it
# needs the previous tick's counters; capacity needs no history.  The
# smoothing window matters: page-cache flushes make one-tick deltas spike
# wildly, and a footer that flaps between 0 and 900 MB/s is noise, not
# signal.  A 3-tick window (~6 s at the default cadence) shows sustained
# traffic -- the runaway-checkpoint case -- while hiding the flurries.
_DISK_SMOOTH_N = 3
_disk_prev_io: "list | None" = None  # (read_bytes, write_bytes, ts) at last tick
_disk_rate_hist: "list" = []  # [(read_mbs, write_mbs)] last _DISK_SMOOTH_N ticks


def _sample_disk(sample: ResourceSample) -> None:
    """Fill the disk fields: capacity of the fs onit runs on, plus smoothed
    whole-host read/write throughput.

    Capacity is the actionable signal -- a full disk kills the serving
    processes and the session store, which is the failure mode this footer
    exists to expose.  Throughput is smoothed (see ``_DISK_SMOOTH_N``) and
    dropped entirely when the platform gives no counters (some containers,
    network mounts), because a misleading 0 MB/s is worse than absence.
    """
    global _disk_prev_io, _disk_rate_hist
    if psutil is None:
        return
    try:
        u = psutil.disk_usage(os.path.abspath(os.sep))
        sample.disk_used_pct = u.percent
        sample.disk_free_gb = u.free / (1024**3)
    except Exception:
        pass  # no such mount, container oddity: footer drops the segment
    try:
        io = psutil.disk_io_counters()
        if io is None:
            return  # counters unavailable on this host; leave rates None
        now = time.time()
        if _disk_prev_io is not None:
            dt = now - _disk_prev_io[2]
            if dt > 0:
                r = max(0.0, (io.read_bytes - _disk_prev_io[0]) / dt / (1024**2))
                w = max(0.0, (io.write_bytes - _disk_prev_io[1]) / dt / (1024**2))
                _disk_rate_hist.append((r, w))
                del _disk_rate_hist[:-_DISK_SMOOTH_N]
                if _disk_rate_hist:
                    n = len(_disk_rate_hist)
                    sample.disk_read_mbs = sum(x for x, _ in _disk_rate_hist) / n
                    sample.disk_write_mbs = sum(x for _, x in _disk_rate_hist) / n
        _disk_prev_io = (io.read_bytes, io.write_bytes, now)
    except Exception:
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
                target=self._loop, name="onit-resource-monitor", daemon=True
            )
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
            _sample_disk(s)
            with self._lock:
                self._latest = s

    def snapshot(self) -> ResourceSample:
        """The newest reading.  Never None; fields may be None if not yet sampled."""
        with self._lock:
            return self._latest


def format_resource_line(sample: ResourceSample, max_width: "int | None" = None) -> str:
    """One dim footer segment:
    ``⚡ sys 34% · onit 12% 1.2 GB · disk 73% 12 GB free · GPU0 45% 3.2/8.0 GB``.

    The GPU segments cover exactly the devices onit's process tree is using
    (matched through nvidia-smi's compute-app list), so on a multi-GPU host
    the line shows our cards — possibly several — not the host's first GPU.

    Drops absent fields instead of printing blanks or ``--``, so a box
    without a GPU gets a CPU/RAM-only line and a dead sampler gets ''.

    When ``max_width`` is set, the line never exceeds it: segments are
    dropped whole, lowest-value first — disk read/write rates, then the
    higher-indexed GPUs, then the disk free-space figure, then the disk
    segment entirely — so the line shortens instead of wrapping (a wrapped
    footer overflows its one pinned row) or being cut mid-segment.  sys and
    onit are never dropped; if even those do not fit the line is hard-sliced
    with an ellipsis as a last resort.
    """
    parts = []
    if sample.cpu_sys_pct is not None:
        parts.append(f"sys {sample.cpu_sys_pct:.0f}%")
    if sample.proc_cpu_pct is not None or sample.proc_mem_mb is not None:
        cpu = f"{sample.proc_cpu_pct:.0f}%" if sample.proc_cpu_pct is not None else "?"
        mem = f"{sample.proc_mem_mb / 1024:.1f} GB" if sample.proc_mem_mb is not None else ""
        parts.append(f"onit {cpu}{(' ' + mem) if mem else ''}")
    if sample.disk_used_pct is not None:
        seg = f"disk {sample.disk_used_pct:.0f}%"
        # Warn at 90%: a full disk kills serving and the session store.
        if sample.disk_used_pct >= 90:
            seg += "!"
        if sample.disk_free_gb is not None:
            seg += f" {sample.disk_free_gb:.0f} GB free"
        if sample.disk_write_mbs is not None:
            seg += f" w{_fmt_rate(sample.disk_write_mbs)}"
        if sample.disk_read_mbs is not None:
            seg += f" r{_fmt_rate(sample.disk_read_mbs)}"
        parts.append(seg)
    for g in sample.gpus:
        if g.util_pct is None:
            continue
        mem = ""
        if g.mem_used_mb is not None and g.mem_total_mb:
            mem = f" {g.mem_used_mb / 1024:.1f}/{g.mem_total_mb / 1024:.1f} GB"
        label = f"GPU{g.index}" if g.index is not None else "GPU"
        parts.append(f"{label} {g.util_pct:.0f}%{mem}")
    if not parts:
        return ""
    line = "⚡ " + " · ".join(parts)
    if max_width is None or len(line) <= max_width:
        return line
    return _fit_line(parts, max_width)


def _fmt_rate(mbs: float) -> str:
    """Format a MiB/s rate with an adaptive unit: B/s, KB/s, MB/s or GB/s.

    Trickle rates (small writes, cache-hits reading 0) round to ``0 MB/s``
    with a fixed unit, which hides the difference between "truly idle" and
    "moving a little"; sub-MB rates show one decimal (``w0.4 MB/s``) so the
    two are distinguishable.  Values stay in MiB/s internally; only the
    rendered unit adapts.
    """
    if mbs >= 1024:
        return f"{mbs / 1024:.1f} GB/s"
    if mbs >= 1:
        return f"{mbs:.0f} MB/s"
    if mbs >= 0.02:
        return f"{mbs * 1024:.0f} KB/s"
    return f"{mbs * 1024 * 1024:.0f} B/s"


def _fit_line(parts: list, max_width: int) -> str:
    """Drop segments, lowest-value first, until the line fits ``max_width``.

    Drop order: the per-GPU segments collapse to one summary (count, peak
    util, total memory) rather than vanishing, then the disk free-space
    figure, then the disk read/write rates, then the disk segment.  sys and
    onit are never dropped; if even they do not fit, the line is
    hard-sliced with an ellipsis.

    The GPU summary comes first: on a many-GPU host (8 cards) the raw line
    is far past any terminal width, and putting the small w/r-rate strip
    first threw away the throughput figures on every tick while the GPU
    list -- the bulk of the overflow -- was still untouched.  The summary
    reclaims ~10 chars per card, so it is both the biggest and the
    cheapest reduction; rates are dropped only once it is not enough.
    """

    def _find(prefix: str, current: list) -> "int | None":
        for i, p in enumerate(current):
            if p.startswith(prefix):
                return i
        return None

    def _strip(seg: str, pattern: str) -> str:
        return re.sub(pattern, "", seg).strip()

    # Stage 1: collapse the per-GPU segments to one summary.  A summary
    # beats dropping GPUs last-first: with the whole list gone (8 cards)
    # the footer said nothing about GPU state at all, while one segment
    # keeps count, peak utilization and aggregate memory.  Only if even
    # the summary does not fit is it dropped entirely.
    current = list(parts)
    gpu_indexes = [i for i, p in enumerate(current) if p.startswith("GPU")]
    if len(gpu_indexes) > 1:
        peak = 0.0
        total_mem = 0.0
        seen_mem = False
        for p in gpu_indexes:
            m = re.search(r"(\d+)%", current[p])
            if m:
                peak = max(peak, float(m.group(1)))
            m = re.search(r"([\d.]+)/([\d.]+) GB", current[p])
            if m:
                total_mem += float(m.group(2))
                seen_mem = True
        mem = f" {total_mem:.0f} GB" if seen_mem else ""
        summary = f"GPU×{len(gpu_indexes)} busy {peak:.0f}%{mem}"
        current = current[: gpu_indexes[0]] + [summary] + current[gpu_indexes[-1] + 1 :]
        line = "⚡ " + " · ".join(current)
        if len(line) <= max_width:
            return line
    # Stage 2b: drop the remaining GPU segment(s), last first.
    for gi in reversed([i for i, p in enumerate(current) if p.startswith("GPU")]):
        current = current[:gi] + current[gi + 1 :]
        line = "⚡ " + " · ".join(current)
        if len(line) <= max_width:
            return line

    # Stage 3: drop the disk read/write rates, then the free-space figure.
    di = _find("disk ", current)
    if di is not None:
        slim = _strip(current[di], r" w[\d.]+ [KMGT]?B/s| r[\d.]+ [KMGT]?B/s")
        if slim != current[di]:
            current[di] = slim
            line = "⚡ " + " · ".join(current)
            if len(line) <= max_width:
                return line
        slim = _strip(current[di], r" \d+ GB free")
        if slim != current[di]:
            current[di] = slim
            line = "⚡ " + " · ".join(current)
            if len(line) <= max_width:
                return line
        # Stage 4: drop the disk segment entirely.
        current = current[:di] + current[di + 1 :]
        line = "⚡ " + " · ".join(current)
        if len(line) <= max_width:
            return line

    # Last resort: keep sys and onit, hard-slice with an ellipsis.
    current = [p for p in current if p.startswith(("sys", "onit"))]
    line = "⚡ " + " · ".join(current)
    if len(line) > max_width:
        line = line[: max_width - 1] + "…"
    return line
