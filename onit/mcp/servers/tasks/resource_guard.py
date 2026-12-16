"""Central resource guards for every process onit spawns.

Production ran out of CPU and GPU because model-spawned work ran with no
limits: BLAS/torch default to one thread per core, serve-detached jobs run
forever at normal priority, and a training script grabbed every GPU on the
host. This module gives every execution path the same three defenses:

  1. Thread caps via environment variables (OMP/BLAS/MKL/NUMEXPR). A single
     numpy or torch import in a spawned script otherwise spawns one thread
     per core and saturates the box. Default: min(cpu_count, 4).
  2. CPU priority: child processes run at nice 10 so a worst-case job
     competes fairly instead of starving the host. Applied via preexec_fn
     (POSIX) — works for streaming exec, synchronous exec, and serve.
  3. GPU visibility via CUDA_VISIBLE_DEVICES, capped to ONIT_MAX_GPUS
     (default 1). A runaway training loop can then burn one GPU, not all
     of them. Set ONIT_MAX_GPUS=all or a higher number to widen it.
  4. I/O priority: child processes run in the I/O idle scheduling class
     (ionice class 3) on Linux, so a checkpoint-writing or download-heavy
     job cannot starve the serving processes' disk access. Applied in the
     same preexec_fn as the renice, and as an ``ionice -c3`` prefix for
     shell-string paths. Set ONIT_IONICE=best-effort for class 2 (highest
     best-effort priority that still yields to RT), or OFF to disable.
     No-op on kernels without ioprio (macOS, Windows, some containers): a
     child without an I/O class is still thread-capped and reniced.

Everything here is overridable by the operator through environment
variables read once at import; nothing is overridable by the model at
runtime — that is the point.
"""

import os
import sys

# ── Configuration (operator-set, read once) ─────────────────────────────────
# Default thread cap: enough for real builds/tests, low enough that a few
# concurrent sessions cannot saturate a many-core server.
DEFAULT_MAX_THREADS = 4
# Default GPU cap: one device. Most agent tasks need at most one; a training
# run that truly needs more is an operator decision, not a model decision.
DEFAULT_MAX_GPUS = 1

ONIT_MAX_THREADS_ENV = "ONIT_MAX_THREADS"
ONIT_MAX_GPUS_ENV = "ONIT_MAX_GPUS"
# Marker stamped into every spawned process so the resource monitor can
# recognize onit's own even after the intermediate shell exits and the
# kernel reparents the job to init (it then vanishes from any
# parent-walking process tree, yet may still be running on a GPU).
ONIT_TREE_PID_ENV = "ONIT_TREE_PID"


def _read_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if raw.lower() in ("all", "none", "0"):
        # "all" = no cap; "none"/"0" also treated as no cap to avoid
        # accidentally producing a zero-thread environment that breaks BLAS.
        return 0  # 0 means "no cap" downstream
    try:
        return max(1, int(raw))
    except ValueError:
        return default


MAX_THREADS = _read_int(ONIT_MAX_THREADS_ENV, DEFAULT_MAX_THREADS)
MAX_GPUS = _read_int(ONIT_MAX_GPUS_ENV, DEFAULT_MAX_GPUS)

# ── I/O priority (Linux ionice classes) ──────────────────────────────────────
# 3 = I/O idle: the child gets disk bandwidth only when no other process
# wants it. That is the strongest anti-starvation guarantee and needs no
# privileges. 2 = best-effort with priority 4 (middle of the range): yields
# to RT and idle-class work but competes otherwise. Operators who find idle
# too restrictive (e.g. the agent's own checkpoint I/O must finish promptly)
# can raise it; nobody can silently lower it below what the operator set.
ONIT_IONICE_ENV = "ONIT_IONICE"
_IONICE_IDLE = 3
_IONICE_BE_PRIORITY = 4
_IONICE_CLASSES = {"idle": _IONICE_IDLE, "best-effort": 2, "off": 0}


def _read_ionice_class() -> int:
    """Resolve ONIT_IONICE to an ionice class number, 0 = disabled."""
    raw = os.environ.get(ONIT_IONICE_ENV, "").strip().lower()
    if raw:
        if raw in _IONICE_CLASSES:
            return _IONICE_CLASSES[raw]
        try:
            val = int(raw)
            if val in (0, 1, 2, 3):
                return val
        except ValueError:
            pass
    # Default: idle class on Linux, nothing elsewhere. mac os/Windows have
    # no ioprio syscall; containers may lack it too — the setter tolerates
    # failure, so defaulting to idle is still safe there.
    return _IONICE_IDLE if sys.platform.startswith("linux") else 0


IONICE_CLASS = _read_ionice_class()

# ctypes syscall numbers for ioprio_set(2): which=1 (IOPRIO_WHO_PROCESS),
# who=0 (calling process). Verified against linux/unistd tables for the
# architectures onit targets; arm64 differs from x86-64, hence the map.
_IOPRIO_WHO_PROCESS = 1
_IOPRIO_SYSCALL_NR = {
    "x86_64": 253,
    "aarch64": 30,
    "armv7l": 30,
    "ppc64le": 273,
    "s390x": 282,
    "riscv64": 30,
}


# Env vars that govern native thread pools, per library docs. Setting them
# explicitly also stops libraries from reading /proc to size their pools,
# which itself costs CPU on big machines.
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",  # rust (tokenizers, polars)
)


def _cap_threads_value() -> str:
    if MAX_THREADS <= 0:
        # No cap requested: leave libraries at their defaults but still pin
        # the variables so the value is visible and consistent.
        return str(os.cpu_count() or 1)
    return str(min(MAX_THREADS, os.cpu_count() or 1))


def blanket_cvd_value() -> "str | None":
    """The exact CUDA_VISIBLE_DEVICES string the guard injects, or None
    when no GPU cap is active.  The resource monitor uses this to tell a
    blanket injection (no information) from a value the agent chose."""
    if MAX_GPUS > 0:
        return ",".join(str(i) for i in range(MAX_GPUS))
    return None


def apply_resource_env(env: dict) -> dict:
    """Add thread caps (and, when a GPU cap is active, CUDA device limits)
    to an env dict for a child process. Existing explicit values set by the
    operator in the parent environment win over our defaults."""
    env.setdefault(ONIT_TREE_PID_ENV, str(os.getpid()))
    thread_val = _cap_threads_value()
    for var in _THREAD_ENV_VARS:
        if var not in env:
            env[var] = thread_val

    if MAX_GPUS > 0 and "CUDA_VISIBLE_DEVICES" not in env:
        # Hide all but the first N devices. Ordering: an integer list is the
        # form every CUDA runtime understands.
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(MAX_GPUS))
    return env


def nice_preexec():
    """Return a preexec_fn that renices the child and (on Linux, when
    enabled) puts it in the I/O idle class, or None on Windows. Used by
    every subprocess spawn path. Both actions are best-effort: a child the
    kernel refuses to renice or ionice is still thread-capped."""
    if sys.platform == "win32":
        return None

    def _set_nice():
        try:
            os.nice(10)
        except (OSError, PermissionError):
            pass  # best-effort; a non-niceable child is still thread-capped
        if IONICE_CLASS:
            try:
                _ioprio_set_self(IONICE_CLASS)
            except (OSError, PermissionError, ValueError):
                pass  # no ioprio support (container/macOS kernel): fine

    return _set_nice


def nice_prefix(command: str) -> str:
    """Prefix a shell command with nice(1) — and on Linux an ionice(1)
    class — for paths that go through a shell string (the grep pipeline
    and similar). No-op on Windows."""
    if sys.platform == "win32":
        return command
    ionice = _ionice_prefix()
    return f"nice -n 10 {ionice}{command}"


def _ioprio_set_self(ionice_class: int, libc=None) -> None:
    """ioprio_set(IOPRIO_WHO_PROCESS, 0, class<<13 | prio) via ctypes.

    Priority is only meaningful for classes 1 and 2; class 3 (idle) encodes
    priority 0 per ionice(1). Raises OSError on kernels that lack the
    syscall (macOS, gVisor-style sandboxes) or EINVAL on block devices
    without ioprio support (e.g. loop/nvme without bfq); callers treat all
    of those as no-op. ``libc`` is injectable for tests."""
    nr = _IOPRIO_SYSCALL_NR.get(os.uname().machine)
    if nr is None:
        raise OSError(f"no ioprio syscall number for {os.uname().machine}")
    import ctypes

    if libc is None:
        libc = ctypes.CDLL(None, use_errno=True)
    prio = _IONICE_BE_PRIORITY if ionice_class == 2 else 0
    arg = (ionice_class << 13) | prio
    if (
        libc.syscall(
            ctypes.c_long(nr), ctypes.c_int(_IOPRIO_WHO_PROCESS), ctypes.c_int(0), ctypes.c_int(arg)
        )
        != 0
    ):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def _ionice_prefix() -> str:
    """``ionice -cN `` for shell-string paths, or '' when disabled."""
    if not IONICE_CLASS:
        return ""
    return f"ionice -c{IONICE_CLASS} "
