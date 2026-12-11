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


def apply_resource_env(env: dict) -> dict:
    """Add thread caps (and, when a GPU cap is active, CUDA device limits)
    to an env dict for a child process. Existing explicit values set by the
    operator in the parent environment win over our defaults."""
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
    """Return a preexec_fn that renices the child, or None on Windows / when
    the call would fail. Used by every subprocess spawn path."""
    if sys.platform == "win32":
        return None

    def _set_nice():
        try:
            os.nice(10)
        except (OSError, PermissionError):
            pass  # best-effort; a non-niceable child is still thread-capped

    return _set_nice


def nice_prefix(command: str) -> str:
    """Prefix a shell command with nice(1) for paths that go through a shell
    string (the grep pipeline and similar). No-op on Windows."""
    if sys.platform == "win32":
        return command
    return f"nice -n 10 {command}"
