"""
Container launcher for ``onit --container``.

Runs the entire OnIt process inside a Docker container so the agent's
filesystem / apt / pip operations stay off the host. The launcher:

  * Verifies Docker is available.
  * Builds the ``onit:local`` image on first run.
  * Invokes ``docker run`` with resource limits tuned for ML workloads
    (generous /tmp + /dev/shm, high pids-limit, unlimited memory by default)
    and no host mounts beyond the user's config/secrets (read-only), a named
    data volume, and any ``--container-mount`` bind mounts.
  * Bridges host secrets (OS keychain, or the plaintext ``~/.onit/secrets.yaml``
    fallback when explicitly opted in via ``ONIT_ALLOW_FILE_SECRETS``) into the
    container as ephemeral env vars, never baked into the image.
  * Proxies signals so Ctrl-C tears the container down cleanly.

The container runs hardened: read-only rootfs, all capabilities dropped,
``no-new-privileges``, and tmpfs mounts for every writable path (state that
must persist — pip installs via PIP_TARGET, HF caches — lives on the named
data volume). ``apt``/``sudo`` are unavailable; language package managers are
gated by the in-container command policy and require pinned versions when
enabled via ``--container-allow-installs``. For per-tool sandboxing on the
host, configure an MCP sandbox provider instead.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

# Secret keys bridged from the host keychain into the container env (the
# plaintext secrets.yaml file is only used when explicitly opted in via
# ONIT_ALLOW_FILE_SECRETS). Kept in sync with onit/setup.py SECRETS entries that have an env_var name.
# Per-endpoint API keys are bridged separately — their env var is derived from
# the endpoint's URL, so they cannot be listed ahead of time.
_SECRET_ENV_KEYS = [
    ("host_key", "OPENROUTER_API_KEY"),
    ("ollama_api_key", "OLLAMA_API_KEY"),
    # Additional Ollama keys (two or more accounts), same rotation order the
    # serving layer and web search read on the host.
    ("ollama_api_key_2", "OLLAMA_API_KEY_2"),
    ("ollama_api_key_3", "OLLAMA_API_KEY_3"),
    ("ollama_api_key_4", "OLLAMA_API_KEY_4"),
    ("ollama_api_key_5", "OLLAMA_API_KEY_5"),
    ("tavily_api_key", "TAVILY_API_KEY"),
    ("vllm_api_key", "VLLM_API_KEY"),
    ("openweathermap_api_key", "OPENWEATHERMAP_API_KEY"),
    ("github_token", "GITHUB_TOKEN"),
    ("huggingface_token", "HF_TOKEN"),
]

IMAGE_TAG = "onit:local"
DATA_VOLUME = "onit-data"
# Default resource caps tuned for long-running ML experiments. Memory is left
# unset (host's default = unlimited) so training jobs aren't OOM-killed at 2g.
# Users can clamp with --container-memory. pids-limit is high enough for
# DataLoader workers + torch.distributed + subprocess tools.
DEFAULT_MEMORY: str | None = None
DEFAULT_PIDS_LIMIT = "4096"
# /dev/shm for PyTorch DataLoader IPC — Docker's 64m default causes "Bus error"
# with num_workers>0. 4g covers typical training workloads.
DEFAULT_SHM_SIZE = "4g"
# /tmp tmpfs — wheel extraction, scratch files, dataset shuffling. Backed by
# host RAM, so keep reasonable but bigger than the old 4g.
DEFAULT_TMP_SIZE = "16g"

# CUDA runtime version baked into the image (see Dockerfile FROM line). Used to
# warn the user when the host driver's supported CUDA version is older — host
# driver CUDA must be >= image CUDA for GPU ops to work.
_IMAGE_CUDA = (12, 6)


def _check_docker() -> str:
    """Return the docker binary path, or exit with a helpful message."""
    docker = shutil.which("docker")
    if not docker:
        sys.stderr.write(
            "Error: 'docker' not found on PATH.\n"
            "Install Docker Desktop (https://docs.docker.com/get-docker/) "
            "and retry with `onit --container`.\n"
        )
        sys.exit(1)
    try:
        subprocess.run(
            [docker, "info"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        sys.stderr.write(
            "Error: Docker daemon is not reachable. Start Docker Desktop "
            "(or the docker service) and retry.\n"
        )
        sys.exit(1)
    return docker


def _repo_root() -> Path:
    """Return the directory containing the Dockerfile we ship with."""
    return Path(__file__).resolve().parent.parent


def _image_exists(docker: str) -> bool:
    result = subprocess.run(
        [docker, "image", "inspect", IMAGE_TAG],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def _ensure_data_volume_writable(docker: str) -> None:
    """Make the named data volume writable by any UID.

    The Dockerfile chmods ``/home/onit/data`` to 0777 so a freshly-created
    volume inherits those perms. But a volume that predates that change keeps
    its original 0755 + onit:onit ownership — and when the launcher later
    runs the container as the host user's UID/GID (to match bind mounts), the
    container can't write to that volume. Fix it idempotently by chmodding
    from a one-shot root container; no-op if the volume doesn't exist yet.
    """
    inspect = subprocess.run(
        [docker, "volume", "inspect", DATA_VOLUME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if inspect.returncode != 0:
        return  # volume will be created with 0777 from the image
    # -R because the volume already contains subdirs like .pip-cache and
    # .huggingface created (on first use) as onit:onit 0755 — those would
    # still reject writes from other UIDs even after we fix the top level.
    subprocess.run(
        [
            docker,
            "run",
            "--rm",
            "-u",
            "0:0",
            "--entrypoint",
            "chmod",
            "-v",
            f"{DATA_VOLUME}:/v",
            IMAGE_TAG,
            "-R",
            "0777",
            "/v",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _build_image(docker: str) -> None:
    root = _repo_root()
    if not (root / "Dockerfile").is_file():
        sys.stderr.write(
            f"Error: Dockerfile not found in {root}. The --container flag "
            "only works from a source checkout of onit.\n"
        )
        sys.exit(1)
    print(f"Building {IMAGE_TAG} (first run, may take a few minutes)...", file=sys.stderr)
    subprocess.run(
        [docker, "build", "-t", IMAGE_TAG, str(root)],
        check=True,
    )


def _collect_secret_env() -> list[str]:
    """Read host secrets and return ``-e KEY=VALUE`` args (ephemeral)."""
    try:
        from .setup import get_secret  # type: ignore[no-redef]
    except Exception:
        get_secret = lambda _key: None  # noqa: E731

    env_args: list[str] = []
    for keyring_key, env_name in _SECRET_ENV_KEYS:
        # CLI > env > keychain. Env takes precedence if set on the host.
        value = os.environ.get(env_name) or get_secret(keyring_key)
        if value:
            env_args.extend(["-e", f"{env_name}={value}"])
    return env_args


def _configured_hosts() -> list[str]:
    """Every endpoint URL named in ~/.onit/config.yaml, both config shapes."""
    cfg_path = Path(os.path.expanduser("~/.onit/config.yaml"))
    if not cfg_path.is_file():
        return []
    try:
        import yaml

        with open(cfg_path) as f:
            serving = (yaml.safe_load(f) or {}).get("serving") or {}
    except Exception:
        return []
    if not isinstance(serving, dict):
        return []
    hosts = []
    for entry in serving.get("endpoints") or []:
        if isinstance(entry, str):
            host, name = entry, None
        elif isinstance(entry, dict):
            host = entry.get("host")
            name = entry.get("name")
        else:
            host, name = None, None
        if host:
            hosts.append((str(host), str(name) if name else None))
    if serving.get("host"):
        hosts.append((str(serving["host"]), None))
    return hosts


def _collect_endpoint_key_env() -> list[str]:
    """Bridge each endpoint's own API key in under its derived env var.

    The container cannot reach the host keychain, and unlike the provider-named
    secrets these have no fixed variable name — it is computed from the URL.
    Without this an endpoint configured through 'onit setup' would authenticate
    on the host and 401 inside the container.
    """
    try:  # importable as a package module or, in tests, on its own
        from .setup import endpoint_env_var, get_endpoint_key
    except ImportError:
        try:
            from onit.setup import endpoint_env_var, get_endpoint_key
        except Exception:
            return []
    except Exception:
        return []
    env_args: list[str] = []
    seen: set[str] = set()
    for host, name in _configured_hosts():
        # Labeled accounts first: their key lives under host@label, and the
        # bare-URL slot is the fallback both it and an unlabeled entry read.
        for label in ([name] if name else []) + [None]:
            env_name = (
                endpoint_env_var(host)
                if label is None
                else (
                    "ONIT_ENDPOINT_KEY_"
                    + re.sub(r"[^A-Za-z0-9]+", "_", f"{host}@{label}").strip("_").upper()
                )
            )
            if env_name in seen:
                continue
            seen.add(env_name)
            value = get_endpoint_key(host, label)
            if value:
                env_args.extend(["-e", f"{env_name}={value}"])
    return env_args


def _config_mount_args() -> list[str]:
    """Mount ``~/.onit/config.yaml`` (and secrets.yaml, if opted in) read-only.

    The plaintext ``secrets.yaml`` fallback is only mounted when
    ``ONIT_ALLOW_FILE_SECRETS`` is set (see onit.setup._file_secrets_allowed):
    by default secrets reach the container as env vars bridged from the host
    keychain, so the plaintext file never needs to exist.
    """
    mounts: list[str] = []
    onit_dir = Path(os.path.expanduser("~/.onit"))
    cfg = onit_dir / "config.yaml"
    if cfg.is_file():
        mounts.extend(["-v", f"{cfg}:/home/onit/.onit/config.yaml:ro"])
    try:  # importable as a package module or, in tests, on its own
        from .setup import _file_secrets_allowed
    except ImportError:
        try:
            from onit.setup import _file_secrets_allowed
        except Exception:
            return mounts
    except Exception:
        return mounts
    if _file_secrets_allowed():
        secrets = onit_dir / "secrets.yaml"
        if secrets.is_file():
            mounts.extend(["-v", f"{secrets}:/home/onit/.onit/secrets.yaml:ro"])
    return mounts


def _host_user_args(bind_mount_count: int) -> list[str]:
    """Return ``--user HOST_UID:HOST_GID`` when bind mounts are in play.

    Bind-mounted host paths keep their host ownership inside the container.
    The Dockerfile's baked ``onit`` user (UID/GID 1000) doesn't match most
    hosts, so without this the in-container process can't read or write the
    mount. We only apply this on Linux; Docker Desktop (macOS/Windows) runs
    inside a VM that handles UID translation automatically.
    """
    if bind_mount_count <= 0:
        return []
    if sys.platform != "linux":
        return []
    try:
        uid, gid = os.getuid(), os.getgid()
    except AttributeError:
        return []
    return ["--user", f"{uid}:{gid}"]


def _runtime_args(
    *,
    memory: str | None = None,
    shm_size: str | None = None,
    tmp_size: str | None = None,
) -> list[str]:
    """Runtime flags for the container.

    Defense-in-depth on top of namespace isolation: the rootfs is mounted
    read-only, all capabilities are dropped, and privilege escalation is
    disabled (setuid binaries like sudo cannot elevate). Every path the
    runtime writes is either a RAM-backed tmpfs (ephemeral) or the named
    data volume (persistent — PIP_TARGET, HF caches, session artifacts).
    """
    args: list[str] = []
    # Read-only rootfs: writes only land on tmpfs mounts or the data volume.
    args.append("--read-only")
    args.extend(["--cap-drop", "ALL"])
    args.extend(["--security-opt", "no-new-privileges:true"])
    # Runtime state (settings, session transcripts). config.yaml/secrets.yaml
    # bind mounts nest inside this tmpfs (docker mounts by path depth).
    args.extend(["--tmpfs", "/home/onit/.onit:rw,size=128m"])
    # ~/.cache for tools that ignore XDG_CACHE_HOME (which points at the
    # persistent data volume for the big ML caches).
    args.extend(["--tmpfs", "/home/onit/.cache:rw,size=256m"])
    # /tmp sized generously for ML scratch (wheel extraction, dataset shards).
    args.extend(["--tmpfs", f"/tmp:rw,size={tmp_size or DEFAULT_TMP_SIZE}"])
    # /dev/shm for DataLoader workers — default 64m breaks multiprocess IPC.
    args.extend(["--shm-size", shm_size or DEFAULT_SHM_SIZE])
    args.extend(["--pids-limit", DEFAULT_PIDS_LIMIT])
    if memory or DEFAULT_MEMORY:
        args.extend(["--memory", memory or DEFAULT_MEMORY])
    return args


def _detect_gpu_support(docker: str) -> tuple[bool, str | None]:
    """Check if ``docker run --gpus all`` is viable on this host.

    Returns ``(available, warning)``. ``available`` is True only when both
    ``nvidia-smi`` resolves and Docker has the nvidia runtime registered.
    ``warning`` is set when the host driver's supported CUDA is older than the
    image's CUDA runtime — GPU ops may fail even if --gpus attaches.
    """
    if not shutil.which("nvidia-smi"):
        return (False, None)
    try:
        smi = subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return (False, None)

    # Docker needs the nvidia runtime registered (nvidia-container-toolkit).
    try:
        info = subprocess.run(
            [docker, "info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return (False, None)
    if "nvidia" not in info.lower():
        return (False, None)

    # Parse "CUDA Version: X.Y" from the nvidia-smi header — this is the max
    # CUDA the installed driver supports.
    m = re.search(r"CUDA Version:\s*([0-9]+)\.([0-9]+)", smi)
    if m:
        host_cuda = (int(m.group(1)), int(m.group(2)))
        if host_cuda < _IMAGE_CUDA:
            warn = (
                f"host NVIDIA driver supports CUDA {host_cuda[0]}.{host_cuda[1]} "
                f"but the container image uses CUDA "
                f"{_IMAGE_CUDA[0]}.{_IMAGE_CUDA[1]} — GPU ops may fail with "
                f"'CUDA driver version is insufficient'. Update the host driver."
            )
            return (True, warn)
    return (True, None)


def _extract_flag_value(args: list[str], flag: str) -> str | None:
    """Return the string value following ``flag`` in ``args``, or ``None``.

    Accepts both ``--flag VALUE`` and ``--flag=VALUE`` forms.
    """
    prefix = f"{flag}="
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            return args[i + 1]
        if tok.startswith(prefix):
            return tok.split("=", 1)[1]
    return None


def _auto_path_mounts(forwarded_args: list[str]) -> list[str]:
    """Bind-mount host paths referenced by forwarded path flags.

    The container has a read-only rootfs, so a ``--data-path /home/user/tts``
    passed through to the in-container onit would fail to create its target
    directory. Detect absolute host paths on these flags and mount them at
    the same path inside the container so the in-container process can use
    them unchanged.
    """
    mounts: list[str] = []
    # data_path is written to (session state, tool output) — rw.
    data_path = _extract_flag_value(forwarded_args, "--data-path")
    if data_path:
        expanded = os.path.abspath(os.path.expanduser(data_path))
        if expanded.startswith("/"):
            os.makedirs(expanded, exist_ok=True)
            mounts.extend(["-v", f"{expanded}:{expanded}:rw"])
    return mounts


def _extract_port(args: list[str], flag: str, default: int) -> int:
    """Return the integer value following ``flag`` in ``args``, or ``default``.

    Accepts both ``--flag 9500`` and ``--flag=9500`` forms.
    """
    prefix = f"{flag}="
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            try:
                return int(args[i + 1])
            except ValueError:
                return default
        if tok.startswith(prefix):
            try:
                return int(tok.split("=", 1)[1])
            except ValueError:
                return default
    return default


def _port_args(forwarded_args: list[str]) -> list[str]:
    """Map only the ports needed by the selected mode, honoring user overrides."""
    ports: list[str] = []
    if "--web" in forwarded_args:
        p = _extract_port(forwarded_args, "--web-port", 9000)
        ports.extend(["-p", f"{p}:{p}"])
    return ports


def _is_server_mode(forwarded_args: list[str]) -> bool:
    return "--web" in forwarded_args


def _run_docker(
    docker: str,
    forwarded_args: list[str],
    *,
    gpus: str | None = None,
    mounts: list[str] | None = None,
    memory: str | None = None,
    shm_size: str | None = None,
    tmp_size: str | None = None,
    allow_installs: bool = False,
) -> int:
    """Run a single containerised onit process via ``docker run``."""
    cmd = [docker, "run", "--rm"]

    # Terminal mode needs an interactive TTY; server mode just attaches.
    if not _is_server_mode(forwarded_args) and sys.stdin.isatty():
        cmd.extend(["-it"])
    else:
        cmd.append("-i")

    cmd.extend(_runtime_args(memory=memory, shm_size=shm_size, tmp_size=tmp_size))
    if gpus:
        available, warn = _detect_gpu_support(docker)
        if not available:
            print(
                "Note: --container-gpus requested but no usable GPU/"
                "nvidia-container-toolkit found on this host — starting "
                "without GPU attachment (torch will run on CPU).",
                file=sys.stderr,
            )
        else:
            if warn:
                print(f"Warning: {warn}", file=sys.stderr)
            cmd.extend(["--gpus", gpus])
    cmd.extend(_port_args(forwarded_args))
    cmd.extend(["-v", f"{DATA_VOLUME}:/home/onit/data"])
    # Anchor the agent's cwd in the persistent writable volume so shell tools
    # that write relative paths don't hit the read-only rootfs.
    cmd.extend(["--workdir", "/home/onit/data"])
    cmd.extend(_config_mount_args())
    auto_mounts = _auto_path_mounts(forwarded_args)
    cmd.extend(auto_mounts)
    for m in mounts or []:
        cmd.extend(["-v", m])
    # Match host UID/GID so bind-mounted directories are writable from inside.
    total_bind_mounts = (len(auto_mounts) // 2) + len(mounts or [])
    cmd.extend(_host_user_args(total_bind_mounts))
    cmd.extend(_collect_secret_env())
    cmd.extend(_collect_endpoint_key_env())
    if allow_installs:
        cmd.extend(["-e", "ONIT_ALLOW_PACKAGE_INSTALL=1"])
    cmd.append(IMAGE_TAG)
    cmd.extend(forwarded_args)

    # Forward signals to the docker client so the container tears down cleanly.
    proc = subprocess.Popen(cmd)

    def _forward(signum, _frame):
        try:
            proc.send_signal(signum)
        except ProcessLookupError:
            pass

    old_int = signal.signal(signal.SIGINT, _forward)
    old_term = signal.signal(signal.SIGTERM, _forward)
    try:
        return proc.wait()
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)


def build_run_command(
    docker: str,
    forwarded_args: list[str],
    *,
    config_mounts: list[str] | None = None,
    secret_env: list[str] | None = None,
    gpus: str | None = None,
    mounts: list[str] | None = None,
    memory: str | None = None,
    shm_size: str | None = None,
    tmp_size: str | None = None,
    allow_installs: bool = False,
) -> list[str]:
    """Assemble the ``docker run`` argv. Extracted for unit testing."""
    cmd = [docker, "run", "--rm"]
    if not _is_server_mode(forwarded_args):
        cmd.append("-it")
    else:
        cmd.append("-i")
    cmd.extend(_runtime_args(memory=memory, shm_size=shm_size, tmp_size=tmp_size))
    if gpus:
        cmd.extend(["--gpus", gpus])
    cmd.extend(_port_args(forwarded_args))
    cmd.extend(["-v", f"{DATA_VOLUME}:/home/onit/data"])
    cmd.extend(["--workdir", "/home/onit/data"])
    cmd.extend(config_mounts if config_mounts is not None else _config_mount_args())
    auto_mounts = _auto_path_mounts(forwarded_args)
    cmd.extend(auto_mounts)
    for m in mounts or []:
        cmd.extend(["-v", m])
    total_bind_mounts = (len(auto_mounts) // 2) + len(mounts or [])
    cmd.extend(_host_user_args(total_bind_mounts))
    if secret_env is not None:
        cmd.extend(secret_env)
    else:
        cmd.extend(_collect_secret_env())
        cmd.extend(_collect_endpoint_key_env())
    if allow_installs:
        cmd.extend(["-e", "ONIT_ALLOW_PACKAGE_INSTALL=1"])
    cmd.append(IMAGE_TAG)
    cmd.extend(forwarded_args)
    return cmd


def run(
    forwarded_args: list[str],
    *,
    gpus: str | None = None,
    mounts: list[str] | None = None,
    memory: str | None = None,
    shm_size: str | None = None,
    tmp_size: str | None = None,
    allow_installs: bool = False,
) -> int:
    """Entry point called from ``cli.main`` when ``--container`` is passed.

    ``forwarded_args`` are the remaining argv tokens (launcher-only flags
    already stripped) that should be handed to the in-container ``onit``
    entrypoint. ``gpus`` and ``mounts`` are launcher-only pass-throughs.
    ``memory``/``shm_size``/``tmp_size`` override the resource defaults.
    ``allow_installs`` permits version-pinned package installs in-container.
    """
    docker = _check_docker()
    if not _image_exists(docker):
        _build_image(docker)
    _ensure_data_volume_writable(docker)
    return _run_docker(
        docker,
        forwarded_args,
        gpus=gpus,
        mounts=mounts,
        memory=memory,
        shm_size=shm_size,
        tmp_size=tmp_size,
        allow_installs=allow_installs,
    )


# Launcher-only flags consumed by the launcher, NOT forwarded into the container.
_LAUNCHER_VALUE_FLAGS = frozenset(
    {
        "--container-gpus",
        "--container-mount",
        "--container-memory",
        "--container-shm-size",
        "--container-tmp-size",
    }
)
_LAUNCHER_BOOL_FLAGS = frozenset({"--container", "--container-allow-installs"})


def strip_launcher_args(argv: list[str]) -> list[str]:
    """Remove ``--container`` and its launcher-only siblings (and their values)."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in _LAUNCHER_BOOL_FLAGS:
            i += 1
            continue
        if tok in _LAUNCHER_VALUE_FLAGS:
            i += 2  # skip flag and its value
            continue
        if any(tok.startswith(f + "=") for f in _LAUNCHER_VALUE_FLAGS):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out
