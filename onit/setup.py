"""
Interactive setup wizard for OnIt.

Guides the user through configuring API keys, hosts, and preferences.
Secrets are stored in the OS keychain via the `keyring` library;
non-secret settings are written to ~/.onit/config.yaml.

Usage:
    onit setup          # interactive wizard
    onit setup --show   # display current configuration
    onit setup --delete tavily   # remove a stored key
"""

import getpass
import os
import re
import shutil
import sys
import sysconfig
from pathlib import Path

import yaml

try:
    import keyring

    KEYRING_AVAILABLE = True
except ImportError:
    KEYRING_AVAILABLE = False

SERVICE_NAME = "onit"
CONFIG_DIR = os.path.expanduser("~/.onit")
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.yaml")
_SECRETS_PATH = os.path.join(CONFIG_DIR, "secrets.yaml")


# ── Is there a keychain, or only the keyring package? ────────────────────────
# ``import keyring`` succeeding says a library is installed, not that anything
# can be stored. On a stock Ubuntu box with no libsecret/gnome-keyring, keyring
# still imports and still reports a backend -- keyring.backends.fail.Keyring,
# whose every operation raises NoKeyringError -- so a check that stops at the
# import reads as "keychain available" and every later store fails at the
# prompt, after the key has been typed. The probe below asks the backend
# itself, which is the only thing that knows.
_KEYRING_PROBED = False
_KEYRING_USABLE = False
_KEYRING_PROBE_REASON = ""


def _keyring_backend():
    """The keyring backend that would serve this process, or None.

    ``keyring.get_keyring()`` answers ``None`` -- not the fail backend -- when
    *no* backend imported, which is what a venv sees after ``pip install
    keyring`` with no ``secretstorage`` beside it. ``None`` is not an answer
    about the machine, though: keyring's own backend discovery may simply have
    run before the binding was installed, or picked nothing for reasons that
    have nothing to do with Secret Service. So when it returns None we ask
    again through ``keyring.core.init_backend()``, which re-runs discovery, and
    fall back to the Secret Service backend directly. Without this, a box that
    has everything installed still reports "backend none" and the advice keeps
    pointing at the wrong package.
    """
    if not KEYRING_AVAILABLE:
        return None
    try:
        backend = keyring.get_keyring()
    except Exception:
        backend = None
    if backend is not None:
        return backend
    return _keyring_backend_rediscovered()


def _keyring_backend_rediscovered():
    """Re-run keyring's backend discovery, then try Secret Service directly."""
    try:
        from keyring import core as keyring_core

        backend = keyring_core.init_backend()
        if backend is not None:
            return backend
    except Exception:
        pass
    try:
        from keyring.backends import SecretService

        backend = SecretService.Keyring()
        # Constructing is not enough: a backend with no D-Bus session builds
        # fine and raises on first use, which is the failure this whole
        # module exists to report before the key is typed.
        backend.priority  # noqa: B018 - raises when the backend is unusable
        return backend
    except Exception:
        return None


def _keyring_usable() -> bool:
    """True when a keychain backend can actually store a secret.

    A missing keyring package, the fail backend, and a backend whose
    constructor raises all mean the same thing to a caller: there is nowhere
    to put a secret. Memoized -- backend detection is not free and does not
    change during a run.
    """
    global _KEYRING_PROBED, _KEYRING_USABLE, _KEYRING_PROBE_REASON
    if _KEYRING_PROBED:
        return _KEYRING_USABLE
    backend = _keyring_backend()
    usable = backend is not None
    if usable:
        # The fail backend is keyring's stand-in for "no recommended backend
        # was available"; it is always viable and always raises.
        name = type(backend).__name__
        module = type(backend).__module__
        if name == "Keyring" and module.endswith("keyring.backends.fail"):
            usable = False
        elif module.endswith("keyring.backends.null"):
            usable = False
    if usable:
        # A backend that exists is not a backend that works: the Secret
        # Service backend builds happily with no daemon listening and raises
        # on the first store. Only a round trip settles it.
        usable, _KEYRING_PROBE_REASON = _keychain_probe()
    _KEYRING_PROBED = True
    _KEYRING_USABLE = usable
    return usable


def keyring_usable() -> bool:
    """Public form of the probe, for callers that report where secrets live."""
    return _keyring_usable()


# ── Why the keychain is unusable, in words that name the next command ────────
# "No OS keychain available" is true on every failing Ubuntu box and useless on
# all of them: the fix differs completely between a missing libsecret, a
# missing keyring package, and -- the common one over SSH -- a Secret Service
# that exists but has no unlocked collection in this session. The diagnosis
# below separates those three, so the message can print the one command that
# actually applies instead of a list to guess from.
_KEYCHAIN_DIAGNOSED = False
_KEYCHAIN_DIAGNOSIS = ""


def _keychain_diagnosis() -> str:
    """One line naming why no keychain can be used here, memoized.

    Returns "" when a keychain *is* usable.
    """
    global _KEYCHAIN_DIAGNOSED, _KEYCHAIN_DIAGNOSIS, _KEYRING_PROBE_REASON
    if _KEYCHAIN_DIAGNOSED:
        return _KEYCHAIN_DIAGNOSIS
    _KEYCHAIN_DIAGNOSED = True
    _KEYRING_PROBE_REASON = ""
    if _keyring_usable():
        _KEYCHAIN_DIAGNOSIS = ""
        return ""
    if not KEYRING_AVAILABLE:
        _KEYCHAIN_DIAGNOSIS = (
            "the 'keyring' package is not installed in this Python "
            "environment (apt install python3-keyring)"
        )
        return _KEYCHAIN_DIAGNOSIS
    backend = _keyring_backend()
    module = type(backend).__module__ if backend is not None else ""
    if _KEYRING_PROBE_REASON:
        # The probe is the authority: it tried to store a secret and says why
        # that failed. Everything below is a guess about a backend that never
        # got that far.
        _KEYCHAIN_DIAGNOSIS = _KEYRING_PROBE_REASON
        return _KEYCHAIN_DIAGNOSIS
    if backend is None or module.endswith("keyring.backends.fail"):
        # ``keyring.get_keyring()`` returns None when no backend imported at
        # all -- the state a venv reaches after ``pip install keyring`` with
        # no ``secretstorage`` beside it, since secretstorage is the only
        # Linux backend keyring ships and it is a separate distribution.
        if _interpreter_is_venv() and not _secretstorage_importable():
            _KEYCHAIN_DIAGNOSIS = (
                "the 'keyring' package is installed in this virtualenv but "
                "'secretstorage' is not, so keyring has no backend to use "
                "(pip install secretstorage -- apt packages are not visible "
                "inside a venv)"
            )
            return _KEYCHAIN_DIAGNOSIS
        if backend is None and sys.platform.startswith("linux"):
            # Both packages are present and keyring still found no backend:
            # the remaining cause is the Secret Service itself, not Python.
            _KEYCHAIN_DIAGNOSIS = (
                "the keyring and secretstorage packages are installed but no "
                "Secret Service answered, so keyring has no backend to use "
                "(the daemon is not running in this session -- see the start "
                "command below)"
            )
            return _KEYCHAIN_DIAGNOSIS
    if module.endswith("keyring.backends.fail"):
        # The fail backend is chosen when no recommended backend imported.
        # On Linux that is almost always the libsecret python binding, which
        # is a separate apt package from libsecret itself.
        if sys.platform.startswith("linux"):
            _KEYCHAIN_DIAGNOSIS = (
                "the 'keyring' package is installed but has no backend: the "
                "libsecret Python binding is missing (apt install "
                "libsecret-1-0 gnome-keyring python3-secretstorage "
                "python3-keyring)"
            )
        else:
            _KEYCHAIN_DIAGNOSIS = "the 'keyring' package is installed but has no usable backend"
        return _KEYCHAIN_DIAGNOSIS
    _KEYCHAIN_DIAGNOSIS = (
        f"the keyring backend {type(backend).__name__ if backend else 'None'} "
        "cannot store a secret in this session"
    )
    return _KEYCHAIN_DIAGNOSIS


def _secret_service_reachable() -> bool:
    """True when a D-Bus session with a Secret Service is reachable.

    Distinguishes "no Secret Service at all" from "one is running but this
    shell has no D-Bus session to reach it" -- the difference between
    installing gnome-keyring and simply starting it under dbus-run-session.
    """
    if not sys.platform.startswith("linux"):
        return False
    if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        return False
    try:
        import secretstorage  # noqa: F401
        import secretstorage.exceptions  # noqa: F401
    except Exception:
        return False
    try:
        return bool(secretstorage.get_all_collections())
    except Exception:
        return False


def _secret_service_present() -> bool:
    """True when a Secret Service answers on the session bus, locked or not.

    ``_secret_service_reachable`` answers "can a secret be stored *now*":
    it counts only collections an unlocked read can see. This answers the
    weaker question "is the daemon running at all" -- which is the one the
    doctor needs, because the reported box had a live daemon, a store that
    failed on the locked collection, and a doctor body that said no service
    had answered: three rows disagreeing about the same daemon. A locked
    collection is fixed with --unlock, not by starting another daemon, so
    the two states must not share a message.
    """
    if not sys.platform.startswith("linux"):
        return False
    if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        return False
    try:
        import secretstorage  # noqa: F401
        import secretstorage.exceptions  # noqa: F401
    except Exception:
        return False
    try:
        connection = secretstorage.dbus_init()
        secretstorage.get_all_collections(connection)
        # An empty list is an answer: the daemon is up, its collection is
        # simply missing or locked. Only an exception means nobody answered.
        return True
    except Exception:
        return False


def _keychain_setup_hint() -> str:
    """How to get a real keychain on this machine, as numbered steps.

    The old text said ``pip install keyring``, which is already done on any
    box that reaches this message -- the package imports, it is the *backend*
    that is missing. On Ubuntu the backend is libsecret plus a running
    Secret Service, so the steps name those, then a one-line probe that tells
    the person whether it worked before they re-run setup.
    """
    install = _keychain_install_command()
    if _interpreter_is_venv():
        install_note = [
            "     This interpreter is a virtualenv, so pip is the right tool:",
            "     apt installs into /usr/lib/python3/dist-packages, which a",
            "     venv does not read, so apt would change nothing here.",
            "     gnome-keyring-daemon is the exception -- it is a system",
            "     binary, so apt is the only way to install it.",
        ]
    else:
        install_note = [
            "     Use apt, not pip: on Ubuntu 23.04+ pip refuses with",
            "     'externally-managed-environment' (PEP 668), and apt installs",
            "     into the system Python that /usr/bin/onit runs on.",
        ]
    lines = [
        "  1. Install the Secret Service backend and the keyring packages:",
        f"       {install}",
        *install_note,
        "  2. Check it works (prints a keychain backend, not 'fail'):",
        f'       python -c "import keyring; print(keyring.get_keyring())"',
        "     and store a test secret:",
        f"       python -c \"import keyring; keyring.set_password('{SERVICE_NAME}',"
        " 'probe', 'x'); print('ok')\"",
        "  3. No desktop session (SSH, container, WSL, CI)? The daemon needs a",
        "     D-Bus session to talk to. One command starts both and runs setup",
        "     inside them, so the key lands in the keychain:",
        *_keyring_start_hint(),
        "     If it still says no keychain, run the probe by hand -- it prints",
        "     the exact error the keychain gave:",
        "       onit setup --doctor",
        "  4. Or skip the keychain and export the key as an environment",
        "     variable in this shell instead.",
    ]
    return "\n".join(lines)


def _keychain_short_hint() -> str:
    """The one step still missing here, or the full guide when unsure.

    Decided from what is actually installed: packages present and no daemon
    answering means the only remaining step is starting it, and printing the
    install list again sends the person back to commands that already
    succeeded.
    """
    if not _secretstorage_importable() or not KEYRING_AVAILABLE:
        return "  For a real keychain, see:\n" + _keychain_setup_hint()
    if not _gnome_keyring_daemon_present():
        return (
            "  The Python side is complete; the daemon binary is missing:\n"
            "       sudo apt install gnome-keyring libsecret-1-0\n"
            "  Then start it and re-check:\n" + "\n".join(_keyring_start_hint())
        )
    if not _secret_service_reachable():
        # Everything is installed and nothing answers: either the daemon is
        # not running, or the binding is present but cannot reach a bus. The
        # probe's own reason is the only thing that tells those apart, and it
        # is already in the diagnosis line above.
        if _secret_service_present():
            return (
                "  A Secret Service is running, but its collection is locked --"
                " that is what\nthe store failed on. Unlock it and run setup"
                " inside the same session:\n" + "\n".join(_keyring_start_hint())
            )
        return (
            "  The Python side is complete -- what is missing is a running Secret"
            " Service.\n  Start it and run setup inside the same session:\n"
            + "\n".join(_keyring_start_hint())
            + "\n  'onit setup --doctor' says which part is still missing."
        )
    return (
        "  A Secret Service answers, but the store still failed -- the reason"
        " above is\nthe keychain's own error. Re-check with:\n"
        "       onit setup --doctor"
    )


# ── Configurable secrets ────────────────────────────────────────────
# (keyring_key, prompt_label, env_var_name)
# Split by what the key is for so the wizard can ask for model-serving
# credentials alongside the endpoints they authenticate, and keep unrelated
# integrations in their own section.
# An endpoint's API key is now asked for and stored per endpoint, addressed by
# its URL (see endpoint_secret_name below), because that is what a key actually
# belongs to: two vLLM servers with different keys could not be expressed by a
# single ``vllm_api_key``, and nothing but the URL decided which of these four
# a request used.
#
# These stay readable so an install predating that keeps working — a host with
# no key of its own falls back to whichever of them its URL selects — but the
# wizard no longer offers them, and nothing writes them any more.
LEGACY_SERVING_SECRETS = [
    ("host_key", "OpenRouter API key (legacy fallback)", "OPENROUTER_API_KEY"),
    ("openai_api_key", "OpenAI API key (legacy fallback)", "OPENAI_API_KEY"),
    ("vllm_api_key", "vLLM API key (legacy fallback)", "VLLM_API_KEY"),
]

OLLAMA_SECRET_KEY = "ollama_api_key"
# Additional Ollama keys, for two or more accounts. Numbered from 2: the
# unnumbered key stays the primary so an existing install keeps working and
# the web search reader (which sees only OLLAMA_API_KEY) is unaffected.
OLLAMA_EXTRA_SECRET_PREFIX = "ollama_api_key_"
OLLAMA_MAX_KEYS = 5

# Set when the endpoint editor stores the shared Ollama key during this run.
# Only then may the Integrations section show it instead of asking: a key
# that was already there is exactly the one a rerun is meant to change.
_OLLAMA_KEY_ENTERED_THIS_RUN = False


def ollama_secret_keys() -> list[str]:
    """Every Ollama key slot, in rotation order: primary first.

    Slots are dense — the list stops at the first unset one — so deleting a
    middle key shifts the rest up rather than leaving a hole the rotation
    would skip.
    """
    keys = [OLLAMA_SECRET_KEY]
    for n in range(2, OLLAMA_MAX_KEYS + 1):
        key = f"{OLLAMA_EXTRA_SECRET_PREFIX}{n}"
        if get_secret(key):
            keys.append(key)
        else:
            break
    return keys


def ollama_keys() -> list[str]:
    """The stored Ollama key values, in rotation order (empty when none)."""
    values = []
    for key in ollama_secret_keys():
        value = get_secret(key)
        if value:
            values.append(value)
    return values


INTEGRATION_SECRETS = [
    # Still prompted, and not only a serving credential: without it the web
    # search tool is switched off (see cli.py), which is why it did not move
    # into the per-endpoint keys with the rest.
    ("ollama_api_key", "Ollama API key (web search + Ollama hosts)", "OLLAMA_API_KEY"),
    # Optional first tier for web search: when set, the search tool tries
    # Tavily before Ollama and before the DuckDuckGo fallback.
    ("tavily_api_key", "Tavily API key (web search, optional first tier)", "TAVILY_API_KEY"),
    (
        "openweathermap_api_key",
        "OpenWeatherMap API key (enables weather tool)",
        "OPENWEATHERMAP_API_KEY",
    ),
    ("web_google_client_id", "Google OAuth2 client ID (for web UI auth)", None),
    ("web_google_client_secret", "Google OAuth2 client secret (for web UI auth)", None),
    ("github_token", "GitHub personal access token (for git operations)", "GITHUB_TOKEN"),
    ("huggingface_token", "HuggingFace access token (for model hub access)", "HF_TOKEN"),
]

SECRETS = LEGACY_SERVING_SECRETS + INTEGRATION_SECRETS

# Lookup table: keyring_key → env_var_name (for keys that have one).
# Used by get_secret() to check env vars before keyring/file — critical in
# container mode where the OS keychain is unreachable but the container
# launcher injects secrets as env vars (e.g. GITHUB_TOKEN).
_SECRET_ENV_MAP: dict[str, str] = {key: env for key, _, env in SECRETS if env}

# ── Non-secret settings ────────────────────────────────────────────
# (dot_path, prompt_label, default_value)
# An empty default marks an optional setting; entering "-" at the prompt
# clears a previously saved value.
DEFAULT_DATA_PATH = "~/sandbox"

# Host/model settings are no longer prompted one by one — the endpoint editor
# collects them as a ranked list and writes back whichever shape fits. They
# stay here so show_config and any config reader still knows their labels.
HOST_SETTINGS = [
    ("serving.host", "LLM endpoint URL (vLLM / OpenRouter / Ollama)", "http://localhost:8000/v1"),
    ("serving.model", "Model name (blank = auto-detect from endpoint)", ""),
]

SERVING_SETTINGS = [
    (
        "serving.load_balancer",
        "Load balancing algorithm (sticky / round_robin / random / least_busy)",
        "sticky",
    ),
]

GENERAL_SETTINGS = [
    ("data_path", f"Working directory for agent files (default: {DEFAULT_DATA_PATH})", ""),
    ("theme", "UI theme (dark / white)", "dark"),
    ("web_port", "Web UI port", "9000"),
    ("timeout", "Request timeout in seconds (-1 = none)", "-1"),
]

SETTINGS = HOST_SETTINGS + SERVING_SETTINGS + GENERAL_SETTINGS

_HOST_SETTINGS = {dotpath for dotpath, _, _ in HOST_SETTINGS}

# Default host offered when configuring the very first endpoint.
DEFAULT_HOST = "http://localhost:8000/v1"

# The endpoints most installs want, one per provider.  Numbered, because a
# number is faster to type than a URL and names the provider at the same
# time: at the endpoint prompt "1" means the local Ollama, "4" means
# OpenRouter.  The URLs are the canonical spellings — the same ones the
# key-addressing and the provider rules key off.
ENDPOINT_PRESETS = (
    ("ollama", "http://localhost:11434/v1"),
    ("vllm", "http://localhost:8000/v1"),
    ("sglang", "http://localhost:30000/v1"),
    ("openrouter", "https://openrouter.ai/api/v1"),
    ("vercel", "https://ai-gateway.vercel.sh/v1"),
    ("openai", "https://api.openai.com/v1"),
    ("claude", "https://api.anthropic.com/v1"),
    ("ollama-cloud", "https://ollama.com"),
)

# Example endpoints shown at the top of the wizard, one per provider.
ENDPOINT_EXAMPLES = (
    "vLLM: http://localhost:8000/v1  |  "
    "Ollama cloud: https://ollama.com  |  "
    "Ollama local: http://localhost:11434/v1  |  "
    "OpenRouter: https://openrouter.ai/api/v1  |  "
    "OpenAI: https://api.openai.com/v1"
)


# ── Helpers ─────────────────────────────────────────────────────────


def _get_nested(data: dict, dotpath: str):
    """Get a value from a nested dict using 'a.b.c' notation."""
    keys = dotpath.split(".")
    for k in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(k)
    return data


def _set_nested(data: dict, dotpath: str, value):
    """Set a value in a nested dict using 'a.b.c' notation."""
    keys = dotpath.split(".")
    for k in keys[:-1]:
        data = data.setdefault(k, {})
    data[keys[-1]] = value


def _load_config() -> dict:
    """Load existing config from ~/.onit/config.yaml or return empty dict."""
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


def _save_config(data: dict):
    """Write config dict to ~/.onit/config.yaml."""
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


_FILE_SECRETS_ENV = "ONIT_ALLOW_FILE_SECRETS"


class SecretStorageError(RuntimeError):
    """No keychain and no opted-in plaintext file: a secret cannot be stored.

    Raised by ``store_secret`` when both stores refuse. Callers that serve
    a request or run a wizard catch this and report the fix instructions
    instead of letting it crash the process.
    """


# Opt-in recorded inside secrets.yaml itself. Once a person has explicitly
# consented to the plaintext fallback (see _offer_file_fallback), the file is
# self-authorizing: reads work in later sessions without re-exporting the
# env var, because the consent travels with the file it authorizes.
_FILE_SECRETS_MARKER = "_allow_file_secrets"


def _file_secrets_allowed() -> bool:
    """True when plaintext file secrets may be *written* here.

    ~/.onit/secrets.yaml is a plaintext fallback that exists for environments
    with no OS keychain (e.g. headless servers without gnome-keyring). Writing
    it is off by default: the opt-in is the ONIT_ALLOW_FILE_SECRETS env var.
    An explicit yes at the setup prompt authorizes one write in that run and
    records the consent marker in the file, so every later *read* works
    without the env var being exported again -- but it does not leave the
    door open for later writes.

    Reading is a separate question, answered by ``_file_secrets_readable``:
    a key that is already in the file is not made to disappear by a keychain
    that has since become usable.

    The marker is deliberately *not* consulted here. It records read consent,
    which ``_file_secrets_readable`` already honours; letting it count as
    write consent too would collapse the two questions back into one, and
    the two-questions split is what keeps a stored key readable while new
    writes still go to the keychain.
    """
    val = os.environ.get(_FILE_SECRETS_ENV)
    if bool(val) and val.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return True
    return False


def _file_secrets_marked() -> bool:
    """True when secrets.yaml exists and carries its consent marker.

    The marker is what an explicit yes at the setup prompt writes, so it is
    the file's own record that someone agreed to keep secrets in it. It says
    nothing about the env var, which is why reads and writes ask different
    questions.
    """
    if not os.path.isfile(_SECRETS_PATH):
        return False
    try:
        with open(_SECRETS_PATH, "r") as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return False
    if not isinstance(data, dict):
        return False
    return bool(data.get(_FILE_SECRETS_MARKER))


def _file_secrets_readable() -> bool:
    """True when secrets already in secrets.yaml should be read back.

    Wider than ``_file_secrets_allowed`` on purpose. The reported bug: a key
    saved on a keyring-less Ubuntu box (yes at the consent prompt, marker
    written) vanished from ``onit setup --show`` the moment a keyring package
    was installed -- every read was gated on the *write* opt-in, which that
    box never had, so the key was still in the file and invisible to the tool
    that wrote it. A keychain becoming available must not hide a secret the
    person already agreed to store; it only means new secrets go there.
    """
    return _file_secrets_allowed() or _file_secrets_marked()


def _file_store_secret(key: str, value: str):
    """Fallback: persist secret in ~/.onit/secrets.yaml (owner-only perms).

    Refuses to create the file unless ONIT_ALLOW_FILE_SECRETS is set.
    """
    if not _file_secrets_allowed():
        raise SecretStorageError(
            "No OS keychain available and plaintext file secrets are "
            f"disabled. To store '{key}', either:\n"
            f"  Why: {_keychain_diagnosis()}.\n"
            f"{_keychain_setup_hint()}\n"
            "  5. Set the secret as an environment variable "
            f"({_SECRET_ENV_MAP.get(key, 'see onit docs')}).\n"
            "  6. Explicitly opt in to plaintext file storage by setting "
            f"{_FILE_SECRETS_ENV}=1, or answer yes when setup offers the "
            "file fallback at the prompt."
        )
    _write_file_secret(key, value)


def _file_get_secret(key: str) -> str | None:
    """Fallback: read secret from ~/.onit/secrets.yaml."""
    if not os.path.isfile(_SECRETS_PATH):
        return None
    # A bind-mounted secrets.yaml from the host may be unreadable inside a
    # container due to UID mismatch — treat as "not present" rather than crash.
    try:
        with open(_SECRETS_PATH, "r") as f:
            data = yaml.safe_load(f) or {}
    except OSError:
        return None
    return data.get(key)


def store_secret(key: str, value: str):
    """Store a secret in the OS keychain, falling back to file storage."""
    keyring_error: Exception | None = None
    if _keyring_usable():
        try:
            keyring.set_password(SERVICE_NAME, key, value)
            return
        except Exception as exc:
            keyring_error = exc
    try:
        _file_store_secret(key, value)
    except SecretStorageError as exc:
        if keyring_error is not None:
            raise SecretStorageError(
                f"{exc}\n\n(OS keychain attempt failed: {keyring_error})"
            ) from keyring_error
        raise


def _try_store_secret(key: str, value: str, label: str) -> bool:
    """Store one secret, reporting a storage failure instead of raising.

    A headless box with no keychain backend used to kill the whole wizard
    mid-prompt: the traceback buried the endpoint the person was adding and
    lost every answer typed so far. The fix instructions matter more than the
    crash, so print them, say what was lost, and let the caller continue.
    Returns True when the secret was stored.
    """
    try:
        store_secret(key, value)
        return True
    except SecretStorageError as exc:
        print(f"  Could not store the {label}: {exc}", file=sys.stderr)
        # A keyring-less environment is exactly where the 0600 file fallback
        # was designed to be used, so offer it right here instead of sending
        # the person away to re-run setup with an env var. Consent must be
        # explicit: an interactive yes here, or the env var in non-interactive
        # runs. On a yes, write the consent marker plus the secret in one go
        # -- the marker travels with the file, so this one answer also makes
        # every later read work without the env var being exported again.
        if sys.stdin.isatty() and _offer_file_fallback(key, value):
            return True
        print(
            f"  Fastest fix on a keyring-less box: re-run setup with"
            f" {_FILE_SECRETS_ENV}=1 to store secrets in {_SECRETS_PATH}"
            " (mode 0600, owner-only).",
            file=sys.stderr,
        )
        print(
            "  For a real keychain instead, the steps are the numbered options"
            " above -- libsecret-1-0 is the C library, python3-secretstorage"
            " is the binding keyring actually needs. Install both with apt:"
            " pip refuses on Ubuntu 23.04+ (externally-managed-environment).",
            file=sys.stderr,
        )
        return False


def _ask_plaintext_consent(key: str) -> bool:
    """Ask whether one secret may go in the 0600 file; True on an explicit yes.

    The question is asked *before* the secret is typed, not after. Asking
    afterwards put a second, unrelated prompt between the key prompt and the
    next field, and a bare Enter there -- the reflex answer at every other
    prompt in this wizard -- silently meant no, so the key was dropped and
    the run looked like it had failed again. Asked first, the answer is part
    of the key prompt itself: a yes means the key goes to the file, a no
    means it is not collected at all and nothing is lost by surprise.

    Reads stdin, so it is only reached on an interactive run.
    """
    try:
        print(
            f"  No OS keychain here ({_keychain_diagnosis()}).\n"
            f"  Store '{key}' in {_SECRETS_PATH}"
            " (mode 0600, owner-only, plaintext)?",
            file=sys.stderr,
        )
        print(
            "  Type y to save it there, or n to leave it unset: ",
            file=sys.stderr,
            end="",
        )
        answer = input().strip().lower()
    except EOFError:
        return False
    if answer in {"y", "yes"}:
        return True
    print(
        "  Not stored: you answered no, so no key was asked for and none was saved.",
        "  You can re-run 'onit setup' and answer y to save it.",
        file=sys.stderr,
        sep="\n",
    )
    return False


def _offer_file_fallback(key: str, value: str) -> bool:
    """Ask to store an already-typed secret in ~/.onit/secrets.yaml; store on yes.

    Returns True when the secret was stored (consent given), False when the
    person declined or the answer was unreadable (EOF/ piping), in which case
    the caller falls back to reporting the re-run options.

    The prompts ask for consent first (``_ask_plaintext_consent``), so this
    is the path for a store that fails after the value is in hand -- a
    keychain that is present but refuses, say.
    """
    if not _ask_plaintext_consent(key):
        return False
    _write_file_secret(key, value)
    print(
        f"  Stored in {_SECRETS_PATH} (mode 0600). Reads work in later runs without the env var.",
        file=sys.stderr,
    )
    return True


def _will_store_secret() -> bool:
    """True when a secret typed right now has somewhere to go.

    Either store can take it: the OS keychain, or the 0600 file once it has
    been opted in (env var or an earlier yes). When neither can, the key
    prompts ask for consent first instead of collecting a value they would
    have to throw away.
    """
    if _keyring_usable():
        return True
    if _file_secrets_allowed():
        return True
    return bool(sys.stdin.isatty())


def _read_secret(prompt: str, key: str) -> str:
    """Read one secret, asking about the plaintext file first when it is the only store.

    On a keyring-less box with no opt-in yet, the consent question comes
    before the key prompt: answering yes makes the key prompt read normally
    and stores the value in the 0600 file, answering no skips the key
    entirely. Everywhere else this is a plain ``getpass`` read.
    """
    if _keyring_usable() or _file_secrets_allowed():
        return getpass.getpass(prompt).strip()
    if not sys.stdin.isatty():
        # No terminal to ask on: read the key as usual and let the store
        # report that it had nowhere to put it.
        return getpass.getpass(prompt).strip()
    if not _ask_plaintext_consent(key):
        return ""
    value = getpass.getpass(prompt).strip()
    if value:
        _write_file_secret(key, value)
        print(
            f"  Stored in {_SECRETS_PATH} (mode 0600). Reads work in later runs"
            " without the env var.",
            file=sys.stderr,
        )
    return value


def _write_file_secret(key: str, value: str):
    """Persist one secret to secrets.yaml, recording consent on first write."""
    os.makedirs(CONFIG_DIR, exist_ok=True)
    data = {}
    if os.path.isfile(_SECRETS_PATH):
        try:
            with open(_SECRETS_PATH, "r") as f:
                data = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError):
            data = {}
    data[_FILE_SECRETS_MARKER] = True
    data[key] = value
    with open(_SECRETS_PATH, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    os.chmod(_SECRETS_PATH, 0o600)


def delete_secret(key: str):
    """Remove a secret from the OS keychain and the file fallback."""
    if _keyring_usable():
        try:
            keyring.delete_password(SERVICE_NAME, key)
        except Exception:
            pass
    if _file_secrets_readable() and os.path.isfile(_SECRETS_PATH):
        try:
            with open(_SECRETS_PATH, "r") as f:
                data = yaml.safe_load(f) or {}
            if key in data:
                del data[key]
                with open(_SECRETS_PATH, "w") as f:
                    yaml.dump(data, f, default_flow_style=False, sort_keys=False)
                os.chmod(_SECRETS_PATH, 0o600)
        except OSError:
            pass


def get_secret(key: str) -> str | None:
    """Retrieve a secret: env var > OS keychain > file fallback.

    Checking the env var first makes this work inside containers where the
    host OS keychain is unreachable but the launcher injected secrets as env
    vars (e.g. GITHUB_TOKEN bridged in by container_launcher).
    """
    env_var = _SECRET_ENV_MAP.get(key)
    if env_var:
        val = os.environ.get(env_var)
        if val:
            return val
    if _keyring_usable():
        try:
            val = keyring.get_password(SERVICE_NAME, key)
            if val is not None:
                return val
        except Exception:
            pass
    return _file_get_secret(key) if _file_secrets_readable() else None


# ── Per-endpoint API keys ───────────────────────────────────────────
# One key per endpoint, addressed by its URL. The URL is the identity because
# it is the only field an endpoint cannot be without: ``name`` is optional and
# editable, and an index moves the moment a server is added above it.

_ENDPOINT_SECRET_PREFIX = "endpoint_key:"

# Which provider-named secret still authenticates a host that has no key of
# its own. First matching fragment wins; the last entry is the default, and
# matches nothing explicitly. ``required`` marks a provider that cannot answer
# at all without a key, where a missing one is worth an error rather than an
# attempt.
LEGACY_ENDPOINT_KEYS = (
    (("openrouter.ai",), "host_key", "OPENROUTER_API_KEY", "OpenRouter", True),
    (("api.openai.com",), "openai_api_key", "OPENAI_API_KEY", "OpenAI", True),
    (("ollama.com", "ollama.ai"), "ollama_api_key", "OLLAMA_API_KEY", "Ollama cloud", True),
    (
        ("huggingface.co", "router.huggingface.co"),
        "huggingface_token",
        "HF_TOKEN",
        "HuggingFace",
        True,
    ),
    ((), "vllm_api_key", "VLLM_API_KEY", "vLLM", False),
)


def normalize_host(host: str) -> str:
    """The form of a URL that addresses its key.

    A trailing slash is the one difference between two spellings of the same
    endpoint that a user will not notice and that would otherwise hide the key
    they just stored.
    """
    return (host or "").strip().rstrip("/")


def endpoint_identity(
    host: str, model: str | None = None, name: str | None = None
) -> tuple[str, str, str]:
    """What tells two endpoints apart: URL, model, and account label.

    A URL alone is not an identity. Ollama cloud is a single host serving
    many models, so ``https://ollama.com`` with ``glm-5.3:cloud`` and the
    same URL with ``qwen3:cloud`` are two endpoints, not one repeated -- and
    treating them as one is what silently dropped every model after the
    first. The model is compared as written (model ids are case-sensitive),
    with only surrounding space ignored, so a blank model -- auto-detect --
    is its own identity, distinct from any named one.

    The label (a config entry's ``name``) is the third part: two *accounts*
    on the same host and model differ only by which API key authenticates
    them, and the label is the only thing a user can give one entry that
    the other does not have. Unlabeled duplicates stay one identity -- a
    label exists to name an account, not to multiply endpoints by accident.
    """
    return (normalize_host(host), str(model or "").strip(), str(name or "").strip())


def entry_identity(entry: dict) -> tuple[str, str, str]:
    """``endpoint_identity`` for a config entry."""
    return endpoint_identity(entry.get("host", ""), entry.get("model"), entry.get("name"))


def entry_label(entry: dict) -> str:
    """How a config entry is named in a note or a table.

    Its label when it has one, otherwise its URL and model: one Ollama cloud
    host can carry several models, and the URL alone would name all of them.
    """
    name = entry.get("name")
    if name:
        return str(name)
    model = entry.get("model")
    return f"{entry['host']} ({model})" if model else str(entry["host"])


def is_ollama_host(host: str) -> bool:
    """True for Ollama endpoints: cloud (ollama.com/.ai) or local (:11434).

    Delegates to ``serving.balancer.is_ollama_host``, which holds the one copy
    of the rule.  It was duplicated here so the wizard could warn about the
    fallback rule without importing the serving stack; balancer is stdlib-only
    and imports nothing back, so the import costs nothing and the two can no
    longer drift.
    """
    from onit.model.serving.balancer import is_ollama_host as _canonical

    return _canonical(host)


def is_ollama_cloud_host(host: str) -> bool:
    """True for Ollama's cloud endpoints, whose key web search also uses.

    Local Ollama (:11434) takes no key, so it is excluded; ``is_ollama_host``
    is the broader test the fallback rule needs.
    """
    host = host or ""
    return "ollama.com" in host or "ollama.ai" in host


def endpoint_key_ref(host: str, name: str | None = None) -> str:
    """The address a key is stored under for one endpoint (host, label).

    Unlabeled endpoints address by URL alone, exactly as before. A labeled
    one -- a second account on the same host and model -- appends ``@label``,
    so each account keeps its own key instead of the second overwriting the
    first.
    """
    host = normalize_host(host)
    label = str(name or "").strip()
    return f"{host}@{label}" if label else host


def endpoint_secret_name(host: str, name: str | None = None) -> str:
    """Keychain entry name holding the API key for ``host``."""
    return f"{_ENDPOINT_SECRET_PREFIX}{endpoint_key_ref(host, name)}"


def endpoint_env_var(host: str) -> str:
    """Env var an endpoint's key may be injected under.

    Needed where the OS keychain is unreachable — inside a container, or a
    deployment that ships secrets as environment. Two URLs differing only in
    punctuation slug to the same name; the keychain entry keeps the URL whole,
    so only this form can collide, and only between endpoints that are nearly
    the same address already.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "_", normalize_host(host)).strip("_").upper()
    return f"ONIT_ENDPOINT_KEY_{slug}"


def get_endpoint_key(host: str, name: str | None = None) -> str | None:
    """The API key stored for one endpoint: env var > keychain > file.

    A labeled endpoint -- a distinct account on a shared host -- first
    checks its own ``host@label`` slot, then falls back to the plain
    per-URL slot.  That fallback keeps a key stored before the label
    existed working when the entry is later given a name.
    """
    if not host:
        return None
    if name:
        value = get_secret(endpoint_secret_name(host, name))
        if value:
            return value
    value = os.environ.get(endpoint_env_var(host))
    if value:
        return value
    return get_secret(endpoint_secret_name(host))


def store_endpoint_key(host: str, value: str, name: str | None = None) -> None:
    store_secret(endpoint_secret_name(host, name), value)


def delete_endpoint_key(host: str, name: str | None = None) -> None:
    delete_secret(endpoint_secret_name(host, name))


def move_endpoint_key(old_host: str, new_host: str, names: tuple = ()) -> None:
    """Follow keys to an endpoint's new URL.

    Editing a host would otherwise strand its key under the old address and
    silently leave the endpoint unauthenticated.  The bare per-URL slot and
    every account label named in ``names`` move; the labels have to be
    named because the OS keychain cannot be enumerated portably.
    """
    if not old_host or normalize_host(old_host) == normalize_host(new_host):
        return
    refs = [normalize_host(old_host)] + [f"{normalize_host(old_host)}@{n}" for n in names if n]
    for ref in refs:
        name = None
        if ref.startswith(f"{normalize_host(old_host)}@"):
            name = ref.split("@", 1)[1]
        value = get_secret(endpoint_secret_name(old_host, name))
        if value:
            if _try_store_secret(
                endpoint_secret_name(new_host, name),
                value,
                f"API key for {new_host}",
            ):
                delete_endpoint_key(old_host, name)


def legacy_key_for(host: str) -> tuple[str, str, str, bool]:
    """(keyring key, env var, provider label, key is mandatory) for ``host``.

    The rule that used to be spelled out in chat.py's key resolution and again
    in the wizard's sanity notes; both read it from here now.
    """
    host = host or ""
    for fragments, keyring_key, env_var, label, required in LEGACY_ENDPOINT_KEYS:
        if any(f in host for f in fragments):
            return keyring_key, env_var, label, required
    return LEGACY_ENDPOINT_KEYS[-1][1:]


def endpoint_key_label(host: str, in_config: bool = False, extra_keys: tuple = ()) -> str:
    """One cell's account of what authenticates ``host``.

    Names the legacy secret rather than saying "fallback", because that case
    is the one a user cannot guess: the endpoint has no key of its own and is
    running on something they set up for a different server.
    """
    if in_config:
        return "in config"
    source = endpoint_key_source(host, extra_keys)
    if source is None:
        return "none"
    return "set" if source == "endpoint" else source


def endpoint_key_source(host: str, extra_keys: tuple = (), name: str | None = None) -> str | None:
    """Where ``host`` gets its key from: 'endpoint', a legacy secret's name,
    or None when nothing authenticates it.

    ``extra_keys`` names secrets that apply to this endpoint by position
    rather than by URL. A labeled endpoint checks its own ``host@label``
    slot first; a hit there is still the 'endpoint' source.
    """
    if get_endpoint_key(host, name):
        return "endpoint"
    keyring_key, env_var, _, _ = legacy_key_for(host)
    for key in (keyring_key,) + tuple(extra_keys):
        if get_secret(key):
            return key
    return env_var if os.environ.get(env_var) else None


def resolve_credential(cli_value: str | None, env_var: str | None, keyring_key: str) -> str | None:
    """Resolve a credential: CLI arg > env var > keyring > None."""
    if cli_value:
        return cli_value
    if env_var:
        val = os.environ.get(env_var)
        if val:
            return val
    return get_secret(keyring_key)


# ── Provider-specific sanity checks ─────────────────────────────────


def _endpoint_list(config: dict) -> list[dict]:
    """Return ``serving.endpoints`` normalized to dicts, or [] if unset.

    Bare URL strings are a documented shorthand for ``{host: <url>}``.
    """
    raw = _get_nested(config, "serving.endpoints")
    if not isinstance(raw, list):
        return []
    out = []
    for entry in raw:
        if isinstance(entry, str):
            entry = {"host": entry}
        if isinstance(entry, dict) and entry.get("host"):
            out.append(entry)
    return out


def _entry_priority(entry: dict) -> int:
    """An endpoint entry's priority, defaulting to 0 when unset or invalid."""
    try:
        return int(entry.get("priority", 0))
    except (TypeError, ValueError):
        return 0


def _entries_from_host(config: dict) -> list[dict]:
    """Read the plain serving.host setting as a one-entry endpoint list.

    Lets the editor present one list regardless of which shape the config is
    currently written in.
    """
    entries = []
    host = str(_get_nested(config, "serving.host") or "").strip()
    if not host:
        return entries
    entry = {"host": host}
    model = _get_nested(config, "serving.model")
    if model:
        entry["model"] = model
    key = _get_nested(config, "serving.host_key")
    if key and key != "EMPTY":
        entry["host_key"] = key
    entries.append(entry)
    return entries


def _write_endpoints(config: dict, entries: list[dict]) -> None:
    """Persist the endpoints in the simplest shape that can express them.

    One endpoint stays in the plain serving.host form the runtime reads
    directly; two or more go to the serving.endpoints list. Whichever shape
    is written, the other is cleared, so exactly one of them is ever live
    and the running agent can't read a stale host. A key written by hand
    into the YAML is carried across under the current spelling; the
    wizard's own keys live in the keychain and appear here as nothing.
    """
    serving = config.setdefault("serving", {})
    if len(entries) == 1 and _entry_priority(entries[0]) == 0 and not entries[0].get("name"):
        serving.pop("endpoints", None)
        serving["host"] = entries[0]["host"]
        serving["model"] = entries[0].get("model") or ""
        literal = entries[0].get("api_key") or entries[0].get("host_key")
        if literal:
            serving["host_key"] = literal
        else:
            serving.pop("host_key", None)
        return
    serving["endpoints"] = [
        {
            k: v
            for k, v in (
                ("name", e.get("name")),
                ("host", e["host"]),
                ("model", e.get("model")),
                ("api_key", e.get("api_key") or e.get("host_key")),
                ("priority", _entry_priority(e)),
            )
            if v not in (None, "")
        }
        for e in entries
    ]
    for k in ("host", "model", "host_key", "host2", "model2", "host2_key"):
        serving.pop(k, None)


def _configured_endpoints(config: dict) -> list[tuple]:
    """Enumerate configured endpoints as (host_label, model_label, host,
    model, key_names) tuples.

    Covers both config shapes: a ``serving.endpoints`` list, or the plain
    ``serving.host`` setting. The labels name the setting in the form the
    user wrote it, so notes point at something they can edit.
    """
    entries = _endpoint_list(config)
    if entries:
        # Label by the entry's name (or host) rather than a list index — it
        # survives reordering and is what the user recognizes. Two models on
        # one host share a URL, so the model is named alongside it.
        return [
            (
                f"endpoint '{entry_label(e)}'",
                "its 'model' key",
                str(e["host"]),
                e.get("model"),
                ("api_key" in e or "host_key" in e),
                (),
            )
            for e in entries
        ]
    found = []
    for host_path, model_path, key_path, extra_keys in (
        ("serving.host", "serving.model", "serving.host_key", ()),
    ):
        host = str(_get_nested(config, host_path) or "")
        if host:
            found.append(
                (
                    host_path,
                    model_path,
                    host,
                    _get_nested(config, model_path),
                    bool(_get_nested(config, key_path)),
                    extra_keys,
                )
            )
    return found


def _provider_notes(config: dict) -> list[str]:
    """Check host/model/key combinations and return human-readable notes.

    Ollama cloud and OpenRouter endpoints need an API key. OpenRouter also
    needs an explicit model name (auto-detection would pick an arbitrary
    entry from its huge model list); for Ollama cloud an explicit model is
    recommended since auto-detection takes the first available model.

    A key counts wherever it comes from — the endpoint's own, one written into
    the YAML, or a legacy provider secret — so the note fires when a request
    would actually fail, not when one particular place is empty.
    """
    notes = []
    for host_path, model_path, host, model, in_config, extra_keys in _configured_endpoints(config):
        _, env_var, label, required = legacy_key_for(host)
        if not required:
            continue
        if not in_config and not endpoint_key_source(host, extra_keys):
            notes.append(
                f"Note: {host_path} is a{'n' if label[0] in 'AEIOU' else ''} "
                f"{label} endpoint but no API key is set (rerun "
                f"'onit setup' or export {env_var})."
            )
        if not model:
            if label in ("OpenRouter", "OpenAI"):
                _example = "google/gemini-2.5-pro" if label == "OpenRouter" else "gpt-4o"
                notes.append(
                    f"Note: {label} requires an explicit model name — set "
                    f"{model_path} (e.g. {_example})."
                )
            else:
                notes.append(
                    f"Note: {model_path} is not set — the first model available at "
                    f"{host} will be used. Set it to choose (e.g. glm-5.3:cloud)."
                )
    return notes


# ── Endpoint editor ─────────────────────────────────────────────────


def known_endpoints(config: dict) -> list[dict]:
    """Every endpoint this machine knows about, configured or not.

    The union of three things: the endpoints in the config (both shapes),
    the built-in presets, and every host that has an API key stored for it
    — the last one is what makes a key set up weeks ago, on a machine whose
    config was since rewritten, still visible instead of silently orphaned.

    Each entry: ``host`` (normalized), ``model``, ``key`` (where the key
    comes from, or None), ``configured`` (in the config), ``preset`` (its
    preset name, or None).  Configured rows come first, in preference
    order; the rest in the order they were found.
    """
    out: dict[str, dict] = {}

    def _add(host: str, model: str | None, configured: bool, preset: str | None = None) -> None:
        host = normalize_host(host)
        if not host:
            return
        ep = out.setdefault(
            host,
            {"host": host, "model": model or "", "key": None, "configured": False, "preset": None},
        )
        if configured:
            ep["configured"] = True
            if model:
                ep["model"] = model
        if preset and not ep["preset"]:
            ep["preset"] = preset

    for entry in _endpoint_list(config) or _entries_from_host(config):
        _add(entry.get("host", ""), entry.get("model"), True)
    for name, url in ENDPOINT_PRESETS:
        _add(url, "", False, name)
    for name in _file_secrets_names():
        if name.startswith(_ENDPOINT_SECRET_PREFIX):
            _add(name[len(_ENDPOINT_SECRET_PREFIX) :], "", False)

    for ep in out.values():
        ep["key"] = endpoint_key_source(ep["host"])
    configured = [e for e in out.values() if e["configured"]]
    rest = [e for e in out.values() if not e["configured"]]
    return configured + rest


def _file_secrets_names() -> list[str]:
    """The secret names in the 0600 fallback file — [] when it is not in use.

    Returns [] when the file is absent, or when it carries no consent marker
    and the env var is unset. A file someone agreed to (marker written by an
    explicit yes) is listed even if a keychain has since become usable: those
    are the secrets the tool is actually reading, so hiding them from the
    table that exists to show where keys come from is how a working key comes
    to look missing.
    """
    if not _file_secrets_readable():
        return []
    try:
        if os.path.isfile(_SECRETS_PATH):
            with open(_SECRETS_PATH, "r") as f:
                data = yaml.safe_load(f) or {}
            if not isinstance(data, dict):
                return []
            # The consent marker is bookkeeping, not a secret.
            return [k for k in data if k != _FILE_SECRETS_MARKER]
    except Exception:
        pass
    return []


_ENDPOINT_HELP = "  Commands: [a]dd  [e]dit N  [d]elete N  [p]riority N  [Enter] done"


def _print_endpoint_table(entries: list[dict], indent: str = "  ") -> None:
    """Print the endpoints in preference order, each with a stable row number.

    Rows are listed best-first so the routing order is visible at a glance,
    but the number identifies the endpoint itself and never moves — otherwise
    changing one row's priority would silently renumber the others out from
    under the next command.
    """
    if not entries:
        print(f"{indent}No endpoints configured yet.")
        return
    order = sorted(range(len(entries)), key=lambda i: _entry_priority(entries[i]))
    models = [e.get("model") or "auto-detect" for e in entries]
    keys = [entry_key_label(e) for e in entries]
    width = max(len("HOST"), max(len(e.get("host", "")) for e in entries))
    mw = max(len("MODEL"), max(len(m) for m in models))
    kw = max(len("KEY"), max(len(k) for k in keys))
    print(f"{indent}{'#':>2}  {'PRIO':<4}  {'HOST':<{width}}  {'MODEL':<{mw}}  {'KEY':<{kw}}  NAME")
    for i in order:
        e = entries[i]
        print(
            f"{indent}{i + 1:>2}  {_entry_priority(e):<4}  "
            f"{e.get('host', ''):<{width}}  "
            f"{models[i]:<{mw}}  {keys[i]:<{kw}}  "
            f"{e.get('name') or ''}"
        )
    if len(entries) > 1 and all(_entry_priority(e) == 0 for e in entries):
        print(
            f"{indent}All endpoints share one tier — requests are spread "
            f"across them. Use 'p N' to rank one ahead."
        )
        if any(is_ollama_host(e.get("host", "")) for e in entries) and any(
            not is_ollama_host(e.get("host", "")) for e in entries
        ):
            # The line above is not true for the Ollama rows while this rule
            # is on, and saying nothing is how a configured endpoint ends up
            # serving nothing.
            print(
                f"{indent}Ollama endpoints are fallback-only while a non-Ollama endpoint is healthy"
            )
            print(
                f"{indent}(set serving.ollama_fallback_only: false, or give "
                f"one a priority, to change that)."
            )


def entry_key_label(entry: dict) -> str:
    """How a config entry's endpoint is authenticated, for the table."""
    name = entry.get("name")
    if name and get_endpoint_key(entry.get("host", ""), name):
        return "set (account)"
    return endpoint_key_label(
        entry.get("host", ""), in_config=bool(entry.get("api_key") or entry.get("host_key"))
    )


def _print_known_endpoints(config: dict, indent: str = "    ") -> None:
    """The endpoints not in the config: presets and stored-key hosts.

    The config table above shows what will serve; this shows what *could* —
    a preset one number away at the prompt, or a host whose key is stored
    but whose entry fell out of the config.  Nothing is printed when there
    is nothing beyond the config, so a fully configured machine sees no
    extra section.
    """
    rows = [ep for ep in known_endpoints(config) if not ep["configured"]]
    if not rows:
        return
    print(f"{indent}Known but not configured (a number at the endpoint prompt adds a preset):")
    for ep in rows:
        label = ep["preset"] or ("stored key" if ep["key"] else "")
        key = f"key: {ep['key']}" if ep["key"] else "no key"
        print(f"{indent}  {ep['host']:<38} {key:<24} {label}")


def rename_endpoint_account(host: str, old_name: str | None, new_name: str | None) -> None:
    """Follow an endpoint's labeled key when its account label changes.

    Renaming an entry would otherwise strand its key under the old label,
    leaving the endpoint to fall back to the shared key and authenticate as
    the wrong account. A rename onto an occupied slot does not overwrite
    that slot's key: the old label's key is kept where it was instead.
    """
    old_name, new_name = (str(n or "").strip() for n in (old_name, new_name))
    if old_name == new_name or not old_name:
        return
    value = get_endpoint_key(host, old_name)
    if (
        value
        and not get_endpoint_key(host, new_name) == value
        and not get_endpoint_key(host, new_name)
    ):
        # A rename onto an occupied slot keeps that slot's key and drops the
        # old label's, so the old key is deleted whether or not the move
        # stored -- the rename itself must not leave a stranded secret.
        if _try_store_secret(
            endpoint_secret_name(host, new_name),
            value,
            f"API key for {host} (account '{new_name}')",
        ):
            delete_endpoint_key(host, old_name)
        else:
            delete_endpoint_key(host, old_name)
    else:
        # No move happened (same key, or the target slot is occupied by a
        # different one): the old label's key is dropped so the rename does
        # not strand it.
        delete_endpoint_key(host, old_name)


def _prompt_endpoint_key(host: str, previous_host: str | None, name: str | None = None) -> None:
    """Ask for one endpoint's API key and store it in the keychain.

    The key never goes into config.yaml — that file is world-readable on a
    shared host, and is the one thing here that gets copied around and pasted
    into issues.

    Ollama cloud takes a per-endpoint key like any other provider: two cloud
    endpoints are often two accounts, and routing both to the one shared
    secret is what made adding a second endpoint overwrite the first
    account's key. An endpoint left without its own key falls back to the
    shared ``ollama_api_key`` (which web search also reads), so a single-
    account install keeps working with the key entered once.

    A labeled endpoint (one carrying a ``name``, i.e. a distinct account on
    a host+model another entry already holds) stores its key under
    ``host@label``, so the second account never overwrites the first.
    """
    move_endpoint_key(previous_host or "", host)
    existing = get_endpoint_key(host, name)
    env_note = ""
    if existing:
        hint = "••••" + existing[-4:]
    else:
        source = endpoint_key_source(host)
        if is_ollama_host(host) and not is_ollama_cloud_host(host):
            # Local Ollama takes no key: the legacy catch-all would name
            # vllm_api_key, which reads like a key is required when none is.
            hint = "not needed for local Ollama"
        else:
            hint = f"unset, falling back to {source}" if source else "not set"
        # An exported env var can be the fallback answering requests while
        # nothing is stored — deleting an unstored key would silently do
        # nothing, so say where the key actually lives.
        legacy_env = _SECRET_ENV_MAP.get(OLLAMA_SECRET_KEY, "")
        if source and os.environ.get(legacy_env):
            env_note = (
                f"  Note: ${legacy_env} is exported in this shell and takes"
                " precedence over the stored key."
            )
        # Same story for the 0600 file fallback: a key sitting in
        # ~/.onit/secrets.yaml is answering requests even though the hint
        # above says "not set", and the store failure below may be the only
        # thing hiding it. get_secret only reads the file with the opt-in
        # on, so name the opt-in too -- that re-run is what makes the
        # stored key visible to setup.
        elif source != "endpoint" and _file_get_secret(source):
            env_note = (
                f"  Note: this endpoint is already authenticating with the"
                f" '{source}' secret in {_SECRETS_PATH}; re-run setup with"
                f" {_FILE_SECRETS_ENV}=1 to have setup read it too."
            )
    if name:
        hint += f"  (account '{name}')"
    value = _read_secret(f"    API key [{hint}]: ", endpoint_secret_name(host, name)).strip()
    if env_note:
        # Say where the key actually lives before asking, not only after a
        # '-' delete: on a keyring-less box the store below fails, and this
        # note is the only thing telling the person a working key already
        # exists somewhere they can point setup at.
        print(env_note)
    if value == "-":
        delete_endpoint_key(host, name)
    elif value:
        if _try_store_secret(endpoint_secret_name(host, name), value, f"API key for {host}"):
            # An Ollama cloud endpoint's key is the same credential web search
            # reads, so record that it was entered here: the Integrations
            # section may then show it rather than ask for it a second time.
            if is_ollama_cloud_host(host):
                global _OLLAMA_KEY_ENTERED_THIS_RUN
                _OLLAMA_KEY_ENTERED_THIS_RUN = True


_OLLAMA_CLOUD_HOSTS = ("https://api.ollama.com", "https://ollama.com", "https://ollama.ai")


def migrate_ollama_key() -> None:
    """Move an Ollama key stored under an endpoint's URL to its shared home.

    Installs from before the shared key stored it as ``endpoint_key:<url>``;
    the web search reader never looks there, so model access worked while
    search quietly stayed off. Promotion is one-way and idempotent.
    """
    if get_secret(OLLAMA_SECRET_KEY):
        return
    for host in _OLLAMA_CLOUD_HOSTS:
        value = get_secret(endpoint_secret_name(host))
        if value:
            if _try_store_secret(OLLAMA_SECRET_KEY, value, "Ollama API key"):
                delete_endpoint_key(host)
            return
    for name in _file_secrets_names():
        if not name.startswith(_ENDPOINT_SECRET_PREFIX) or "ollama" not in name:
            continue
        host = name[len(_ENDPOINT_SECRET_PREFIX) :]
        value = get_secret(endpoint_secret_name(host))
        if value:
            if _try_store_secret(OLLAMA_SECRET_KEY, value, "Ollama API key"):
                delete_endpoint_key(host)
            return


def _prompt_extra_ollama_keys() -> None:
    """Ask for additional Ollama keys, when two or more accounts are in use.

    Each key is one slot (``ollama_api_key_2``, ``_3``, ...) tried in order
    when the previous one is rate-limited or refused. An empty answer ends
    the list; '-' clears that slot and the ones after it.
    """
    slot = 2
    while get_secret(f"{OLLAMA_EXTRA_SECRET_PREFIX}{slot - 1}") and slot <= OLLAMA_MAX_KEYS:
        key = f"{OLLAMA_EXTRA_SECRET_PREFIX}{slot}"
        existing = get_secret(key)
        if existing:
            hint = "••••" + existing[-4:] + " — Enter keep, '-' delete"
        else:
            hint = "Enter to finish"
        value = _read_secret(
            f"    Additional Ollama API key {slot - 1} (optional, another account) [{hint}]: ",
            key,
        ).strip()
        if not value:
            break
        if value == "-":
            delete_secret(key)
            # Slots are dense: one removed, everything after it moves up.
            for n in range(slot + 1, OLLAMA_MAX_KEYS + 1):
                nxt = get_secret(f"{OLLAMA_EXTRA_SECRET_PREFIX}{n}")
                if nxt:
                    if _try_store_secret(
                        f"{OLLAMA_EXTRA_SECRET_PREFIX}{n - 1}",
                        nxt,
                        f"Ollama API key slot {n - 1}",
                    ):
                        delete_secret(f"{OLLAMA_EXTRA_SECRET_PREFIX}{n}")
            break
        if _try_store_secret(key, value, f"Ollama API key slot {slot - 1}"):
            slot += 1


def _resolve_host_input(text: str, default: str) -> str | None:
    """A host prompt's answer: a preset number, a URL, or the default.

    Presets are numbered, so "1" adds the local Ollama without typing the
    URL; a URL is taken as written; an empty answer keeps the default.
    Returns None when nothing usable was given.
    """
    text = (text or "").strip()
    if text.isdigit():
        index = int(text) - 1
        if 0 <= index < len(ENDPOINT_PRESETS):
            return ENDPOINT_PRESETS[index][1]
        print(f"    Presets are 1-{len(ENDPOINT_PRESETS)} — that number names none of them.")
        return None
    return text or default or None


def _prompt_entry(entry: dict | None, is_first: bool) -> dict | None:
    """Collect one endpoint's fields, pre-filled when editing.

    Returns None if no host was given, which cancels an add.
    """
    entry = dict(entry or {})
    previous_host = entry.get("host")
    host_default = entry.get("host") or (DEFAULT_HOST if is_first else "")
    preset_hint = (
        ", or a number: "
        + "  ".join(f"{i}={name}" for i, (name, _) in enumerate(ENDPOINT_PRESETS, 1))
        if not entry.get("host")
        else ""
    )
    host = input(f"    Endpoint URL [{host_default or 'required'}{preset_hint}]: ").strip()
    host = _resolve_host_input(host, host_default)
    if not host:
        print("    No URL given — nothing added.")
        return None
    entry["host"] = host
    _prompt_endpoint_key(host, previous_host, entry.get("name"))

    current = entry.get("model")
    model_prompt = (
        f"    Model name [blank = let the endpoint decide, '-' clears a set model"
        + (f", currently {current}" if current else "")
        + "]: "
    )
    model = input(model_prompt).strip()
    if model in ("-", "auto-detect"):
        entry.pop("model", None)
    elif model:
        entry["model"] = model

    name = input("    Name [optional]: ").strip()
    if name == "-":
        entry.pop("name", None)
    elif name:
        if entry.get("name") and entry["name"] != name:
            # The account label changed: follow its stored key to the new
            # label, so editing a name does not strand the key under the
            # old one.
            rename_endpoint_account(host, entry["name"], name)
        entry["name"] = name

    entry["priority"] = _prompt_priority(entry)
    return entry


def _prompt_priority(entry: dict) -> int:
    """Ask for an endpoint's rank, keeping the current value on blank input."""
    current = _entry_priority(entry)
    raw = input(
        f"    Priority — lower is preferred, equal numbers load-balance [{current}]: "
    ).strip()
    if not raw:
        return current
    try:
        return int(raw)
    except ValueError:
        print(f"    '{raw}' is not a whole number — keeping {current}.")
        return current


def _resolve_index(arg: str, entries: list[dict]) -> int | None:
    """Map a table row number back to an index in entries."""
    try:
        row = int(arg)
    except (TypeError, ValueError):
        print(f"  {arg or '(nothing)'!r} is not a row number — try e.g. 'p 2'.")
        return None
    if not 1 <= row <= len(entries):
        print(f"  No row {row} — pick 1..{len(entries)}.")
        return None
    return row - 1


def _edit_endpoints(config: dict) -> None:
    """Interactively edit the model endpoints, then write them into config.

    Presents one list whether the config currently uses ``serving.endpoints``
    or the plain ``serving.host`` setting, and always saves the list shape.
    """
    entries = _endpoint_list(config) or _entries_from_host(config)
    if not entries:
        print("  No endpoint configured yet — let's add the first one.")
        first = _prompt_entry(None, is_first=True)
        if first:
            entries.append(first)

    while True:
        print()
        _print_endpoint_table(entries)
        print(_ENDPOINT_HELP)
        parts = input("  endpoints> ").strip().split()
        if not parts:
            break
        cmd, arg = parts[0].lower(), (parts[1] if len(parts) > 1 else "")

        if cmd in ("a", "add"):
            new = _prompt_entry(None, is_first=not entries)
            if not new:
                continue
            # Same URL *and* same model is a repeat — unless the new entry
            # carries a label: two labeled accounts on one host and model
            # are two endpoints, each with its own API key. That is how a
            # second Ollama account is added, and without it the second
            # key overwrites the first.
            if any(entry_identity(e) == entry_identity(new) for e in entries):
                if not new.get("name"):
                    # Unlabeled duplicate: offer a label so this can become
                    # a second account instead of a refused command. The
                    # first account on a host is itself unlabeled, so the
                    # offer must not depend on what is already configured.
                    print(f"  {entry_label(new)} is already configured.")
                    label = input(
                        "  To add a second account on it, give this entry a"
                        " label (name), or press Enter to skip: "
                    ).strip()
                    if not label:
                        continue
                    new["name"] = label
                    if any(entry_identity(e) == entry_identity(new) for e in entries):
                        print(
                            f"  A label must be unique on one host and model — '{label}' is taken."
                        )
                        continue
                    # The key entered a moment ago was stored before the
                    # label existed, so it sits in the plain host slot —
                    # the first account's. Ask for this account's own key
                    # under its label; a blank answer leaves the fallback
                    # (the plain slot) in place.
                    _prompt_endpoint_key(new["host"], None, label)
                else:
                    print(f"  {entry_label(new)} is already configured.")
                    continue
            entries.append(new)
        elif cmd in ("e", "edit"):
            idx = _resolve_index(arg, entries)
            if idx is not None:
                updated = _prompt_entry(entries[idx], is_first=False)
                if updated:
                    entries[idx] = updated
        elif cmd in ("d", "delete", "rm"):
            idx = _resolve_index(arg, entries)
            if idx is None:
                continue
            print(f"  Removed {entry_label(entries.pop(idx))}")
        elif cmd in ("p", "priority"):
            idx = _resolve_index(arg, entries)
            if idx is not None:
                entries[idx]["priority"] = _prompt_priority(entries[idx])
        else:
            print(f"  Unknown command {parts[0]!r}.")

    if entries:
        _write_endpoints(config, entries)
        return
    # Every endpoint was deleted.  Say so in the file rather than leaving the
    # last one behind: a delete the wizard reported has to be one it saved.
    serving = config.get("serving")
    if isinstance(serving, dict):
        for k in ("endpoints", "host", "model", "host_key"):
            serving.pop(k, None)
    print(
        "  No endpoints configured — 'onit' will need --host or ONIT_HOST until you add one here."
    )


# ── Show current configuration ──────────────────────────────────────


def _print_settings(config: dict, settings: list[tuple]) -> None:
    """Print each setting's effective value, falling back to its default."""
    for dotpath, label, default in settings:
        current = _get_nested(config, dotpath)
        if current in (None, ""):
            current = default if default != "" else "not set"
        print(f"  {label:.<40s} {current}")


def secret_status(key: str, env_var: str | None) -> str:
    """One line describing a secret: masked value and where it came from.

    Shared with the in-session ``\\setup`` command so the wizard and the chat
    UI never disagree about whether a key is set — the question a user asks
    precisely when a request has just failed for want of one.
    """
    source = None
    value = None

    # Check keyring
    kr_val = get_secret(key)
    if kr_val:
        value = kr_val
        source = "keychain"

    # Check env var (takes precedence for display)
    if env_var:
        env_val = os.environ.get(env_var)
        if env_val:
            value = env_val
            source = "env var"

    if not value:
        return "not set"
    return f"••••{value[-4:]} ({source})"


def _effective_data_path(config: dict | None = None) -> str:
    """The data path the agent will actually use, resolved like cli.py does.

    A configured value wins, expanded of its leading ``~``; unset falls back
    to the same default the CLI applies (``~/sandbox``). The resolved absolute
    form is what is shown, so what --display prints is what the runtime opens.
    """
    configured = (_get_nested(config or {}, "data_path") or "").strip()
    raw = configured or DEFAULT_DATA_PATH
    return str(Path(os.path.expanduser(raw)).resolve())


def _print_secrets(secrets: list[tuple]) -> None:
    """Print each secret masked, annotated with where it was found."""
    for key, label, env_var in secrets:
        print(f"  {label:.<40s} {secret_status(key, env_var)}")


def _print_secret_stores() -> None:
    """One line saying where secrets are read from and written to.

    ``--show`` printed a column of "not set" with no hint that a key could be
    sitting in a file the tool was not reading, which is what made a stored
    key look lost. The two stores are named separately because they can
    differ: a keychain that became usable takes new secrets while the file
    keeps serving the ones already in it.
    """
    if _keyring_usable():
        where = f"OS keychain (service '{SERVICE_NAME}')"
    elif _file_secrets_readable():
        where = f"{_SECRETS_PATH} (mode 0600, plaintext)"
    else:
        where = "nowhere yet -- 'onit setup --doctor' says why"
    print(f"\n  Secrets are stored in {where}")
    if _file_secrets_readable() and _keyring_usable():
        print(f"  Secrets already in {_SECRETS_PATH} are still read from there.")


def show_config():
    """Print current configuration with masked secrets."""
    config = _load_config()

    print("\n  OnIt Configuration")
    print("  " + "─" * 50)
    _print_secret_stores()

    print("\n  Model serving")
    entries = _endpoint_list(config) or _entries_from_host(config)
    _print_endpoint_table(entries, indent="    ")
    print()
    _print_known_endpoints(config)
    _print_settings(config, SERVING_SETTINGS)
    # Only shown once one is actually holding something up: on a fresh install
    # every endpoint carries its own key and this section is noise.
    legacy = [entry for entry in LEGACY_SERVING_SECRETS if get_secret(entry[0])]
    if legacy:
        print("\n  Legacy fallback keys — used only by an endpoint that has none of its own")
        _print_secrets(legacy)

    print("\n  Preferences")
    _print_settings(config, GENERAL_SETTINGS)
    # The data path is where the runtime lands when it is unset (cli.py falls
    # back to ~/sandbox), and that effective value is what --show should name
    # rather than a bare "not set" — it is the answer to "where do my files go".
    effective = _effective_data_path(config)
    configured = _get_nested(config, "data_path")
    if not configured:
        print(f"  {'Data path (default in effect)':.<40s} {effective}")

    print("\n  Integrations")
    _print_secrets(INTEGRATION_SECRETS)
    # Additional Ollama keys, one line each, same masking as the primary.
    for n in range(2, OLLAMA_MAX_KEYS + 1):
        key = f"{OLLAMA_EXTRA_SECRET_PREFIX}{n}"
        value = get_secret(key)
        if value:
            print(
                f"  {'Additional Ollama API key ' + str(n - 1):.<40s} ••••{value[-4:]} (keychain)"
            )
    if any(
        is_ollama_cloud_host(e.get("host", ""))
        for e in _endpoint_list(config) or _entries_from_host(config)
    ):
        print("  The Ollama key above is shared by web search and Ollama cloud endpoints.")

    print()
    for note in _provider_notes(config):
        print(f"  {note}")


# ── Interactive setup wizard ────────────────────────────────────────


def _prompt_settings(config: dict, settings: list[tuple]) -> None:
    """Prompt for each setting, writing answers into config."""
    for dotpath, label, default in settings:
        current = _get_nested(config, dotpath)
        display = current if current not in (None, "") else (default or "not set")
        value = input(f"  {label} [{display}]: ").strip()
        if value == "-":
            # Clear optional settings; reset required ones to their default
            _set_nested(config, dotpath, "" if default == "" else default)
        elif value:
            # Convert numeric strings to int where appropriate
            if dotpath in ("web_port", "timeout"):
                try:
                    value = int(value)
                except ValueError:
                    pass
            _set_nested(config, dotpath, value)
        elif current is None:
            _set_nested(config, dotpath, default)


def _prompt_secrets(secrets: list, skip: set = ()) -> None:
    """Prompt for each secret, storing or clearing it in the keychain.

    ``skip`` names secrets already handled earlier in the run — the Ollama
    key when an Ollama cloud endpoint is configured, which the endpoint
    editor asks for. Skipped secrets are shown with their status instead of
    prompted, so one credential is asked for at most once per run and both
    of its readers see the same value.
    """
    for key, label, env_var in secrets:
        # Where the effective value comes from decides the hint and what
        # '-' can actually do. get_secret() prefers the env var, so a stored
        # keychain entry can sit underneath an exported one; deleting the
        # keychain copy then looks like a no-op because the env var keeps
        # answering. Naming the source is what makes '-' honest.
        env_value = os.environ.get(env_var) if env_var else None
        existing = get_secret(key)
        from_env = bool(env_value) and existing == env_value
        if key in skip:
            status = f"••••{existing[-4:]} (shared with model access)" if existing else "not set"
            print(f"  {label:.<52s} {status}")
            continue
        if existing:
            if from_env:
                hint = f"••••{existing[-4:]} (from ${env_var}) — Enter keep, '-' deletes the stored copy"
            else:
                hint = f"••••{existing[-4:]} — Enter keep, '-' delete"
        elif env_value:
            hint = f"set via ${env_var} (nothing stored)"
        else:
            hint = "not set"

        value = _read_secret(f"  {label} [{hint}]: ", key).strip()
        if value == "-":
            delete_secret(key)
            if from_env:
                print(
                    f"  Stored copy deleted — but ${env_var} is still exported in this"
                    " shell, so the key stays active until you unset it"
                    " (remove it from your shell profile, then open a new terminal)."
                )
        elif value:
            if not _try_store_secret(key, value, label):
                continue


def _ollama_skip_set(config: dict) -> set:
    """Secrets ``_prompt_secrets`` may show instead of asking for.

    The Ollama key qualifies only when the endpoint editor *just* stored it
    for an Ollama cloud endpoint in this run — the one case where asking
    again would be asking twice for a value the user typed a moment ago.

    A key that was already stored by an earlier run does not qualify. It is
    the case a user reruns setup to change: the shared key is what web
    search reads, and it is the fallback for an Ollama cloud endpoint that
    has no key of its own, so hiding it behind a status line left no way to
    replace it from the wizard. The endpoint editor cannot stand in for it
    either — it stores under the endpoint's URL, which is a different slot.
    """
    if not _OLLAMA_KEY_ENTERED_THIS_RUN:
        return set()
    entries = _endpoint_list(config) or _entries_from_host(config)
    if any(is_ollama_cloud_host(e.get("host", "")) for e in entries) and get_secret(
        OLLAMA_SECRET_KEY
    ):
        return {OLLAMA_SECRET_KEY}
    return set()


# Short names for deleting a secret from the command line, alongside the
# keyring keys themselves, which are accepted as written.
_SECRET_ALIASES = {
    "ollama": (
        "ollama_api_key",
        "ollama_api_key_2",
        "ollama_api_key_3",
        "ollama_api_key_4",
        "ollama_api_key_5",
    ),
    "tavily": ("tavily_api_key",),
    "weather": ("openweathermap_api_key",),
    "openweathermap": ("openweathermap_api_key",),
    "github": ("github_token",),
    "hf": ("huggingface_token",),
    "huggingface": ("huggingface_token",),
    "openrouter": ("host_key",),
    "openai": ("openai_api_key",),
    "vllm": ("vllm_api_key",),
    "google": ("web_google_client_id", "web_google_client_secret"),
}


def delete_named_secret(name: str) -> tuple:
    """Delete one stored secret: an alias, a keyring key, or an endpoint URL.

    Returns (deleted, message). Unknown names are reported, never guessed at
    — deleting the wrong credential is not recoverable from here.
    """
    key = name.strip()
    keys = _SECRET_ALIASES.get(key.lower())
    if keys is None:
        if key in {k for k, _, _ in SECRETS}:
            keys = (key,)
        elif "://" in key or key.startswith(_ENDPOINT_SECRET_PREFIX):
            host = (
                key[len(_ENDPOINT_SECRET_PREFIX) :]
                if key.startswith(_ENDPOINT_SECRET_PREFIX)
                else key
            )
            delete_endpoint_key(normalize_host(host))
            return True, f"deleted endpoint key for {normalize_host(host)}"
        else:
            known = ", ".join(sorted(set(_SECRET_ALIASES) | {k for k, _, _ in SECRETS}))
            return False, f"unknown secret {name!r} — known: {known}"
    outcomes = []
    for k in keys:
        if get_secret(k) is None:
            outcomes.append(f"{k} was not set")
        else:
            delete_secret(k)
            outcomes.append(f"deleted {k}")
    return True, "; ".join(outcomes)


def run_doctor() -> bool:
    """Print where secrets can be stored here and how to fix it. True if keychain.

    Written for the box that keeps failing: it answers "which of the three
    things is missing" in one command, without starting the wizard, typing a
    key, or changing anything.
    """
    print("\n  OnIt secret storage check")
    print("  " + "─" * 50)
    print(f"  Python            {sys.version.split()[0]} ({sys.executable})")
    print(f"  Platform          {sys.platform}")
    print(f"  keyring package   {'installed' if KEYRING_AVAILABLE else 'MISSING'}")
    if KEYRING_AVAILABLE:
        print(f"  keyring from      {_keyring_installed_where()}")
    print(f"  interpreter       {'virtualenv' if _interpreter_is_venv() else 'system'}")
    if KEYRING_AVAILABLE:
        backend = _keyring_backend()
        print(f"  keyring backend   {type(backend).__name__ if backend else 'none'}")
        if backend is not None:
            print(f"  backend module    {type(backend).__module__}")
    print(f"  D-Bus session     {os.environ.get('DBUS_SESSION_BUS_ADDRESS') or 'none'}")
    if _secretstorage_importable():
        print(f"  secretstorage     importable ({_secretstorage_version() or 'version unknown'})")
    else:
        print("  secretstorage     MISSING or incomplete")
    if _secret_service_present():
        # A daemon that answers but holds a locked collection is "running,
        # locked", not "not reachable" -- the row that matters is the probe's.
        try:
            import secretstorage as _ss

            _locked = not bool(
                [c for c in _ss.get_all_collections(_ss.dbus_init()) if not c.is_locked()]
            )
        except Exception:
            _locked = False
        print(f"  Secret Service    {'running, collection locked' if _locked else 'reachable'}")
    else:
        print("  Secret Service    not reachable")
    print(f"  pip usable        {_pip_install_usable()}")
    print(
        f"  secrets file      {_SECRETS_PATH} ({'present' if os.path.isfile(_SECRETS_PATH) else 'absent'})"
    )
    if os.path.isfile(_SECRETS_PATH):
        # Presence alone is not the question anyone asks: a file full of keys
        # that setup refuses to read looks exactly like an empty one, and that
        # is how a stored key came to be reported as gone.
        #
        # The count must come from the file itself, not from
        # ``_file_secrets_names()``: that function is gated on what setup
        # would *read*, so an unmarked file reports [] and the doctor then
        # has nothing to flag -- the exact case this row exists for. The
        # consent marker decides readability, not what the file contains.
        try:
            with open(_SECRETS_PATH, "r") as f:
                file_data = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError):
            file_data = {}
        file_names = (
            [k for k in file_data if k != _FILE_SECRETS_MARKER]
            if isinstance(file_data, dict)
            else []
        )
        names = _file_secrets_names()
        marker = "yes" if _file_secrets_marked() else "no"
        print(f"  secrets in file   {len(file_names)} (consent marker: {marker})")
        if file_names and not _file_secrets_readable():
            print(
                f"  file readable     NO -- set {_FILE_SECRETS_ENV}=1 to read "
                f"{_SECRETS_PATH} (it has no consent marker)"
            )
        elif names:
            print(f"  file readable     yes -- {len(names)} secret(s) read from the file")
    usable = _keyring_usable()
    if KEYRING_AVAILABLE:
        print(
            "  store + read back "
            f"{'OK' if usable else 'FAILED'}"
            + ("" if usable else f" -- {_KEYRING_PROBE_REASON or 'no backend'}")
        )
    print()

    if usable:
        print("  OK: a keychain backend can store secrets here.")
        print(f"  Secrets go to the OS keychain (service: '{SERVICE_NAME}').")
        return True

    print(f"  No usable keychain: {_keychain_diagnosis()}.")
    print()
    if _secret_service_reachable():
        print("  A Secret Service is reachable, so the fix is the Python side:")
        print(f"       {_keychain_install_command()}")
    elif os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        if _secret_service_present():
            # The daemon is up; the probe failed on its locked collection.
            # Printing "no Secret Service answered" here contradicts the
            # store + read back row three lines above -- the reported box
            # showed both, which reads as three problems where there is one.
            print("  A Secret Service is running, but its collection is locked.")
            print("  Unlock it and run setup inside the same session:")
            for line in _keyring_start_hint()[:-2]:
                print(line)
            print("  (the unlock is what matters here: --start alone leaves")
            print("  the collection locked, which reads as 'no keychain'.)")
        else:
            print("  A D-Bus session exists but no Secret Service answered on it.")
            if not _gnome_keyring_daemon_present():
                print("  The gnome-keyring-daemon binary is not on PATH, so the")
                print("  start command below will fail until it is installed:")
                print("       sudo apt install gnome-keyring libsecret-1-0")
            if not _secretstorage_importable():
                # "not reachable" and "binding missing" are the same row to a
                # reader, and the second one is what actually blocks the store.
                # Say which, and say it before the start command, so nobody starts
                # a daemon to fix a Python import.
                print("  The Python side is incomplete -- the Secret Service cannot")
                print("  be asked anything until this is installed in this interpreter:")
                print(f"       {_keychain_install_command()}")
                print("  (a partial secretstorage install looks importable and is")
                print("  not: the backend then fails with 'No module named keyrings')")
            print("  Then start the daemon in a session and re-check:")
            for line in _keyring_start_hint()[:-2]:
                print(line)
            print("  (that form is not the obvious one on purpose: --unlock alone")
            print("  leaves the daemon's environment unset and setup runs before")
            print("  the collection exists, which reads as 'no keychain'.)")
    else:
        print("  No D-Bus session in this shell -- typical over SSH or in a")
        print("  container. The daemon needs one, so start both and run setup")
        print("  inside them (the key then lands in the keychain):")
        print(f"       {_keychain_install_command()}")
        for line in _keyring_start_hint():
            print(line)
    print()
    print("  Full instructions:")
    print(_keychain_setup_hint())
    if _file_secrets_readable():
        print()
        print(f"  Meanwhile secrets are stored in {_SECRETS_PATH} (mode 0600).")
    return False


def _pip_install_usable() -> str:
    """Whether ``pip install`` can write to this interpreter, as a short word.

    Ubuntu 23.04+ marks the system Python externally managed (PEP 668), so
    ``pip install keyring secretstorage`` exits with
    ``error: externally-managed-environment`` and nothing is installed. The
    advice then has to be apt, which installs into the same interpreter that
    runs ``onit``. Reported by ``--doctor`` because that failure happens in a
    different shell from the one printing the hint.

    A virtualenv is never externally managed, whatever the base interpreter's
    stdlib says -- the marker lives beside the *system* stdlib, and a venv
    does not use it. Reading it through ``sysconfig`` from inside a venv
    reports the base install's marker, which is how a venv came to be told
    "use apt" while apt could not reach it.
    """
    if not sys.platform.startswith("linux"):
        return "yes"
    if _interpreter_is_venv():
        return "yes (virtualenv)"
    try:
        stdlib = sysconfig.get_path("stdlib") or ""
    except Exception:
        return "unknown"
    if os.path.exists(os.path.join(stdlib, "EXTERNALLY-MANAGED")):
        return "NO (externally managed -- use apt)"
    # Not externally managed: pip writes here freely, venv or not.
    return "yes"


def _keyring_installed_where() -> str:
    """Where the ``keyring`` package on sys.path came from, as a short label.

    A venv that has ``pip install keyring`` but no ``secretstorage`` reports
    "keyring installed, backend none" and looks identical to a system Python
    with the same gap -- yet the fix differs: apt installs into
    ``/usr/lib/python3/dist-packages``, which a venv does not read. Naming the
    location is what tells the two apart.
    """
    if not KEYRING_AVAILABLE:
        return "-"
    try:
        path = os.path.dirname(os.path.abspath(keyring.__file__))
    except Exception:
        return "unknown"
    if "dist-packages" in path and path.startswith("/usr/lib/python3"):
        return f"{path} (apt)"
    if "/site-packages" in path:
        return f"{path} (pip)"
    return path


def _interpreter_is_venv() -> bool:
    """True when this interpreter is a virtualenv, not the system Python."""
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def _keyring_start_command() -> str:
    """One line that starts a Secret Service and runs setup inside it.

    The obvious form -- ``echo -n "$KEYRING_PASSWORD" | gnome-keyring-daemon
    --unlock --components=secrets && onit setup`` -- does not work, and fails
    in a way that reads like a missing package. ``--unlock`` reads the
    password from stdin, but the daemon also *writes* its environment to
    stdout, and the ``&&`` only waits for the pipe to close, not for the
    daemon to have registered its collection. So setup starts while the
    collection is still being created and keyring finds no backend.

    ``--start`` prints ``GNOME_KEYRING_CONTROL=...``; ``eval`` puts that in
    this shell's environment, which is what lets the next command find the
    daemon at all. It is incompatible with ``--replace`` -- the daemon
    refuses the combination outright -- so ``--replace`` must not appear.

    Quoting: the hint wraps the command in single quotes, so the inner
    shell must keep ``$KEYRING_PASSWORD`` unquoted. Writing backslash-quote
    around it ships literal double quotes into the password; the daemon
    then treats that as a wrong password -- a locked collection that reads
    as 'no keychain'.
    """
    return (
        'eval "$(echo -n "$KEYRING_PASSWORD" | gnome-keyring-daemon'
        ' --start --unlock --components=secrets)" && onit setup'
    )


def _keyring_start_hint() -> list:
    """The start command plus the two lines that make it work, as text."""
    return [
        "       export KEYRING_PASSWORD='pick-a-password'",
        f"       dbus-run-session -- bash -c '{_keyring_start_command()}'",
        "     (KEYRING_PASSWORD becomes the keyring's unlock password; on a",
        "     throwaway box any value is fine.)",
    ]


def _keychain_install_command() -> str:
    """The one install line that works for *this* interpreter.

    On a venv, apt is the wrong tool: ``python3-keyring`` lands in
    ``/usr/lib/python3/dist-packages``, which a venv created without
    ``--system-site-packages`` never reads, so the person installs, re-runs,
    and sees the identical failure. A venv is also not externally managed, so
    pip works there -- and it is the only thing that works there.

    The daemon is the exception: ``gnome-keyring-daemon`` is a system binary
    that no Python package manager installs, so a venv still needs apt for it.
    """
    if _interpreter_is_venv():
        if _gnome_keyring_daemon_present():
            return "pip install secretstorage keyring"
        return (
            "sudo apt install gnome-keyring libsecret-1-0"
            "  # then: pip install secretstorage keyring"
        )
    return "sudo apt install gnome-keyring libsecret-1-0 python3-secretstorage python3-keyring"


def _gnome_keyring_daemon_present() -> bool:
    """True when the gnome-keyring daemon binary is on PATH."""
    return shutil.which("gnome-keyring-daemon") is not None


def _secretstorage_importable() -> bool:
    """True when the libsecret Python binding is installed.

    Importing the top-level module is not enough. ``secretstorage`` is a
    package: ``import secretstorage`` succeeds when only its ``__init__``
    resolves, and the backend then fails later on a submodule it needs. The
    reported box had ``secretstorage importable`` and ``Secret Service not
    reachable`` and a store that raised ``No module named 'keyrings'`` -- three
    rows that read as three problems and were one: a partial install. So the
    check imports what keyring's backend actually imports.
    """
    try:
        import secretstorage  # noqa: F401
        import secretstorage.exceptions  # noqa: F401
    except Exception:
        return False
    return True


def _secretstorage_version() -> str:
    """The installed binding's version, or '' when it is absent."""
    try:
        from importlib.metadata import version

        return version("secretstorage")
    except Exception:
        return ""


_PROBE_KEY = "onit:keychain-probe"


def _keychain_probe() -> tuple:
    """Store a throwaway secret and read it back. (ok, reason).

    Every cheaper check lies somewhere. ``keyring.get_keyring()`` returns None
    before discovery has run; the Secret Service backend constructs fine with
    no daemon listening and raises only on first use; ``secretstorage``
    imports without a D-Bus session. The only question that matters is whether
    a secret can go in and come back out, so this asks exactly that, then
    deletes the probe.

    The probe is written under its own service name, never ``SERVICE_NAME``,
    so a half-working keychain cannot leave a stray entry where a real
    credential is expected.
    """
    if not KEYRING_AVAILABLE:
        return False, "the 'keyring' package is not installed"
    try:
        import keyring
    except Exception as exc:  # pragma: no cover - import already checked
        return False, f"keyring does not import ({exc})"
    # The backend the module-level ``keyring`` functions use is the one
    # discovery picked, and discovery can pick a backend that cannot work here
    # -- the reported box had ``keyring.backends.SecretService`` selected while
    # ``secretstorage`` itself was broken, so every store raised from inside a
    # module that never imported. The probe therefore writes through a backend
    # it has just seen work, not through whatever discovery left lying around.
    backend = _keyring_backend()
    if backend is None:
        return False, "no keyring backend could be constructed here"
    try:
        backend.set_password(_PROBE_KEY, "probe", "x")
    except Exception as exc:
        return False, _describe_keyring_error(exc)
    try:
        got = backend.get_password(_PROBE_KEY, "probe")
    except Exception as exc:
        return False, _describe_keyring_error(exc)
    finally:
        try:
            backend.delete_password(_PROBE_KEY, "probe")
        except Exception:
            pass
    if got != "x":
        return False, "the keychain accepted a secret but did not return it"
    # A backend that answers is not proof the rest of the process agrees: the
    # wizard stores through the module-level functions, so the round trip has
    # to happen on that path too. Cheap -- the backend is already warm.
    try:
        keyring.set_password(_PROBE_KEY, "probe-module", "x")
        got = keyring.get_password(_PROBE_KEY, "probe-module")
        keyring.delete_password(_PROBE_KEY, "probe-module")
    except Exception as exc:
        return False, _describe_keyring_error(exc)
    if got != "x":
        return False, "the keychain accepted a secret but did not return it"
    return True, ""


def _describe_keyring_error(exc: Exception) -> str:
    """One line naming what the keychain refused to do, in plain words."""
    text = str(exc) or type(exc).__name__
    lowered = text.lower()
    if "no module named" in lowered:
        # ``No module named 'keyrings'`` is not a missing package the person
        # can install: nothing is called ``keyrings``. It is keyring's own
        # ``backends.SecretService`` module failing its guarded
        # ``import secretstorage`` and then being used anyway -- the backend
        # reports a name and a module while the binding it needs never loaded.
        # Naming the module that is actually absent is the whole fix.
        missing = text.split("No module named", 1)[1].strip().strip("'\"")
        if missing.startswith("keyrings"):
            return (
                "the Secret Service backend imported without its "
                "'secretstorage' binding, so the keychain cannot be reached "
                "(install it in this interpreter: "
                f"{_keychain_install_command()})"
            )
        return (
            f"the keychain backend needs the '{missing}' module, which is not "
            f"installed in this interpreter ({_keychain_install_command()})"
        )
    if "dbus" in lowered or "session bus" in lowered:
        return (
            "no D-Bus session for the Secret Service to answer on "
            "(start the daemon with dbus-run-session, see below)"
        )
    if "no such secret collection" in lowered or "collection" in lowered:
        return (
            "the Secret Service is running but has no unlocked collection "
            "(unlock it, or start the daemon with --unlock)"
        )
    if "prompt was dismissed" in lowered or "prompt" in lowered:
        return "the keychain unlock prompt was dismissed"
    return text


def run_setup(show_only: bool = False):
    """Run the interactive setup wizard."""
    if show_only:
        show_config()
        return

    if not _keyring_usable():
        diagnosis = _keychain_diagnosis()
        # The full install guide is for a box that is missing something. When
        # every package is present and only the daemon is not running, the
        # numbered list repeats three installs that are already done -- which
        # is how a person comes to run the same apt command a fourth time and
        # conclude the advice is broken. Name the one remaining step instead.
        short = _keychain_short_hint()
        if _file_secrets_readable():
            print(
                "Warning: no usable OS keychain.\n"
                f"  Why: {diagnosis}.\n"
                f"  Secrets are stored in plaintext in {_SECRETS_PATH} "
                "(mode 0600).\n"
                f"{short}",
                file=sys.stderr,
            )
        else:
            print(
                "Warning: no usable OS keychain.\n"
                f"  Why: {diagnosis}.\n"
                "  Each API key will be offered the plaintext file fallback "
                f"({_SECRETS_PATH}, mode 0600) before you type it -- answer y\n"
                "  to save it there, n to skip that key. To avoid the question "
                f"entirely, set {_FILE_SECRETS_ENV}=1.\n"
                f"{short}",
                file=sys.stderr,
            )

    print("\n  OnIt Setup")
    print("  " + "─" * 50)
    print("  Press Enter to keep the current value; type '-' to clear it.")

    # Per-run state: whether the endpoint editor stored the shared Ollama
    # key, which decides if Integrations asks for it or shows it.
    global _OLLAMA_KEY_ENTERED_THIS_RUN
    _OLLAMA_KEY_ENTERED_THIS_RUN = False

    config = _load_config()

    # ── Model serving ────────────────────────────────────────────
    # Endpoints, how requests are spread across them, and the keys that
    # authenticate them — everything about talking to a model, in one place.
    print("\n  Model serving")
    print("  " + "─" * 50)
    print(f"  Endpoint examples — {ENDPOINT_EXAMPLES}")
    print(
        "  Model examples — vLLM/local: auto-detect; "
        "Ollama cloud: glm-5.3:cloud; OpenRouter: google/gemini-2.5-pro; "
        "OpenAI: gpt-4o"
    )
    print("  Each endpoint takes its own API key; leave it blank where the server wants none.")
    _edit_endpoints(config)
    print()
    _prompt_settings(config, SERVING_SETTINGS)

    # ── Preferences ──────────────────────────────────────────────
    print("\n  Preferences")
    print("  " + "─" * 50)
    _prompt_settings(config, GENERAL_SETTINGS)

    # ── Integrations ─────────────────────────────────────────────
    print("\n  Integrations (optional — press Enter to skip)")
    print("  " + "─" * 50)
    _prompt_secrets(INTEGRATION_SECRETS, skip=_ollama_skip_set(config))

    _save_config(config)

    print()
    for note in _provider_notes(config):
        print(f"  {note}")
    print()
    print("  Setup complete!")
    print(f"  Config saved to {CONFIG_PATH}")
    if _keyring_usable():
        print(f"  Secrets stored in OS keychain (service: '{SERVICE_NAME}')")
    elif _file_secrets_allowed():
        print(f"  Warning: no OS keychain here. Secrets are in {_SECRETS_PATH}")
        print(f"  (mode 0600, plaintext). Why: {_keychain_diagnosis()}.")
        print("  For a real keychain, see:")
        print(_keychain_setup_hint())
    else:
        print("  Warning: no OS keychain here and no plaintext fallback opted in.")
        print(f"  Why: {_keychain_diagnosis()}.")
        print("  For a real keychain, see:")
        print(_keychain_setup_hint())
    print()
    print("  Run 'onit setup --show' to review your configuration.")
    print("  Run 'onit' to start chatting.\n")
