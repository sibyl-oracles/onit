"""
Credentials that must not sit at rest in onit's own files.

A leak into a saved chat is how this module exists: an API key the user pasted
into a task came back in the model's answer and landed, verbatim, in a session
JSONL and a trajectory record.  Both stores are read back by machinery and
shared across processes, so once a key is in one it is effectively everywhere.

:func:`redact` replaces anything that looks like a credential with a typed
placeholder.  It runs on everything onit persists about a conversation —
session lines, trajectory task/response fields, the session-index preview —
at the write site, so the plaintext never reaches disk.

False negatives are the failure mode that matters, and regexes cannot guarantee
coverage; the generic ``key=value`` pattern is the catch-all backstop.  False
positives cost a bracketed placeholder in a transcript, which is cheap.
"""

import re

__all__ = [
    "redact",
    "redact_deep",
    "contains_secret",
    "mask_secret_value",
    "mask_env_secrets",
    "mask_output",
]

# Env-var names whose values must never reach a transcript verbatim.  The
# value itself may be unguessable by any regex here (custom tokens, opaque
# passwords), so the defense is name-based: mask the exact string that was
# assigned to a secret-named variable, whatever its shape.
_SECRET_ENV_NAME = re.compile(
    r"(?i)(?:^|_)(api[_-]?key|token|secret|password|passwd|pwd|passwd|"
    r"access[_-]?key|private[_-]?key|auth|credential|bearer)"
)


def mask_secret_value(value: str) -> str:
    """Masked form of a secret value for display: prefix plus tail."""
    if not value:
        return ""
    tail = value[-4:] if len(value) > 8 else ""
    head = value[:3] if len(value) > 12 else ""
    return (head + "…" if head else "••••") + tail


def mask_env_secrets(text: str, env: dict) -> str:
    """Replace, in ``text``, the exact values of secret-named env vars.

    Complements :func:`redact`: redaction catches credential-shaped text it
    recognizes; this catches the unrecognizable, by name.  Only values of 8+
    characters are masked, and only when they appear in ``text`` — short or
    absent values are ignored so common words never corrupt output.
    """
    if not text:
        return text
    out = text
    for name, value in (env or {}).items():
        if not name or not _SECRET_ENV_NAME.search(name) or not isinstance(value, str):
            continue
        if len(value) < 8 or value not in out:
            continue
        out = out.replace(value, f"[MASKED:{name}]")
    return out


def mask_output(text: str, env: dict | None = None) -> str:
    """Full output screen: env-value masking first, then shape redaction."""
    out = mask_env_secrets(text, env or {})
    return redact(out)


# Each entry: (label, compiled pattern).  Order matters only for which label
# wins; every match is replaced regardless.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    # OpenRouter / OpenAI-style keys, including the project-scoped form.
    ("openai", re.compile(r"sk-or-v1-[A-Za-z0-9_-]{20,}")),
    ("openai", re.compile(r"sk-proj-[A-Za-z0-9_-]{20,}")),
    ("anthropic", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")),
    # Bare sk- keys are common across providers; long enough to be a key.
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{32,}")),
    ("github", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "aws_secret",
        re.compile(r"(?i)aws.{0,30}?['\"][0-9a-zA-Z/+]{40}['\"]"),
    ),
    ("google", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("gitlab", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("slack", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("huggingface", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    # Authorization headers, with or without the word Bearer.
    (
        "bearer",
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*"),
    ),
    # HTTP Basic credentials: the base64 blob after "Basic" is the password.
    (
        "basic_auth",
        re.compile(r"(?i)\bbasic\s+[A-Za-z0-9+/]{12,}={0,2}"),
    ),
    # PEM private keys, whole block.  The body is the secret; the header alone
    # is not, so the match has to span to the END line.
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    # Credentials embedded in a URL: scheme://user:password@host.  The user
    # part may be empty (redis://:password@host), which is a common spelling
    # for a password-only connection string.
    (
        "url_credentials",
        re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s:/@]*:[^\s:/@]+@"),
    ),
    # Provider tokens with a fixed, recognizable prefix.  Each of these is a
    # literal the provider documents; matching the prefix is exact, not a
    # guess about shape.
    ("stripe", re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("sendgrid", re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b")),
    ("npm", re.compile(r"\bnpm_[A-Za-z0-9]{30,}\b")),
    ("pypi", re.compile(r"\bpypi-[A-Za-z0-9_-]{30,}\b")),
    ("docker", re.compile(r"\bdckr_pat_[A-Za-z0-9_-]{20,}\b")),
    ("digitalocean", re.compile(r"\bdoo?_v1_[a-f0-9]{40,}\b")),
    ("linear", re.compile(r"\blin_api_[A-Za-z0-9]{30,}\b")),
    ("shopify", re.compile(r"\bshp(?:at|ca|pa|ss)_[a-fA-F0-9]{20,}\b")),
    ("square", re.compile(r"\bsq0atp-[A-Za-z0-9_-]{20,}\b")),
    # Azure storage account keys, bare or inside a connection string.
    ("azure_key", re.compile(r"(?i)\bAccountKey\s*=\s*[A-Za-z0-9+/=]{30,}")),
    # The catch-all: name/value pairs whose name says secret.  Kept last so
    # the specific patterns label their matches first.
    (
        "key_value",
        re.compile(
            r"(?i)\b(api[_-]?key|secret[_-]?key|secret|access[_-]?token|"
            r"auth[_-]?token|token|password|passwd|pwd|authorization)"
            r"['\"]?\s*[:=]\s*['\"]?[^\s'\"]{8,}"
        ),
    ),
]


def redact(text: str | None) -> str:
    """Replace anything credential-shaped with a typed placeholder."""
    if not text or not isinstance(text, str):
        return text or ""
    out = text
    for label, pattern in _PATTERNS:
        out = pattern.sub(f"[REDACTED:{label}]", out)
    return out


def redact_deep(value):
    """Redact every string in a nested structure, preserving its shape.

    For stores whose readers expect a dict or list, not text: walking the
    structure keeps the JSON contract intact while applying the same patterns
    to every string inside it.
    """
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_deep(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_deep(v) for v in value]
    return value


def contains_secret(text: str | None) -> bool:
    """Whether ``text`` still holds something credential-shaped.

    Used by tests and by callers that want to refuse rather than rewrite.
    """
    if not text or not isinstance(text, str):
        return False
    return any(pattern.search(text) for _, pattern in _PATTERNS)
