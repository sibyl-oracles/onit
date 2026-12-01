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

__all__ = ["redact", "redact_deep", "contains_secret"]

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
