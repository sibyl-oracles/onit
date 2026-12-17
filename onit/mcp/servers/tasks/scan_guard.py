"""Binary-skip guards for recursive text scans (grep / rg).

A recursive grep that reads binary files pays for bytes it can never use.
Two costs, both real:

  * **Bandwidth.** A model checkpoint, a ``.npy`` shard, a tarball or a
    compiled object is mostly bytes that cannot match a text pattern, but
    grep still reads all of them. On a 28 TB tree that is the difference
    between a scan that finishes and one that streams for hours.
  * **Output.** GNU grep's default ``--binary-files=binary`` prints
    ``Binary file <name> matches`` and *stops reading that file* -- which
    sounds harmless until the pattern is loose: every ``.so``, ``.pt`` and
    ``.zip`` in the tree becomes a result line, and the model reads a page
    of noise instead of the three source hits it wanted.

The fix is one flag, ``-I`` (``--binary-files=without-match``): grep reads
the first block of each file, sees a NUL, and moves on. It is the cheapest
guard in the whole scan path -- no extra process, no extra syscall per file.

This module owns the *policy* for that flag so every scan path agrees:

  * :func:`grep_binary_flags` -- the flags to append to a grep/rg invocation.
  * :func:`force_binary_skip` -- rewrite a model-written command line so a
    recursive grep/rg carries the flag, for the ``bash`` tool where the
    command arrives as text rather than as arguments.

Deliberate limits:

  * Only *recursive* scans are rewritten. ``grep pattern file.txt`` is
    already bounded by the caller's own argument, and rewriting it would
    surprise someone who typed the command on purpose.
  * An explicit ``-a`` / ``--text`` / ``--binary-files=text`` is left alone:
    a caller who asked for binary content gets binary content. The guard is
    a default, not a cage.
  * A command that is not recognisably grep/rg is returned unchanged. This
    is a rewrite of a known shape, not a shell parser -- the allowlist
    parser in ``command_policy`` is the thing that decides whether a command
    runs at all.
"""

import re
import shlex
from typing import Optional

# grep flags that mean "I want binary content". If any is present the guard
# stands down: the caller has already made the decision explicitly.
_GREP_TEXT_FLAGS = frozenset({"-a", "--text", "--binary-files=text"})
# grep flags that already select a binary policy; adding -I would conflict.
_GREP_BINARY_POLICY_FLAGS = frozenset(
    {"-I", "--binary-files=without-match", "--binary-files=binary"}
)
# grep flags that make a scan recursive.
_GREP_RECURSIVE_FLAGS = frozenset({"-r", "-R", "--recursive", "--dereference-recursive"})
# Short-flag bundles that contain a recursive flag, e.g. -rln, -Rn, -n-IEHr.
# Hyphens are allowed inside: grep accepts -n-IEH as a bundle of n, I, E, H.
_RECURSIVE_BUNDLE_RE = re.compile(r"^-[A-Za-z-]*[rR][A-Za-z-]*$")

# rg is recursive by default; these are the flags that mean "binary is fine".
_RG_TEXT_FLAGS = frozenset({"-a", "--text", "--binary", "-uu", "-uuu"})
_RG_BINARY_FLAGS = frozenset({"--binary", "-a", "--text", "-uu", "-uuu"})

GREP_COMMANDS = frozenset({"grep", "egrep", "fgrep", "rg", "ripgrep"})

# Leading tokens that wrap a real command without changing what it is.
_WRAPPERS = frozenset({"sudo", "command", "exec", "nice", "time", "env", "ionice", "xargs"})
# Tokens that end one simple command and start another.
_SEPARATORS = frozenset({"|", "||", "&&", ";", "&", "(", ")"})


def grep_binary_flags(command: str) -> list:
    """Flags to append to a grep/rg argv so binaries are skipped.

    ``command`` is the executable name (``grep``, ``egrep``, ``rg``, ...).
    Returns ``["-I"]`` for grep-family tools and ``[]`` for rg, which skips
    binaries by default and would only be slowed by an extra flag.
    """
    return ["-I"] if command in {"grep", "egrep", "fgrep"} else []


def _split_segments(command: str) -> list:
    """Split a command line into segments, keeping the separators.

    Uses :mod:`shlex` so quoted patterns survive, then breaks on the shell
    separators that shlex leaves as standalone tokens. Each element is either
    a token list (a simple command) or a separator string, so re-joining
    reproduces the original shape. Falls back to a plain whitespace split
    when the line cannot be tokenized (unbalanced quotes) -- a best-effort
    rewrite is better than none, and the caller's allowlist check has already
    decided the command may run.
    """
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.split()

    segments: list = []
    current: list = []
    for token in tokens:
        if token in _SEPARATORS:
            if current:
                segments.append(current)
                current = []
            segments.append(token)
        else:
            current.append(token)
    if current:
        segments.append(current)
    return segments


def _strip_wrappers(tokens: list) -> tuple:
    """Return (index of the real executable, tokens) after wrapper prefixes.

    ``nice -n 10 grep -rn x .`` must be recognised as a grep. Wrappers are
    skipped along with their own arguments, which are recognised by shape:
    a leading ``-`` (``-n 10``) or a bare number. ``xargs`` is a wrapper too,
    and its own flags (``-0``, ``-n 1``, ``-I {}``) are skipped the same way,
    so ``find ... | xargs -0 grep -rn x`` is seen as a grep.
    """
    i = 0
    while i < len(tokens):
        token = tokens[i]
        base = token.rsplit("/", 1)[-1]
        if base not in _WRAPPERS:
            break
        i += 1
        # Skip the wrapper's own options and their values.
        while i < len(tokens) and (tokens[i].startswith("-") or tokens[i].isdigit()):
            i += 1
    return i, tokens[i:]


def _is_recursive_grep(args: list) -> bool:
    for arg in args:
        if arg in _GREP_RECURSIVE_FLAGS:
            return True
        if _RECURSIVE_BUNDLE_RE.match(arg):
            return True
    return False


def _rewrite_grep(args: list) -> Optional[list]:
    """Add -I to a recursive grep argv, or None when no rewrite is needed.

    ``args`` starts with the executable. The flag goes immediately after it,
    so a bundled ``-rln`` keeps its meaning and the rewrite reads as
    ``grep -I -rln ...``. A bundle that already contains ``I`` (``-nIEH``,
    the shape the search_directory pipeline builds) counts as present --
    otherwise re-running the guard over an already-guarded command would
    produce ``-nIIEH``.
    """
    if not _is_recursive_grep(args[1:]):
        return None
    if any(a in _GREP_TEXT_FLAGS or a in _GREP_BINARY_POLICY_FLAGS for a in args[1:]):
        return None
    if any(_bundle_has_flag(a, "I") for a in args[1:]):
        return None
    return [args[0], "-I"] + args[1:]


def _bundle_has_flag(token: str, flag: str) -> bool:
    """True when ``token`` is a short-flag bundle containing ``flag``."""
    return token.startswith("-") and not token.startswith("--") and flag in token[1:]


def _rewrite_rg(args: list) -> Optional[list]:
    """Add --no-binary to an rg argv, or None when no rewrite is needed."""
    if any(a in _RG_TEXT_FLAGS or a in _RG_BINARY_FLAGS for a in args[1:]):
        return None
    # rg skips binaries by default, but a config file (~/.ripgreprc) or an
    # alias can flip that. --no-binary states the intent on the command line.
    return [args[0], "--no-binary"] + args[1:]


def force_binary_skip(command: str) -> str:
    """Rewrite a shell command line so recursive greps skip binary files.

    Returns the command unchanged when nothing needs rewriting, so callers
    can compare identity to know whether they touched it. Every simple
    command in a pipeline or ``&&`` list is considered independently:
    ``find . | xargs grep -rn x`` gets its grep rewritten, and a non-grep
    segment is left exactly as written.
    """
    segments = _split_segments(command)
    if not segments:
        return command

    changed = False
    rewritten: list = []
    for segment in segments:
        if isinstance(segment, str):
            rewritten.append(segment)
            continue
        idx, rest = _strip_wrappers(segment)
        if not rest:
            rewritten.append(segment)
            continue
        exe = rest[0].rsplit("/", 1)[-1]
        if exe in {"grep", "egrep", "fgrep"}:
            new_rest = _rewrite_grep(rest)
        elif exe in {"rg", "ripgrep"}:
            new_rest = _rewrite_rg(rest)
        else:
            new_rest = None
        if new_rest is None:
            rewritten.append(segment)
            continue
        changed = True
        rewritten.append(segment[:idx] + new_rest)

    if not changed:
        return command

    # Re-join with quoting only where a token needs it, so the rewritten
    # command stays readable in the transcript and in approval prompts.
    return " ".join(
        segment
        if isinstance(segment, str)
        else " ".join(shlex.quote(tok) if _needs_quote(tok) else tok for tok in segment)
        for segment in rewritten
    )


def _needs_quote(token: str) -> bool:
    if not token:
        return True
    if token in _SEPARATORS:
        return False
    return any(c in token for c in " \t\n\"'$`\\*?[]{}()<>|&;!~#")
