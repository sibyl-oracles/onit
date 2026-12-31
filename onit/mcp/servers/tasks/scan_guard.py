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
  * No default include list is forced onto the model's command. A previous
    revision appended ~90 ``--include=*.ext`` flags to every recursive
    grep; it was removed. An allowlist inside the model's own command is
    bypassed by a single ``--include='*'* token, silently hides matches in
    files whose extension is not allowlisted (teaching the agent to route
    around the guard), and bloats every echoed command. ``-I`` is the half
    of the policy that is invisible to the agent and needs no bypass; the
    text-allowlist scope belongs to the structured ``search_directory``
    tool, where it is documented and controllable (``text_scope``).
"""

import re
import shlex
from typing import Optional

from onit.mcp.servers.tasks.text_scope import (  # noqa: F401  (re-exported)
    scope_recursive_grep,
)

# grep flags that mean "I want binary content". If any is present the guard
# stands down: the caller has already made the decision explicitly.
_GREP_TEXT_FLAGS = frozenset({"-a", "--text", "--binary-files=text"})
# grep flags that already select a binary policy; adding -I would conflict.
_GREP_BINARY_POLICY_FLAGS = frozenset(
    {"-I", "--binary-files=without-match", "--binary-files=binary"}
)
# grep flags that scope the file set. A caller who passed one has decided
# which files to read -- but a scope of "*" ("everything") is not a decision,
# it is an unscoped scan wearing a scope flag, and -I still applies.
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

    An ``--include='*'`` scope (also ``--exclude=''`` shapes) does not stand
    the guard down: a scope that selects everything is not a scope, and the
    binary policy still applies. A real include list does.
    """
    if not _is_recursive_grep(args[1:]):
        return None
    if any(a in _GREP_TEXT_FLAGS or a in _GREP_BINARY_POLICY_FLAGS for a in args[1:]):
        return None
    if any(_bundle_has_flag(a, "I") for a in args[1:]):
        return None
    if not _has_real_scope(args[1:]):
        return [args[0], "-I"] + args[1:]
    return [args[0], "-I"] + args[1:]


_SCOPE_FLAGS = frozenset({"--include", "--exclude", "--exclude-dir", "--exclude-from"})
# A scope token that names everything: --include='*', --include=*, and the
# empty-exclusion shapes. Grep receives these with the glob intact, so both
# quoted and unquoted spellings are checked.
_ALL_SCOPE_VALUES = frozenset({"*", '"*"', "'*'", "''", '""'})


def _has_real_scope(args: list) -> bool:
    """True when the argv carries a scope flag that selects a subset.

    ``--include='*'`` (or an empty ``--exclude=``) is not a subset: the model
    wrote it to defeat a default include list. Under the shallow policy there
    is no include list to defeat, so such a token is simply ignored and -I
    still applies.
    """
    for arg in args:
        if arg in _SCOPE_FLAGS:
            # Bare flag: the value is the next token.
            return True
        if any(arg.startswith(f + "=") for f in _SCOPE_FLAGS):
            key, _, value = arg.partition("=")
            if value.strip("'\"") not in _ALL_SCOPE_VALUES and value != "":
                return True
    return False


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
            # Binary policy only. No default include list is forced onto the
            # model's own command: an allowlist there is bypassed with a
            # single --include='*' token, silently hides matches in files
            # whose extension is not allowlisted (teaching the agent to
            # route around the guard), and bloats every echoed command with
            # ~90 flags. -I is the half that is invisible and needs no
            # bypass; the text-allowlist scope lives in the structured
            # search_directory pipeline (text_scope).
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
    # --include=*.py must keep its glob: quoting is correct but makes a
    # 90-flag rewrite unreadable in the transcript and in approval prompts.
    # The glob is inert to the shell here -- grep does the matching, and the
    # shell only expands a glob that names an existing path.
    if token.startswith("--include=") or token.startswith("--exclude"):
        return False
    return any(c in token for c in " \t\n\"'$`\\*?[]{}()<>|&;!~#")


# ── Byte-rate ceiling for recursive scans ───────────────────────────────────
# `-I` stops grep *reading* binaries, but a tree of real text still streams
# every byte, and a recursive grep over a fast array or an NFS mount does it
# at GB/s. nice/ionice do not bound that: they set priority, and on a quiet
# host the scan gets every spare byte. The bound has to be a byte rate.
#
# The rewrite is a pipeline, not a flag: grep has no rate limit, so the
# producer's output is routed through `pv -L <n>m` before it reaches grep.
# For a recursive grep the producer is grep itself, so the shape is
# `grep -r ... | pv -q -L 50m | head -n <cap>`: grep's output is tiny (one
# line per match), so what this actually bounds is *how fast grep is allowed
# to emit*, which in turn back-pressures its reads. It is a real ceiling on
# the scan's read rate, and it costs one extra process.
#
# Deliberate limits:
#   * Only recursive greps are wrapped. A bounded `grep x file` is not the
#     problem this guard exists for.
#   * A command that already contains `pv` is left alone -- the caller has
#     chosen a rate, and doubling the limiter would halve it.
#   * When pv(1) is absent (or on Windows) the command is returned unchanged
#     and the caller reports `io_cap.enforced = false`. A missing optional
#     helper must not break search.
_RATE_LIMIT_RESULT_CAP = 500


def _already_rate_limited(command: str) -> bool:
    return any(tok.rsplit("/", 1)[-1] == "pv" for tok in command.replace("|", " | ").split())


def rate_limit_recursive_grep(command: str) -> str:
    """Route a recursive grep's output through `pv -L <n>m`, or return it as is.

    Applied after :func:`force_binary_skip`, so the grep it wraps already
    carries ``-I``. Returns ``command`` unchanged when no cap applies, when
    pv is unavailable, or when the line already contains a limiter.
    """
    from onit.mcp.servers.tasks.resource_guard import rate_limit_rate

    rate = rate_limit_rate()
    if rate <= 0 or _already_rate_limited(command):
        return command

    segments = _split_segments(command)
    if not segments:
        return command

    # Find the recursive grep segment and the last segment of the pipeline it
    # feeds (a `| head` the caller wrote, or nothing).
    grep_at = None
    for i, segment in enumerate(segments):
        if isinstance(segment, str):
            continue
        _, rest = _strip_wrappers(segment)
        if not rest:
            continue
        exe = rest[0].rsplit("/", 1)[-1]
        if exe in {"grep", "egrep", "fgrep"} and _is_recursive_grep(rest[1:]):
            grep_at = i
            break
    if grep_at is None:
        return command

    # Everything after the grep segment up to the next separator is the rest
    # of its pipeline; the limiter goes immediately after the grep segment.
    insert_at = grep_at + 1
    tail = segments[insert_at:]
    # If the caller already pipes into head, keep their cap; otherwise add one
    # so a broad pattern cannot stream forever through the limiter.
    has_head = any(
        isinstance(seg, list) and seg and seg[0].rsplit("/", 1)[-1] == "head" for seg in tail
    )
    limiter = ["pv", "-q", "-L", f"{rate}m"]
    new_segments = segments[:insert_at] + ["|", limiter] + segments[insert_at:]
    if not has_head:
        new_segments += ["|", ["head", "-n", str(_RATE_LIMIT_RESULT_CAP)]]

    return " ".join(
        seg
        if isinstance(seg, str)
        else " ".join(shlex.quote(tok) if _needs_quote(tok) else tok for tok in seg)
        for seg in new_segments
    )
