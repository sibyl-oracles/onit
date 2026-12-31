"""Default file scope for recursive text scans: source and documents only.

A recursive grep with no ``--include`` walks *every* file in the tree. ``-I``
(see :mod:`scan_guard`) then makes grep read the first block of each binary
and move on, which is cheap per file but still one open, one read and one
stat per file -- and on a tree of a million model shards, checkpoints and
``.npy`` arrays that per-file cost is the scan.

The scope here is the other half of the same idea: do not *offer* the binary
to grep at all. A recursive scan defaults to the extensions below, so grep
opens source files and documents and never sees the weights.

Why an allowlist and not a denylist
-----------------------------------
A denylist of binary extensions (``*.pt``, ``*.so``, ``*.zip``, ...) is always
incomplete: every new checkpoint format, every compiled artifact, every
compressed shard is a hole. An allowlist of text extensions is closed by
construction -- a file whose extension is not known to be text is not
scanned. The cost of being wrong is a missed match in an exotic text format,
which the caller can fix by passing their own ``--include``; the cost of the
denylist being wrong is the 28 TB scan this module exists to prevent.

Deliberate limits
-----------------
  * **A caller's own ``--include`` / ``--exclude`` / ``--exclude-dir`` wins.**
    The example that prompted this module is a scan that already narrowed to
    ``*.py *.sh *.json *.yaml``; the guard must not add a second, wider set on
    top. Any explicit scope flag stands the default down entirely.
  * **Only recursive scans.** ``grep pattern notes.txt`` is bounded by the
    caller's own argument; a scope there would be a surprise, not a guard.
  * **``rg`` is left alone.** rg already skips binaries, respects
    ``.gitignore`` and has its own type filters; injecting ``--glob`` flags
    would fight the caller's config rather than help.
  * **``-a`` / ``--text`` stands the scope down**, same as in ``scan_guard``:
    a caller who asked for binary content gets binary content.
"""

import shlex
from typing import Optional

# Extensions that are text by definition. Kept as a flat tuple so the shell
# fragment and the tool schema can both be generated from it -- one list, so
# the prompt and the pipeline cannot drift apart.
TEXT_EXTENSIONS = (
    # source
    "py",
    "pyi",
    "sh",
    "bash",
    "zsh",
    "fish",
    "js",
    "mjs",
    "cjs",
    "jsx",
    "ts",
    "tsx",
    "go",
    "rs",
    "c",
    "h",
    "cc",
    "cpp",
    "hpp",
    "cxx",
    "java",
    "kt",
    "kts",
    "scala",
    "rb",
    "php",
    "pl",
    "lua",
    "swift",
    "m",
    "mm",
    "cs",
    "fs",
    "ex",
    "exs",
    "erl",
    "hs",
    "clj",
    "r",
    "jl",
    "sql",
    "proto",
    "graphql",
    "gql",
    "vue",
    "svelte",
    # markup and documents
    "md",
    "markdown",
    "rst",
    "txt",
    "text",
    "adoc",
    "org",
    "tex",
    "html",
    "htm",
    "xml",
    "css",
    "scss",
    "sass",
    "less",
    # data and config
    "json",
    "jsonl",
    "ndjson",
    "yaml",
    "yml",
    "toml",
    "ini",
    "cfg",
    "conf",
    "env",
    "properties",
    "csv",
    "tsv",
    "lock",
    # build and infra
    "dockerfile",
    "mk",
    "cmake",
    "gradle",
    "tf",
    "tfvars",
    "hcl",
    "bicep",
    "dockerignore",
    "gitignore",
    "gitattributes",
    "editorconfig",
    # notebooks and logs
    "ipynb",
    "log",
)

# Files with no extension that are text. grep's --include matches on the
# basename, so these are matched exactly.
TEXT_BASENAMES = (
    "Makefile",
    "Dockerfile",
    "Containerfile",
    "Rakefile",
    "Gemfile",
    "Procfile",
    "LICENSE",
    "NOTICE",
    "README",
    "CHANGELOG",
    "AUTHORS",
    "CONTRIBUTING",
    ".gitignore",
    ".gitattributes",
    ".dockerignore",
    ".editorconfig",
    ".env",
)

# grep flags that already scope the file set. If any is present the caller
# has made a decision about which files to read and the default stands down.
# A scope of "*" ("everything") is not a decision -- it is the model
# defeating the default -- so it does not count.
_SCOPE_FLAGS = frozenset({"--include", "--exclude", "--exclude-dir", "--exclude-from"})
_ALL_SCOPE_VALUES = frozenset({"*", "''", '""'})

# Flags that mean "I want binary content" -- same set scan_guard uses.
_TEXT_FLAGS = frozenset({"-a", "--text", "--binary-files=text"})

# grep flags that make a scan recursive.
_RECURSIVE_FLAGS = frozenset({"-r", "-R", "--recursive", "--dereference-recursive"})


def include_args() -> list:
    """``["--include=*.py", "--include=*.sh", ...]`` for the default scope."""
    return [f"--include=*.{ext}" for ext in TEXT_EXTENSIONS]


def include_shell_fragment() -> str:
    """The same scope as a shell fragment, for the search_directory pipeline.

    Quoted for the shell because ``*`` must reach grep unexpanded -- an
    unquoted ``--include=*.py`` would be glob-expanded by the shell against
    the current directory and silently become the list of .py files *there*.
    """
    return " ".join(shlex.quote(a) for a in include_args())


def describe_scope() -> str:
    """One-line summary for tool results and error hints."""
    return f"{len(TEXT_EXTENSIONS)} text extensions (source, docs, config, data)"


def _has_scope_flag(args: list) -> bool:
    """A scope flag naming a *subset* of files; ``--include='*'`` is not one."""
    for arg in args:
        if arg in _SCOPE_FLAGS:
            return True
        if any(arg.startswith(f + "=") for f in _SCOPE_FLAGS):
            key, _, value = arg.partition("=")
            if value.strip("'\"") not in _ALL_SCOPE_VALUES and value != "":
                return True
    return False


def _is_recursive(args: list) -> bool:
    for arg in args:
        if arg in _RECURSIVE_FLAGS:
            return True
        # Bundled short flags: -rln, -Rn, -nIEHr.
        if arg.startswith("-") and not arg.startswith("--") and ("r" in arg[1:] or "R" in arg[1:]):
            return True
    return False


def scope_recursive_grep(args: list) -> Optional[list]:
    """Add the default ``--include`` set to a recursive grep argv.

    ``args`` starts with the executable. Returns ``None`` when no rewrite is
    needed: not recursive, already scoped by the caller (a scope flag naming
    a subset -- ``--include='*'`` is not one), or explicitly asked for binary
    content.

    This scope is NOT applied to the model's own ``bash`` commands -- that
    rewrite was removed (see scan_guard). It lives only in the structured
    ``search_directory`` pipeline, where the file set is the tool's own
    documented behaviour.
    """
    if not args or not _is_recursive(args[1:]):
        return None
    if _has_scope_flag(args[1:]):
        return None
    if any(a in _TEXT_FLAGS for a in args[1:]):
        return None
    return [args[0]] + include_args() + args[1:]
