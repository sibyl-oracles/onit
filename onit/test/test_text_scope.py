"""Tests for the default text scope on recursive scans (text_scope.py)."""

import subprocess
import sys

import pytest

from onit.mcp.servers.tasks.scan_guard import force_binary_skip
from onit.mcp.servers.tasks.text_scope import (
    TEXT_EXTENSIONS,
    describe_scope,
    include_args,
    include_shell_fragment,
    scope_recursive_grep,
)


# ── the flag set ────────────────────────────────────────────────────────────


def test_include_args_shape():
    args = include_args()
    assert "--include=*.py" in args
    assert "--include=*.md" in args
    assert all(a.startswith("--include=*.") for a in args)
    assert len(args) == len(TEXT_EXTENSIONS)


def test_shell_fragment_quotes_the_glob():
    # An unquoted *.py would be expanded by the shell against the cwd.
    fragment = include_shell_fragment()
    assert "'--include=*.py'" in fragment


def test_describe_scope_mentions_the_count():
    assert str(len(TEXT_EXTENSIONS)) in describe_scope()


# ── when the scope applies ──────────────────────────────────────────────────


def test_recursive_grep_gets_scope():
    out = scope_recursive_grep(["grep", "-rln", "x", "/home"])
    assert out is not None
    assert out[0] == "grep"
    assert "--include=*.py" in out
    # The original arguments survive, in order.
    assert out[-3:] == ["-rln", "x", "/home"]


def test_bundled_recursive_flag_is_seen():
    assert scope_recursive_grep(["grep", "-Rni", "x", "."]) is not None


def test_non_recursive_grep_untouched():
    assert scope_recursive_grep(["grep", "-n", "x", "file.txt"]) is None


def test_caller_include_wins():
    # The example from the bug report: the caller already narrowed the set.
    args = ["grep", "-rIl", "armab_init", "/a", "--include=*.py", "--include=*.sh"]
    assert scope_recursive_grep(args) is None


def test_caller_include_equals_form_wins():
    assert scope_recursive_grep(["grep", "-rn", "x", ".", "--include=*.log"]) is None


def test_caller_exclude_wins():
    assert scope_recursive_grep(["grep", "-rn", "x", ".", "--exclude=*.min.js"]) is None


def test_explicit_text_stands_down():
    assert scope_recursive_grep(["grep", "-a", "-rn", "x", "."]) is None
    assert scope_recursive_grep(["grep", "--text", "-rn", "x", "."]) is None


def test_empty_args():
    assert scope_recursive_grep([]) is None


# ── through the bash-tool rewrite ───────────────────────────────────────────


def test_force_binary_skip_adds_binary_skip_only():
    """Shallow policy: the bash rewrite adds -I, never an include list.

    The default scope was once appended here (~90 --include flags); it was
    removed -- an allowlist inside the model's own command is bypassed by a
    single --include='*' and silently hides non-allowlisted text files. The
    scope lives in the search_directory pipeline (test at the bottom).
    """
    out = force_binary_skip("grep -rln 'armab_init' /home /storage/tap")
    # 'armab_init' carries no shell metacharacters, so the re-join drops its
    # quotes -- same command, readable transcript.
    assert out == "grep -I -rln armab_init /home /storage/tap"


def test_force_binary_skip_respects_caller_binary_policy():
    cmd = "grep -rIl 'armab_init' /a /b --include='*.py' --include='*.sh'"
    out = force_binary_skip(cmd)
    # -I already present: nothing to add, whatever the scope.
    assert out == cmd


def test_force_binary_skip_star_include_is_not_a_scope():
    """--include='*' does not stand any guard down; -I still applies."""
    for quoted in ("--include='*'", '--include="*"', "--include=*"):
        out = force_binary_skip(f"grep -rn {quoted} foo .")
        assert "-I" in out.split(), quoted


def test_force_binary_skip_idempotent():
    once = force_binary_skip("grep -rln x /home")
    twice = force_binary_skip(once)
    assert once == twice


def test_force_binary_skip_leaves_non_grep_alone():
    cmd = "ls -la && cat notes.txt"
    assert force_binary_skip(cmd) == cmd


def test_force_binary_skip_rewrites_xargs_grep():
    out = force_binary_skip("find . -type f | xargs grep -rn x")
    assert "-I" in out.split()
    assert "--include=" not in out


# ── end to end: the scope actually excludes binaries ────────────────────────


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX grep")
def test_scope_excludes_binary_extensions(tmp_path):
    (tmp_path / "a.py").write_text("armab_init here\n")
    (tmp_path / "b.txt").write_text("armab_init here\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.md").write_text("armab_init here\n")
    (tmp_path / "e.pt").write_text("armab_init here\n")
    (tmp_path / "d.bin").write_bytes(b"armab_init\x00binary\n")

    base = ["grep", "-I", "-rln", "armab_init", "."]
    unscoped = subprocess.run(base, cwd=tmp_path, capture_output=True, text=True)
    scoped = subprocess.run(
        base[:1] + include_args() + base[1:], cwd=tmp_path, capture_output=True, text=True
    )

    assert "./e.pt" in unscoped.stdout
    assert "./e.pt" not in scoped.stdout
    assert "./d.bin" not in scoped.stdout
    for expected in ("./a.py", "./b.txt", "./sub/c.md"):
        assert expected in scoped.stdout
