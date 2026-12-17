"""Tests for the binary-skip guard (scan_guard) and its wiring into the
bash tool and the search_directory / find_files pipelines."""

import os
import sys


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from onit.mcp.servers.tasks import scan_guard
from onit.mcp.servers.tasks.shared import find_files_impl, search_directory_impl


# ── grep_binary_flags ───────────────────────────────────────────────────────


class TestGrepBinaryFlags:
    def test_grep_family_gets_dash_capital_i(self):
        for exe in ("grep", "egrep", "fgrep"):
            assert scan_guard.grep_binary_flags(exe) == ["-I"]

    def test_rg_gets_nothing(self):
        """rg skips binaries by default; an extra flag would only add noise."""
        assert scan_guard.grep_binary_flags("rg") == []


# ── force_binary_skip ───────────────────────────────────────────────────────


class TestForceBinarySkip:
    def test_recursive_grep_gets_the_flag(self):
        assert (
            scan_guard.force_binary_skip("grep -rln drift1104 /raid/data")
            == "grep -I -rln drift1104 /raid/data"
        )

    def test_bundled_recursive_flag_is_recognised(self):
        assert scan_guard.force_binary_skip("grep -rn TODO .") == "grep -I -rn TODO ."

    def test_non_recursive_grep_is_untouched(self):
        """A single named file is already bounded by the caller's argument."""
        cmd = "grep -n TODO file.py"
        assert scan_guard.force_binary_skip(cmd) == cmd

    def test_explicit_text_flag_stands_the_guard_down(self):
        for cmd in ("grep -a -rn x .", "grep --text -rn x .", "grep --binary-files=text -rn x ."):
            assert scan_guard.force_binary_skip(cmd) == cmd

    def test_existing_binary_policy_is_not_doubled(self):
        cmd = "grep -I -rn x ."
        assert scan_guard.force_binary_skip(cmd) == cmd

    def test_xargs_grep_is_rewritten(self):
        out = scan_guard.force_binary_skip('find . -name "*.py" | xargs grep -rn foo')
        assert "grep -I -rn foo" in out
        assert "|" in out

    def test_nice_wrapped_grep_is_rewritten(self):
        out = scan_guard.force_binary_skip("nice -n 10 grep -rn foo .")
        assert out == "nice -n 10 grep -I -rn foo ."

    def test_rg_gets_no_binary(self):
        assert scan_guard.force_binary_skip("rg foo .") == "rg --no-binary foo ."

    def test_rg_text_flag_stands_down(self):
        cmd = "rg -uu foo ."
        assert scan_guard.force_binary_skip(cmd) == cmd

    def test_unrelated_command_is_identical(self):
        cmd = "ls -la"
        assert scan_guard.force_binary_skip(cmd) is cmd

    def test_separators_survive(self):
        out = scan_guard.force_binary_skip("grep -R x . && grep -r y .")
        assert out == "grep -I -R x . && grep -I -r y ."

    def test_quoted_pattern_survives(self):
        out = scan_guard.force_binary_skip('grep -r "a b" .')
        assert out == "grep -I -r 'a b' ."

    def test_second_segment_untouched_when_not_grep(self):
        out = scan_guard.force_binary_skip("grep -rn x . | wc -l")
        assert out == "grep -I -rn x . | wc -l"


# ── wiring: search_directory_impl ───────────────────────────────────────────


def _capture_run(seen):
    def run(cmd, cwd=".", timeout=60, **kw):
        seen.append(cmd)
        return {"stdout": "", "status": "success"}

    return run


class TestSearchDirectoryPipeline:
    def test_pipeline_grep_carries_dash_capital_i(self, tmp_path):
        seen = []
        search_directory_impl(
            directory=str(tmp_path),
            pattern="needle",
            file_pattern="*",
            case_sensitive=False,
            include_hidden=False,
            max_results=10,
            validate_dir_path=lambda p: p,
            run_command=_capture_run(seen),
        )
        assert seen, "no command was run"
        assert "grep -nIEHi" in seen[0]

    def test_flag_is_not_duplicated_by_the_rewriter(self, tmp_path):
        """The pipeline already carries -I, so force_binary_skip is a no-op."""
        seen = []
        search_directory_impl(
            directory=str(tmp_path),
            pattern="needle",
            file_pattern="*",
            case_sensitive=True,
            include_hidden=False,
            max_results=10,
            validate_dir_path=lambda p: p,
            run_command=_capture_run(seen),
        )
        rewritten = scan_guard.force_binary_skip(seen[0])
        assert rewritten == seen[0]


# ── wiring: find_files_impl ─────────────────────────────────────────────────


class TestFindFilesPipeline:
    def test_walk_prunes_dependency_dirs(self, tmp_path):
        seen = []
        find_files_impl(
            directory=str(tmp_path),
            name_pattern="*.py",
            file_type="f",
            max_depth=None,
            size_filter=None,
            modified_days=None,
            max_results=10,
            validate_dir_path=lambda p: p,
            run_command=_capture_run(seen),
        )
        cmd = seen[0]
        assert "-prune" in cmd
        assert "node_modules" in cmd
        assert "__pycache__" in cmd
