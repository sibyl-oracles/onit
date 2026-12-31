"""Tests for the binary-skip guard (scan_guard) and its wiring into the
bash tool and the search_directory / find_files pipelines."""

import os
import shlex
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


def _tokens_after(out, exe):
    """Tokens of the grep segment, from the executable onward.

    The rewrite now carries ~90 --include flags, so these tests assert on
    tokens rather than on a pinned command string: the flag set is owned by
    text_scope and is expected to grow.
    """
    toks = out.split()
    return toks[toks.index(exe) :]


class TestForceBinarySkip:
    def test_recursive_grep_gets_the_flag(self):
        out = scan_guard.force_binary_skip("grep -rln drift1104 /raid/data")
        toks = _tokens_after(out, "grep")
        assert "-I" in toks
        assert toks[-3:] == ["-rln", "drift1104", "/raid/data"]

    def test_bundled_recursive_flag_is_recognised(self):
        out = scan_guard.force_binary_skip("grep -rn TODO .")
        toks = _tokens_after(out, "grep")
        assert "-I" in toks
        assert toks[-3:] == ["-rn", "TODO", "."]

    def test_non_recursive_grep_is_untouched(self):
        """A single named file is already bounded by the caller's argument."""
        cmd = "grep -n TODO file.py"
        assert scan_guard.force_binary_skip(cmd) == cmd

    def test_explicit_text_flag_stands_the_guard_down(self):
        for cmd in (
            "grep -a -rn x .",
            "grep --text -rn x .",
            "grep --binary-files=text -rn x .",
        ):
            assert scan_guard.force_binary_skip(cmd) == cmd

    def test_existing_binary_policy_is_not_doubled(self):
        """-I already present: the command is left exactly as written."""
        cmd = "grep -I -rn x ."
        assert scan_guard.force_binary_skip(cmd) == cmd

    def test_no_default_include_list_is_added(self):
        """The shallow policy: -I only, no --include allowlist is appended."""
        out = scan_guard.force_binary_skip("grep -rln drift1104 /raid/data")
        assert "--include=" not in out
        assert out == "grep -I -rln drift1104 /raid/data"

    def test_star_include_does_not_stand_the_guard_down(self):
        """--include='*' is not a scope; -I still applies."""
        for quoted in ("--include='*'", '--include="*"', "--include=*"):
            out = scan_guard.force_binary_skip(f"grep -rn {quoted} foo .")
            toks = _tokens_after(out, "grep")
            assert "-I" in toks, quoted

    def test_real_include_list_still_respected_shape(self):
        """A real include list does not stop -I from being added."""
        out = scan_guard.force_binary_skip("grep -rn --include=*.py foo .")
        toks = _tokens_after(out, "grep")
        assert "-I" in toks
        assert "--include=*.py" in toks

    def test_xargs_grep_is_rewritten(self):
        out = scan_guard.force_binary_skip('find . -name "*.py" | xargs grep -rn foo')
        toks = _tokens_after(out, "grep")
        assert "-I" in toks
        assert toks[-2:] == ["-rn", "foo"]
        assert "|" in out

    def test_nice_wrapped_grep_is_rewritten(self):
        out = scan_guard.force_binary_skip("nice -n 10 grep -rn foo .")
        toks = _tokens_after(out, "grep")
        assert "-I" in toks
        assert toks[-3:] == ["-rn", "foo", "."]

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
        assert out.count("&&") == 1
        assert out.split().count("-I") == 2
        assert out.split()[-3:] == ["-r", "y", "."]

    def test_quoted_pattern_survives(self):
        out = scan_guard.force_binary_skip('grep -r "a b" .')
        # shlex, not str.split: the pattern is quoted and must stay one token.
        assert shlex.split(out)[-3:] == ["-r", "a b", "."]

    def test_second_segment_untouched_when_not_grep(self):
        out = scan_guard.force_binary_skip("grep -rn x . | wc -l")
        assert out.endswith("| wc -l")
        assert "-I" in out.split()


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


# ── byte-rate ceiling ───────────────────────────────────────────────────────


class TestRateLimit:
    """The I/O cap: a pv stage that bounds how fast a scan may read."""

    def _with_pv(self, monkeypatch, rate=50):
        from onit.mcp.servers.tasks import resource_guard

        monkeypatch.setattr(resource_guard, "pv_available", lambda: True)
        monkeypatch.setattr(resource_guard, "rate_limit_rate", lambda mbps=None: rate)

    def test_recursive_grep_gets_a_limiter(self, monkeypatch):
        self._with_pv(monkeypatch)
        out = scan_guard.rate_limit_recursive_grep("grep -rln armab_init /home")
        assert "| pv -q -L 50m |" in out
        assert out.startswith("grep -rln armab_init /home")

    def test_result_cap_is_added_when_absent(self, monkeypatch):
        self._with_pv(monkeypatch)
        out = scan_guard.rate_limit_recursive_grep("grep -rln x /home")
        assert out.endswith("| head -n 500")

    def test_caller_head_is_kept_and_not_doubled(self, monkeypatch):
        self._with_pv(monkeypatch)
        out = scan_guard.rate_limit_recursive_grep("grep -rln x /home | head -n 20")
        assert out.count("head") == 1
        assert "head -n 20" in out

    def test_non_recursive_grep_is_untouched(self, monkeypatch):
        self._with_pv(monkeypatch)
        cmd = "grep needle file.txt"
        assert scan_guard.rate_limit_recursive_grep(cmd) == cmd

    def test_unrelated_command_is_untouched(self, monkeypatch):
        self._with_pv(monkeypatch)
        cmd = "ls -la /home"
        assert scan_guard.rate_limit_recursive_grep(cmd) == cmd

    def test_existing_limiter_is_not_doubled(self, monkeypatch):
        self._with_pv(monkeypatch)
        cmd = "grep -rln x . | pv -L 10m | head"
        assert scan_guard.rate_limit_recursive_grep(cmd) == cmd

    def test_no_pv_means_no_rewrite(self, monkeypatch):
        from onit.mcp.servers.tasks import resource_guard

        monkeypatch.setattr(resource_guard, "pv_available", lambda: False)
        cmd = "grep -rln x /home"
        assert scan_guard.rate_limit_recursive_grep(cmd) == cmd

    def test_rate_zero_disables_the_cap(self, monkeypatch):
        self._with_pv(monkeypatch, rate=0)
        cmd = "grep -rln x /home"
        assert scan_guard.rate_limit_recursive_grep(cmd) == cmd

    def test_wrapped_grep_is_still_recognised(self, monkeypatch):
        self._with_pv(monkeypatch)
        out = scan_guard.rate_limit_recursive_grep("nice -n 10 grep -rn foo .")
        assert "| pv -q -L 50m |" in out


class TestScanIoCapReporting:
    def test_reports_enforced_when_pv_present(self, monkeypatch):
        from onit.mcp.servers.tasks import resource_guard

        monkeypatch.setattr(resource_guard, "pv_available", lambda: True)
        assert resource_guard.scan_io_cap()["enforced"] is True

    def test_reports_reason_when_pv_missing(self, monkeypatch):
        from onit.mcp.servers.tasks import resource_guard

        monkeypatch.setattr(resource_guard, "pv_available", lambda: False)
        cap = resource_guard.scan_io_cap()
        assert cap["enforced"] is False
        assert "pv" in cap["reason"]

    def test_env_off_disables(self, monkeypatch):
        from onit.mcp.servers.tasks import resource_guard

        monkeypatch.setenv("ONIT_MAX_SCAN_MBPS", "off")
        assert resource_guard.max_scan_mbps() == 0

    def test_env_value_is_honoured(self, monkeypatch):
        from onit.mcp.servers.tasks import resource_guard

        monkeypatch.setenv("ONIT_MAX_SCAN_MBPS", "12")
        assert resource_guard.max_scan_mbps() == 12

    def test_garbage_env_falls_back_to_default(self, monkeypatch):
        from onit.mcp.servers.tasks import resource_guard

        monkeypatch.setenv("ONIT_MAX_SCAN_MBPS", "fast")
        assert resource_guard.max_scan_mbps() == resource_guard.DEFAULT_MAX_SCAN_MBPS


class TestSearchDirectoryRateLimit:
    def test_pipeline_carries_the_limiter(self, tmp_path, monkeypatch):
        from onit.mcp.servers.tasks import resource_guard

        monkeypatch.setattr(resource_guard, "pv_available", lambda: True)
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
        assert "| pv -q -L 50m | xargs -0 grep" in seen[0]

    def test_result_reports_the_cap(self, tmp_path, monkeypatch):
        import json

        from onit.mcp.servers.tasks import resource_guard

        monkeypatch.setattr(resource_guard, "pv_available", lambda: True)
        out = search_directory_impl(
            directory=str(tmp_path),
            pattern="needle",
            file_pattern="*",
            case_sensitive=True,
            include_hidden=False,
            max_results=10,
            validate_dir_path=lambda p: p,
            run_command=_capture_run([]),
        )
        assert json.loads(out)["io_cap"]["enforced"] is True
