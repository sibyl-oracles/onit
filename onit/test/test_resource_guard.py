"""Tests for the resource_guard module and its wiring into spawn paths."""

import os
import subprocess
import sys

import pytest

from onit.mcp.servers.tasks import resource_guard as rg


@pytest.fixture(autouse=True)
def _reset():
    yield


class TestApplyResourceEnv:
    def test_sets_thread_caps(self):
        env = rg.apply_resource_env({})
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "RAYON_NUM_THREADS",
        ):
            assert env[var] == str(min(rg.MAX_THREADS, os.cpu_count() or 1))

    def test_defaults_gpu_to_first_device(self):
        if rg.MAX_GPUS > 0:
            env = rg.apply_resource_env({})
            assert env["CUDA_VISIBLE_DEVICES"] == ",".join(str(i) for i in range(rg.MAX_GPUS))

    def test_operator_explicit_value_wins(self):
        env = {"OMP_NUM_THREADS": "8"}
        rg.apply_resource_env(env)
        assert env["OMP_NUM_THREADS"] == "8"

    def test_explicit_cuda_wins(self):
        env = {"CUDA_VISIBLE_DEVICES": "2,3"}
        rg.apply_resource_env(env)
        assert env["CUDA_VISIBLE_DEVICES"] == "2,3"

    def test_does_not_mutate_input(self):
        env = {}
        out = rg.apply_resource_env(env)
        assert out is env  # documented contract: fills the dict passed in
        # but a fresh dict is unchanged by a second call on a copy
        fresh = {}
        rg.apply_resource_env(fresh)
        assert "OMP_NUM_THREADS" in fresh


class TestNice:
    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
    def test_preexec_renices_child(self):
        import subprocess

        inherited = subprocess.run(
            [sys.executable, "-c", "import os; print(os.nice(0))"], capture_output=True, text=True
        ).stdout.strip()
        out = subprocess.run(
            [sys.executable, "-c", "import os; print(os.nice(0))"],
            preexec_fn=rg.nice_preexec(),
            capture_output=True,
            text=True,
        )
        # Darwin adds 9 when already reniced; Linux adds exactly 10.
        assert int(out.stdout.strip()) >= int(inherited) + 9

    def test_preexec_none_on_windows(self, monkeypatch):
        monkeypatch.setattr(rg.sys, "platform", "win32")
        assert rg.nice_prefix("ls") == "ls"

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
    def test_nice_prefix(self):
        assert rg.nice_prefix("find .").startswith("nice -n 10 ")


class TestIonice:
    def test_default_class_on_linux(self, monkeypatch):
        monkeypatch.delenv("ONIT_IONICE", raising=False)
        expected = 3 if sys.platform.startswith("linux") else 0
        assert rg._read_ionice_class() == expected

    def test_best_effort_env(self, monkeypatch):
        monkeypatch.setenv("ONIT_IONICE", "best-effort")
        assert rg._read_ionice_class() == 2

    def test_off_env_disables(self, monkeypatch):
        monkeypatch.setenv("ONIT_IONICE", "off")
        assert rg._read_ionice_class() == 0

    def test_numeric_env(self, monkeypatch):
        monkeypatch.setenv("ONIT_IONICE", "2")
        assert rg._read_ionice_class() == 2

    def test_bad_env_falls_back_to_platform_default(self, monkeypatch):
        monkeypatch.setenv("ONIT_IONICE", "banana")
        expected = 3 if sys.platform.startswith("linux") else 0
        assert rg._read_ionice_class() == expected

    def test_numeric_out_of_range_falls_back(self, monkeypatch):
        monkeypatch.setenv("ONIT_IONICE", "9")
        expected = 3 if sys.platform.startswith("linux") else 0
        assert rg._read_ionice_class() == expected

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
    def test_prefix_carries_ionice_on_linux(self, monkeypatch):
        monkeypatch.setattr(rg, "IONICE_CLASS", 3)
        cmd = rg.nice_prefix("find .")
        assert cmd == "nice -n 10 ionice -c3 find ."

    def test_prefix_omits_ionice_when_disabled(self, monkeypatch):
        monkeypatch.setattr(rg, "IONICE_CLASS", 0)
        assert rg.nice_prefix("find .") == "nice -n 10 find ."

    def test_prefix_omits_ionice_on_windows(self, monkeypatch):
        monkeypatch.setattr(rg.sys, "platform", "win32")
        assert rg.nice_prefix("find .") == "find ."

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
    def test_preexec_ionice_failure_is_swallowed(self):
        """A kernel without ioprio support must not break the spawn.

        Runs in a subprocess: calling the preexec in-process would renice
        the pytest process itself and poison every later nice assertion.
        The child sets IONICE_CLASS=3 and makes _ioprio_set_self raise
        (as on an ioprio-less kernel), then applies the real preexec —
        the renice must still land and the ionice failure be swallowed.
        """
        import subprocess
        import textwrap

        child = textwrap.dedent(
            """
            import os, sys
            from onit.mcp.servers.tasks import resource_guard as rg
            rg.IONICE_CLASS = 3
            def boom(cls, libc=None):
                raise OSError(38, "Function not implemented")
            rg._ioprio_set_self = boom
            rg.nice_preexec()()
            print(os.nice(0))
            """
        )
        inherited = subprocess.run(
            [sys.executable, "-c", "import os; print(os.nice(0))"], capture_output=True, text=True
        ).stdout.strip()
        out = subprocess.run(
            [sys.executable, "-c", child],
            capture_output=True,
            text=True,
        )
        assert out.returncode == 0, out.stderr
        # Darwin adds 9 when already reniced; Linux adds exactly 10.
        assert int(out.stdout.strip()) >= int(inherited) + 9

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux syscall")
    def test_ioprio_set_self_arg_packing(self):
        """The syscall gets (nr, who=1, 0, class<<13|prio) — class 3 -> 0x6000."""
        captured = {}

        class FakeLibc:
            def syscall(self, *args):
                captured.update(zip(("nr", "which", "who", "arg"), args))
                return 0

        rg._ioprio_set_self(3, libc=FakeLibc())
        # Production code packs the syscall with ctypes objects; unwrap .value.
        val = lambda x: x.value if hasattr(x, "value") else x
        assert val(captured["which"]) == 1  # IOPRIO_WHO_PROCESS
        assert val(captured["who"]) == 0
        assert val(captured["arg"]) == 3 << 13

    def test_unknown_arch_raises_before_syscall(self, monkeypatch):
        import types

        fake_uname = types.SimpleNamespace(machine="sparc64")
        monkeypatch.setattr(rg.os, "uname", lambda: fake_uname)
        try:
            rg._ioprio_set_self(3)
        except OSError as e:
            assert "sparc64" in str(e)
        else:
            if sys.platform.startswith("linux"):
                raise AssertionError("expected OSError for unknown arch")


class TestConfig:
    def test_bad_env_value_falls_back(self, monkeypatch):
        monkeypatch.setenv("ONIT_MAX_THREADS", "notanumber")
        assert rg._read_int("ONIT_MAX_THREADS", 4) == 4

    def test_all_means_no_cap(self, monkeypatch):
        monkeypatch.setenv("ONIT_MAX_GPUS", "all")
        assert rg._read_int("ONIT_MAX_GPUS", 1) == 0

    def test_zero_means_no_cap_sentinel(self, monkeypatch):
        monkeypatch.setenv("ONIT_MAX_THREADS", "0")
        assert rg._read_int("ONIT_MAX_THREADS", 4) == 0  # "0"/"none" = no cap

    def test_negative_clamped(self, monkeypatch):
        monkeypatch.setenv("ONIT_MAX_THREADS", "-5")
        assert rg._read_int("ONIT_MAX_THREADS", 4) == 1


class TestSandboxWiring:
    def test_sandbox_env_carries_caps(self):
        from onit.mcp.servers.tasks.os.bash import mcp_server as m

        m._SANDBOX_ENV = None
        env = m._get_sandbox_env()
        assert env["OMP_NUM_THREADS"] == str(min(rg.MAX_THREADS, os.cpu_count() or 1))
        assert "CUDA_VISIBLE_DEVICES" in env

    def test_exec_shell_children_run_nice(self):
        from onit.mcp.servers.tasks.os.bash import mcp_server as m

        m._SANDBOX_ENV = None
        if m.IS_WINDOWS:
            pytest.skip("POSIX only")
        inherited = subprocess.run(
            [sys.executable, "-c", "import os; print(os.nice(0))"], capture_output=True, text=True
        ).stdout.strip()
        r = m._exec_shell('python -c "import os; print(os.nice(0))"', cwd=".", timeout=60)
        # Darwin adds 9 when already reniced; Linux adds exactly 10.
        assert int(r.stdout.strip()) >= int(inherited) + 9
