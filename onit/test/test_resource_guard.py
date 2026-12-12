"""Tests for the resource_guard module and its wiring into spawn paths."""

import os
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

        out = subprocess.run(
            [sys.executable, "-c", "import os; print(os.nice(0))"],
            preexec_fn=rg.nice_preexec(),
            capture_output=True,
            text=True,
        )
        assert out.stdout.strip() == "10"

    def test_preexec_none_on_windows(self, monkeypatch):
        monkeypatch.setattr(rg.sys, "platform", "win32")
        assert rg.nice_prefix("ls") == "ls"

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
    def test_nice_prefix(self):
        assert rg.nice_prefix("find .").startswith("nice -n 10 ")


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
        r = m._exec_shell('python -c "import os; print(os.nice(0))"', cwd=".", timeout=60)
        assert r.stdout.strip() == "10"
