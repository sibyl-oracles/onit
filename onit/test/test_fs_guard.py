"""Tests for the network-mount scan guard (fs_guard) and its wiring into
search_directory_impl / find_files_impl."""

import json
import os
import sys


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from onit.mcp.servers.tasks import fs_guard
from onit.mcp.servers.tasks.shared import find_files_impl, search_directory_impl

NFS_MOUNTS = [
    ("/", "ext4"),
    ("/raid", "nfs4"),
    ("/mnt/80tb-storage", "nfs"),
    ("/home", "ext4"),
]


# ── network_mount_for ───────────────────────────────────────────────────────


class TestNetworkMountFor:
    def test_nfs_path_is_detected(self):
        hit = fs_guard.network_mount_for("/raid/data/claude_stage/v12", mounts=NFS_MOUNTS)
        assert hit == ("/raid", "nfs4")

    def test_local_path_is_not_flagged(self):
        assert fs_guard.network_mount_for("/home/rowel/project", mounts=NFS_MOUNTS) is None

    def test_sibling_prefix_is_not_flagged(self):
        """/raid2 is not inside /raid — prefix matching must respect separators."""
        assert fs_guard.network_mount_for("/raid2/data", mounts=NFS_MOUNTS) is None

    def test_deepest_mount_wins(self):
        mounts = NFS_MOUNTS + [("/raid/local-bind", "ext4")]
        assert fs_guard.network_mount_for("/raid/local-bind/x", mounts=mounts) is None

    def test_unknown_fstype_is_treated_as_local(self):
        """A mount table we cannot classify must never block a search."""
        assert fs_guard.network_mount_for("/weird", mounts=[("/weird", "somefs")]) is None

    def test_empty_mount_table_is_treated_as_local(self):
        assert fs_guard.network_mount_for("/raid/data", mounts=[]) is None


# ── network_scan_refusal ────────────────────────────────────────────────────


class TestNetworkScanRefusal:
    def test_refusal_names_mount_and_alternative(self, monkeypatch):
        monkeypatch.setattr(fs_guard, "list_mounts", lambda: NFS_MOUNTS)
        monkeypatch.delenv(fs_guard.ALLOW_NETWORK_SCAN_ENV, raising=False)
        msg = fs_guard.network_scan_refusal("/raid/data", "search_directory")
        assert msg is not None
        assert "nfs4" in msg and "/raid" in msg
        assert "allow_network=true" in msg

    def test_operator_opt_in_disables_refusal(self, monkeypatch):
        monkeypatch.setattr(fs_guard, "list_mounts", lambda: NFS_MOUNTS)
        monkeypatch.setenv(fs_guard.ALLOW_NETWORK_SCAN_ENV, "1")
        assert fs_guard.network_scan_refusal("/raid/data", "search_directory") is None

    def test_local_path_never_refused(self, monkeypatch):
        monkeypatch.setattr(fs_guard, "list_mounts", lambda: NFS_MOUNTS)
        monkeypatch.delenv(fs_guard.ALLOW_NETWORK_SCAN_ENV, raising=False)
        assert fs_guard.network_scan_refusal("/home/rowel", "search_directory") is None


# ── wiring into the tool implementations ────────────────────────────────────


def _no_run(*a, **kw):  # pragma: no cover - must never be reached when refused
    raise AssertionError("run_command must not be called for a refused scan")


class TestSearchDirectoryGuard:
    def test_network_scan_refused_without_running(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            fs_guard, "list_mounts", lambda: [("/", "ext4"), (str(tmp_path), "nfs4")]
        )
        monkeypatch.delenv(fs_guard.ALLOW_NETWORK_SCAN_ENV, raising=False)
        out = json.loads(
            search_directory_impl(
                directory=str(tmp_path),
                pattern="drift1104",
                file_pattern="*",
                case_sensitive=False,
                include_hidden=False,
                max_results=100,
                validate_dir_path=lambda p: p,
                run_command=_no_run,
            )
        )
        assert out["status"] == "refused"
        assert "network mount" in out["error"]

    def test_allow_network_bypasses_refusal(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fs_guard, "list_mounts", lambda: [(str(tmp_path), "nfs4")])
        calls = {}

        def fake_run(cmd, cwd=".", timeout=60):
            calls["timeout"] = timeout
            return {"stdout": "", "stderr": "", "returncode": 0, "status": "success"}

        out = json.loads(
            search_directory_impl(
                directory=str(tmp_path),
                pattern="x",
                file_pattern="*",
                case_sensitive=False,
                include_hidden=False,
                max_results=100,
                validate_dir_path=lambda p: p,
                run_command=fake_run,
                allow_network=True,
            )
        )
        assert out["status"] == "success"
        assert calls["timeout"] == 120

    def test_timeout_is_reported_not_silently_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fs_guard, "list_mounts", lambda: [])
        out = json.loads(
            search_directory_impl(
                directory=str(tmp_path),
                pattern="x",
                file_pattern="*",
                case_sensitive=False,
                include_hidden=False,
                max_results=100,
                validate_dir_path=lambda p: p,
                run_command=lambda *a, **kw: {"error": "timed out", "status": "timeout"},
            )
        )
        assert out["status"] == "timeout"
        assert "narrow" in out["error"]


class TestFindFilesGuard:
    def test_network_walk_refused(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fs_guard, "list_mounts", lambda: [(str(tmp_path), "nfs")])
        monkeypatch.delenv(fs_guard.ALLOW_NETWORK_SCAN_ENV, raising=False)
        out = json.loads(
            find_files_impl(
                directory=str(tmp_path),
                name_pattern="*.pt",
                file_type=None,
                max_depth=None,
                size_filter=None,
                modified_days=None,
                max_results=100,
                validate_dir_path=lambda p: p,
                run_command=_no_run,
            )
        )
        assert out["status"] == "refused"
