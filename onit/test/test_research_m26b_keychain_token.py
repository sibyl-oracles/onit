"""M26b: publish_to_git resolves the GitHub token from the keychain too.

A bare shell has no GITHUB_TOKEN exported; the token lives in the OS
keychain under service 'onit'. The env-only check made publish die with
"GITHUB_TOKEN not set" on exactly the box where setup had stored the
token — the user's reported failure shape.
"""
import os
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from onit.research.plan import ensure_repo_remote


def test_token_falls_back_to_keychain(tmp_path: Path, monkeypatch) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, capture_output=True)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    # get_secret answers from the keychain when the env var is absent.
    monkeypatch.setattr(
        "onit.setup.get_secret", lambda key: "tok-from-keychain" if key == "github_token" else None
    )
    import urllib.request

    calls = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout):
        calls.append(req.get_header("Authorization"))
        return Resp()

    with mock.patch.object(urllib.request, "urlopen", fake_urlopen):
        ensure_repo_remote(tmp_path, "owner/r-keychain")

    assert calls, "the GitHub API was never called"
    assert calls[0] == "token tok-from-keychain"


def test_no_token_anywhere_fails_loudly(tmp_path: Path, monkeypatch) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, capture_output=True)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr("onit.setup.get_secret", lambda key: None)
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
        ensure_repo_remote(tmp_path, "owner/r-none")
