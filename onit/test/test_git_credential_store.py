# Copyright 2025 Rowel Atienza. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The agent's git credential path must never route through ~/.git-credentials.

A token in that file (written by git's ``store`` helper at some earlier point)
authenticates pushes with no prompt and no keychain involvement — which is how
a chat once recorded a push made "with your login".  The sandbox env now
neutralizes the store helper whenever one is configured.
"""

import os
import subprocess
from unittest import mock

import pytest

from onit.mcp.servers.tasks.os.bash.mcp_server import _disable_git_credential_store


@pytest.fixture
def git_config_helper():
    """Write a gitconfig declaring a helper, pointed at by HOME."""

    def _setup(helper_line: str, home: str):
        with open(os.path.join(home, ".gitconfig"), "w") as f:
            f.write(helper_line)

    return _setup


def test_no_store_helper_leaves_env_alone(tmp_path):
    env = {}
    with mock.patch.dict(os.environ, {"HOME": str(tmp_path)}):
        _disable_git_credential_store(env)
    assert "GIT_CONFIG_COUNT" not in env


def test_store_helper_is_neutralized(tmp_path):
    home = str(tmp_path)
    (tmp_path / ".gitconfig").write_text("[credential]\n\thelper = store\n")
    with mock.patch.dict(os.environ, {"HOME": home}):
        env = {}
        _disable_git_credential_store(env)
    assert env.get("ONIT_GIT_STORE_DISABLED") == "1"
    count = int(env["GIT_CONFIG_COUNT"])
    keys = [env[f"GIT_CONFIG_KEY_{i}"] for i in range(count)]
    values = [env[f"GIT_CONFIG_VALUE_{i}"] for i in range(count)]
    assert "credential.helper" in keys
    # The empty helper is the last one: it wins.
    helper_values = [v for k, v in zip(keys, values) if k == "credential.helper"]
    assert helper_values[-1] == ""


def test_store_helper_in_container_restores_onit_github(tmp_path):
    home = str(tmp_path)
    (tmp_path / ".gitconfig").write_text("[credential]\n\thelper = store\n")
    with (
        mock.patch.dict(os.environ, {"HOME": home}),
        mock.patch("os.path.exists", lambda p: p == "/usr/local/bin/git-credential-onit-github"),
    ):
        env = {}
        _disable_git_credential_store(env)
    count = int(env["GIT_CONFIG_COUNT"])
    pairs = [(env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"]) for i in range(count)]
    assert pairs[-1] == ("credential.helper", "onit-github")


def test_real_git_credential_fill_ignores_git_credentials_file(tmp_path):
    """End to end: with the override applied, git's credential machinery never
    reads ~/.git-credentials — the file that once supplied a push token."""
    home = str(tmp_path)
    (tmp_path / ".gitconfig").write_text(
        '[credential]\n\thelper = store\n[credential "https://github.com"]\n\tusername = rowel\n'
    )
    (tmp_path / ".git-credentials").write_text("https://rowel:ghp_faketoken123456@github.com\n")
    env = dict(os.environ)
    env["HOME"] = home
    # The override _disable_git_credential_store applies when a store helper
    # is configured: clear the helper list (nothing else configured here).
    env.update(
        {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "credential.helper",
            "GIT_CONFIG_VALUE_0": "",
        }
    )
    out = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
    )
    assert "ghp_faketoken123456" not in out.stdout
    # And for contrast: without the override, the store file *is* consulted.
    plain = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n",
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": home},
        timeout=10,
    )
    assert "ghp_faketoken123456" in plain.stdout
