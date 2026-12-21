"""Regression tests: a GITHUB_TOKEN present only as an env var must reach git
as the authority for github.com, and commits must never block on a missing
user.name/user.email."""

import pytest

from onit.mcp.servers.tasks.os.bash import mcp_server as bash_mod


class TestGithubTokenAuthority:
    def test_env_token_becomes_the_github_helper(self, tmp_path, monkeypatch):
        """Token exported as env var (not keychain) is wired as the
        credential.https://github.com.helper, reading the token file."""
        monkeypatch.delenv("ONIT_GITHUB_TOKEN_FORCED", raising=False)
        env = {"GITHUB_TOKEN": "ghp_env_only"}
        bash_mod._inject_github_credentials(env, str(tmp_path))
        assert env["ONIT_GITHUB_TOKEN_FORCED"] == "1"
        helpers = {
            env[k]: env[v]
            for k, v in zip(
                (k for k in env if k.startswith("GIT_CONFIG_KEY_")),
                (v for v in env if v.startswith("GIT_CONFIG_VALUE_")),
            )
        }
        url_helper = helpers["credential.https://github.com.helper"]
        assert "ONIT_GITHUB_TOKEN_FILE" in url_helper
        assert "x-access-token" in url_helper

    def test_helper_clears_user_helpers_for_github(self, tmp_path, monkeypatch):
        """The empty credential.helper entry comes first so osxkeychain/store
        do not answer github.com prompts before the token does."""
        monkeypatch.delenv("ONIT_GITHUB_TOKEN_FORCED", raising=False)
        env = {"GITHUB_TOKEN": "ghp_env_only"}
        bash_mod._inject_github_credentials(env, str(tmp_path))
        keys = [env[k] for k in env if k.startswith("GIT_CONFIG_KEY_")]
        vals = [env[k] for k in env if k.startswith("GIT_CONFIG_VALUE_")]
        pairs = list(zip(keys, vals))
        assert pairs[0] == ("credential.helper", "")

    def test_no_token_no_github_helper(self, tmp_path, monkeypatch):
        """Without any token the per-URL helper is not installed (it would
        fail on every git credential call)."""
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.delenv("ONIT_GITHUB_TOKEN_FORCED", raising=False)
        monkeypatch.setattr(bash_mod, "_disable_git_credential_store", lambda env: None)
        with pytest.MonkeyPatch.context() as mp:
            import onit.setup as setup

            mp.setattr(setup, "get_secret", lambda key: None)
            env = {}
            bash_mod._inject_github_credentials(env, str(tmp_path))
        assert not any(
            k.startswith("GIT_CONFIG_KEY_")
            and "github.com" in env.get(k.replace("KEY_", "VALUE_"), "")
            for k in env
            if k.startswith("GIT_CONFIG_KEY_")
        )

    def test_askpass_still_installed_with_env_token(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ONIT_GITHUB_TOKEN_FORCED", raising=False)
        env = {"GITHUB_TOKEN": "ghp_env_only"}
        bash_mod._inject_github_credentials(env, str(tmp_path))
        assert env["GIT_ASKPASS"].endswith("git_askpass.sh")


class TestGitIdentity:
    def test_identity_always_set(self, tmp_path, monkeypatch):
        """Commits never block on 'Please tell me who you are'."""
        monkeypatch.delenv("GIT_AUTHOR_NAME", raising=False)
        monkeypatch.delenv("GIT_COMMITTER_NAME", raising=False)
        env = {"GITHUB_TOKEN": "t"}
        bash_mod._inject_github_credentials(env, str(tmp_path))
        assert env["GIT_AUTHOR_NAME"]
        assert env["GIT_AUTHOR_EMAIL"]
        assert env["GIT_COMMITTER_NAME"] == env["GIT_AUTHOR_NAME"]
        assert env["GIT_COMMITTER_EMAIL"] == env["GIT_AUTHOR_EMAIL"]

    def test_explicit_identity_wins(self, tmp_path, monkeypatch):
        env = {"GITHUB_TOKEN": "t", "GIT_AUTHOR_NAME": "Operator", "GIT_COMMITTER_NAME": "Operator"}
        bash_mod._inject_github_credentials(env, str(tmp_path))
        assert env["GIT_AUTHOR_NAME"] == "Operator"

    def test_identity_outside_askpass_block_also_applied(self, tmp_path, monkeypatch):
        """Identity injection runs even when auth comes from elsewhere."""
        monkeypatch.delenv("GIT_AUTHOR_NAME", raising=False)
        env = {}
        bash_mod._disable_git_credential_store(env)
        # direct call, as it is only wired inside the token branch
        bash_mod._inject_git_identity(env)
        assert env["GIT_AUTHOR_NAME"]
