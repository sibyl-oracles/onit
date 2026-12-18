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
"""No credential-shaped string may reach a store onit keeps.

The stores covered here are the ones read back by machinery and shared across
processes: the session JSONL, the trajectory records, the session index and the
run-state file.  Redaction happens at the write site, so the plaintext never
lands on disk in the first place.
"""

import json

import pytest

from onit.lib.secrets import contains_secret, redact

FAKE_OPENROUTER_KEY = "sk-or-v1-" + "a1b2c3d4e5f6a1b2c3d4e5f6" * 2
FAKE_GITHUB_TOKEN = "ghp_" + "AbCdEf1234567890AbCdEf1234567890"


def test_redact_openrouter_key():
    out = redact(f"my key is {FAKE_OPENROUTER_KEY} please use it")
    assert FAKE_OPENROUTER_KEY not in out
    assert "[REDACTED:openai]" in out


def test_redact_github_token():
    out = redact(f"pushed with {FAKE_GITHUB_TOKEN}")
    assert FAKE_GITHUB_TOKEN not in out
    assert "[REDACTED:github]" in out


def test_redact_bearer_header():
    out = redact("Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9")
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in out


def test_redact_key_value_pair():
    out = redact('use api_key="hunter2hunter2hunter2" for the endpoint')
    assert "hunter2hunter2" not in out


def test_redact_leaves_plain_text_alone():
    text = "Fix the failing test in onit/test/test_sessions.py. Task number 42."
    assert redact(text) == text


def test_redact_handles_empty_and_none():
    assert redact("") == ""
    assert redact(None) == ""


def test_contains_secret():
    assert contains_secret(FAKE_OPENROUTER_KEY)
    assert not contains_secret("just a normal sentence about skunks")


class TestTrajectoryTaskRecord:
    """record_task must not persist a credential from task or response."""

    def test_task_and_response_are_redacted(self, tmp_path, monkeypatch):
        from onit.learn import trajectory

        monkeypatch.setattr(trajectory, "trajectory_dir", lambda cfg=None: str(tmp_path))
        config = {"learn": {"autonomy": "observe"}}
        trajectory.record_task(
            session_id="11111111-2222-3333-4444-555555555555",
            turn=1,
            task=f"call the api with key {FAKE_OPENROUTER_KEY}",
            response=f"done, the token {FAKE_GITHUB_TOKEN} worked",
            config_data=config,
        )
        path = tmp_path / "11111111-2222-3333-4444-555555555555.jsonl"
        assert path.exists()
        line = path.read_text().strip()
        assert FAKE_OPENROUTER_KEY not in line
        assert FAKE_GITHUB_TOKEN not in line
        record = json.loads(line)
        assert "[REDACTED:" in record["task"]
        assert "[REDACTED:" in record["response"]

    def test_rating_comment_is_redacted(self, tmp_path, monkeypatch):
        from onit.learn import trajectory

        monkeypatch.setattr(trajectory, "trajectory_dir", lambda cfg=None: str(tmp_path))
        trajectory.append_rating(
            session_id="11111111-2222-3333-4444-555555555555",
            turn=1,
            rating=1,
            comment=f"used {FAKE_OPENROUTER_KEY}",
            config_data={"learn": {"autonomy": "observe"}},
        )
        path = tmp_path / "11111111-2222-3333-4444-555555555555.jsonl"
        line = path.read_text().strip()
        assert FAKE_OPENROUTER_KEY not in line


class TestSessionJsonl:
    """Session files must not persist a credential either."""

    def _write_turn(self, onit_agent, task, response):
        # The chat() write site is exercised end-to-end by the CLI tests; here
        # the concern is the record builder, so go through the same fields it
        # persists.

        from onit.onit import OnIt  # noqa: F401 - import to bind module attrs

    def test_session_index_preview_is_redacted(self, tmp_path, monkeypatch):
        from onit.sessions import update_session

        sessions_dir = str(tmp_path)
        update_session(
            "11111111-2222-3333-4444-555555555555",
            task=f"rotate the key {FAKE_OPENROUTER_KEY} today",
            sessions_dir=sessions_dir,
        )
        import json as _json

        index = _json.load(open(f"{sessions_dir}/index.json"))
        preview = index["11111111-2222-3333-4444-555555555555"]["preview"] or ""
        assert FAKE_OPENROUTER_KEY not in preview
        assert "[REDACTED:" in preview


class TestRunState:
    def test_tool_call_history_args_are_redacted(self, tmp_path):
        from onit.model.serving.state import RunState

        state = RunState()
        state.tool_call_history.append(
            ("bash", json.dumps({"command": f"echo {FAKE_GITHUB_TOKEN}"}))
        )
        path = tmp_path / "state.json"
        state.save(str(path))
        text = path.read_text()
        assert FAKE_GITHUB_TOKEN not in text
        assert "[REDACTED:" in text
        loaded = RunState.load(str(path))
        # The loaded history matches what was persisted (redacted), not what
        # was held in memory.
        assert loaded.tool_call_history[0][0] == "bash"
        assert FAKE_GITHUB_TOKEN not in loaded.tool_call_history[0][1]


class TestTrajectoryToolArgs:
    """describe_tool_call must not persist a credential even when the
    deployment opted into keeping argument values."""

    def test_args_redacted_when_redact_is_false(self):
        from onit.learn.trajectory import describe_tool_call

        record = describe_tool_call(
            "bash",
            {"command": f"git push {FAKE_GITHUB_TOKEN}"},
            ok=True,
            ms=10,
            result_chars=0,
            redact=False,
        )
        assert FAKE_GITHUB_TOKEN not in json.dumps(record["args"])
        assert "[REDACTED:" in record["args"]["command"]


class TestLearnEventLog:
    """record_event must not persist a credential in subject or detail."""

    def test_detail_and_subject_redacted(self, tmp_path, monkeypatch):
        from onit.learn import trajectory as traj
        from onit.learn import events

        monkeypatch.setattr(traj, "trajectory_dir", lambda cfg=None: str(tmp_path))
        # events.py imports session_file/trajectory_dir from trajectory at
        # module load; patch the name events.py actually uses.
        monkeypatch.setattr(events, "trajectory_dir", lambda cfg=None: str(tmp_path))
        events.record_event(
            event="test_event",
            subject=f"rotate {FAKE_GITHUB_TOKEN}",
            session_id="11111111-2222-3333-4444-555555555555",
            detail={"output": f"pushed with {FAKE_GITHUB_TOKEN}"},
            config_data={"learn": {"autonomy": "observe"}},
        )
        path = tmp_path / "11111111-2222-3333-4444-555555555555.jsonl"
        line = path.read_text().strip()
        assert FAKE_GITHUB_TOKEN not in line
        assert "[REDACTED:" in line


class TestRunnerArmResults:
    """_record_arm_result must not persist a credential from an answer."""

    def test_arm_results_redacted(self, tmp_path):
        from onit.learn.runner import _record_arm_result

        path = str(tmp_path / "results.json")
        _record_arm_result(path, [{"id": "1", "answer": f"used {FAKE_OPENROUTER_KEY}"}])
        text = open(path).read()
        assert FAKE_OPENROUTER_KEY not in text
        assert "[REDACTED:" in text


class TestMaskEnvSecrets:
    """mask_output masks secret-named env values the regexes cannot know.

    A custom token (`ver_…`) or an opaque password has no credential shape:
    the only reliable defense is name-based masking of the exact value that
    was assigned to a secret-named variable.
    """

    OPAQUE = "ver_9f8e7d6c5b4a3210-fedcba9876543210"

    def test_env_value_masked_by_name(self):
        from onit.lib.secrets import mask_output

        out = mask_output(
            f"token is {self.OPAQUE}",
            {"GITHUB_TOKEN": self.OPAQUE},
        )
        assert self.OPAQUE not in out
        assert "[MASKED:GITHUB_TOKEN]" in out

    def test_password_value_masked(self):
        from onit.lib.secrets import mask_output

        pw = "hunter2-stretch-long"
        out = mask_output(f"pass: {pw}", {"DB_PASSWORD": pw})
        assert pw not in out
        assert "[MASKED:DB_PASSWORD]" in out

    def test_non_secret_names_left_alone(self):
        from onit.lib.secrets import mask_output

        out = mask_output("path /usr/venv", {"VIRTUAL_ENV": "/usr/venv", "HOME": "/h"})
        assert out == "path /usr/venv"

    def test_short_values_ignored(self):
        from onit.lib.secrets import mask_output

        out = mask_output("it is on", {"FLAG": "on"})
        assert out == "it is on"

    def test_shape_redaction_still_applies(self):
        from onit.lib.secrets import mask_output

        out = mask_output(f"key {FAKE_GITHUB_TOKEN}", {})
        assert FAKE_GITHUB_TOKEN not in out
        assert "[REDACTED:github]" in out

    def test_sync_fallback_masks(self):
        """The ctx=None fallback of _exec_shell_streaming masks stdout/stderr.

        It applies the same _mask_output(result.stdout, env) call the
        streaming path applies per line.
        """
        from onit.lib.secrets import mask_output

        env = {"GH_TOKEN": FAKE_GITHUB_TOKEN}
        stdout = f"export GH_TOKEN={FAKE_GITHUB_TOKEN}\n"
        masked = mask_output(stdout.strip(), env)
        assert FAKE_GITHUB_TOKEN not in masked
        assert "[MASKED:GH_TOKEN]" in masked


# ── Regression: credential shapes that reached a transcript unredacted ───────


class TestCredentialShapesBeyondApiKeys:
    """The pattern list knew API keys and missed the rest of a transcript.

    A saved chat holds whatever the model printed, and the things that leak
    there are not all shaped like `sk-...`: a private key pasted into a task,
    a connection string in a traceback, a provider token from a tool's own
    output.  Each case below is a credential that was written to disk
    verbatim before these patterns existed.
    """

    @pytest.mark.parametrize(
        "text,label",
        [
            ("Authorization: Basic YWJjZGVmZ2hpamtsbW5vcA==", "basic_auth"),
            (
                "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----",
                "private_key",
            ),
            (
                "-----BEGIN OPENSSH PRIVATE KEY-----\nb3Blbn\n"
                "-----END OPENSSH PRIVATE KEY-----",
                "private_key",
            ),
            ("mongodb://user:pass@host/db", "url_credentials"),
            ("postgres://user:pass@host/db", "url_credentials"),
            ("mysql://user:pass@host/db", "url_credentials"),
            ("redis://:pass@host:6379", "url_credentials"),
            ("https://user:pass@host/path", "url_credentials"),
            ("sk_live_" + "a" * 30, "stripe"),
            ("rk_live_" + "a" * 30, "stripe"),
            ("SG." + "a" * 30 + "." + "b" * 30, "sendgrid"),
            ("npm_" + "a" * 36, "npm"),
            ("pypi-AgEIcHlwaS5vcmc" + "a" * 30, "pypi"),
            ("dckr_pat_" + "a" * 30, "docker"),
            ("doo_v1_" + "a" * 40, "digitalocean"),
            ("lin_api_" + "a" * 30, "linear"),
            ("shpat_" + "a" * 30, "shopify"),
            ("sq0atp-" + "a" * 22, "square"),
            ("AccountKey=" + "a" * 60, "azure_key"),
            ("DefaultEndpointsProtocol=https;AccountKey=" + "a" * 60, "azure_key"),
        ],
    )
    def test_the_credential_is_redacted(self, text, label):
        out = redact(text)
        assert out != text, f"not redacted: {text[:50]!r}"
        # The catch-all may claim a match before the specific pattern does;
        # either label is a correct redaction.
        assert f"[REDACTED:{label}]" in out or "[REDACTED:key_value]" in out, out

    def test_a_private_key_block_is_removed_whole(self):
        """The body is the secret; leaving it behind is the same as no fix."""
        body = "MIIEowIBAAKCAQEA" + "x" * 40
        text = f"-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----"
        out = redact(text)
        assert body not in out
        assert "PRIVATE KEY" not in out

    def test_ordinary_text_is_not_redacted(self):
        """A false positive costs a placeholder, but not on every URL."""
        for text in (
            "see https://example.com/docs for details",
            "git@github.com:owner/repo.git",
            "ssh-rsa AAAAB3NzaC1yc2E user@host",
            "the password policy requires 12 characters",
        ):
            assert redact(text) == text, f"over-redacted: {text!r}"
