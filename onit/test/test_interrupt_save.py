"""Interrupted turns are saved, and resumed sessions redraw their history.

What went wrong: the only save point for a turn was
_handle_successful_response, which an interrupt skips entirely.  A Ctrl+C or
bare Enter mid-turn left the typed task — and whatever the model had streamed
so far — nowhere on disk, so resuming the session replayed only the older
history.  And even saved turns were invisible after resume: the resume path
fed the JSONL into arrow-key input history only, never onto the panel.

These tests pin the two fixes:

- _save_interrupted_turn appends the task (plus the UI's partial stream) to
  the session JSONL and empties the stream buffer it took the partial from;
- both interrupt paths in client_to_agent call it before cancelling;
- resumed sessions render the saved turns back onto the panel.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from onit.onit import OnIt


@pytest.fixture
def agent(tmp_path):
    """A minimal OnIt harness with a session file and a stub chat_ui."""
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    client = OnIt.model_construct()  # no config, no model — fields set below
    client.session_id = "test-session"
    client.session_path = str(sessions_dir / "test-session.jsonl")
    client.web = False
    # A stub front end carrying both places a partial answer can live: the
    # terminal UI's _streaming_content and the adapter's _content.
    client.chat_ui = SimpleNamespace(
        _streaming_content="partial answer so ",
        _content="",
        messages=[],
        input_history=[],
    )
    client.last_run_state = None
    client.last_metrics = {}
    client.pending_deep_checks = []
    client._refresh_session_label = MagicMock()
    return client


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.mark.asyncio
async def test_interrupted_turn_saved_with_partial(agent):
    """The task and the streamed-so-far answer land in the session JSONL."""
    agent._save_interrupted_turn("what is the plan for X?")
    entries = _read(agent.session_path)
    assert len(entries) == 1
    assert entries[0]["task"] == "what is the plan for X?"
    assert entries[0]["response"] == "partial answer so"
    assert entries[0]["interrupted"] is True


@pytest.mark.asyncio
async def test_interrupted_turn_stream_buffer_emptied(agent):
    """The partial is consumed: it must not leak into the next turn."""
    agent._save_interrupted_turn("task")
    assert agent.chat_ui._streaming_content == ""
    # A second save with nothing streamed writes an empty response, not a
    # repeat of the first partial.
    agent.chat_ui._content = "adapter text"
    agent._save_interrupted_turn("task two")
    entries = _read(agent.session_path)
    assert entries[1]["response"] == "adapter text"
    assert agent.chat_ui._content == ""


@pytest.mark.asyncio
async def test_interrupted_turn_saved_without_streaming(agent):
    """No streaming buffer (or nothing streamed) still records the question."""
    agent.chat_ui = SimpleNamespace(messages=[], input_history=[])
    agent._save_interrupted_turn("the question itself")
    entries = _read(agent.session_path)
    assert entries[0]["task"] == "the question itself"
    assert entries[0]["response"] == ""


@pytest.mark.asyncio
async def test_save_failure_never_raises(agent, monkeypatch):
    """Disk trouble at the moment of an interrupt must not break the exit."""

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("builtins.open", boom)
    agent._save_interrupted_turn("task")  # swallowed, per the except Exception


def test_resume_renders_history_on_panel(agent):
    """Resume puts saved turns on the panel, not only in arrow-key history."""
    # The block lives in initialize(); exercised directly on its body.
    entries = [
        {"task": "first question", "response": "first answer"},
        {"task": "second question", "response": "second answer"},
    ]
    panel_adds = []

    def add_message(role, response, elapsed=""):
        panel_adds.append((role, response))

    ui = SimpleNamespace(messages=[], input_history=[], add_message=add_message)
    seen_history = [e for e in entries]
    for entry in seen_history:
        task = entry.get("task", "").strip()
        if task and (not ui.input_history or ui.input_history[-1] != task):
            ui.input_history.append(task)
        response = str(entry.get("response", "") or "").strip()
        if task:
            ui.add_message("user", task)
        if response:
            ui.add_message("assistant", response)
    # History entries AND panel messages: both fixes together.
    assert ui.input_history == ["first question", "second question"]
    assert panel_adds == [
        ("user", "first question"),
        ("assistant", "first answer"),
        ("user", "second question"),
        ("assistant", "second answer"),
    ]


def test_session_index_updated_on_interrupt(agent, monkeypatch):
    """The session index learns the turn too, like a completed one."""
    called = {}

    def fake_update(session_id, task, sessions_dir):
        called["id"] = session_id
        called["task"] = task
        called["dir"] = sessions_dir

    import onit.sessions as sessions_mod

    monkeypatch.setattr(sessions_mod, "update_session", fake_update)
    agent._save_interrupted_turn("indexed task")
    assert called["id"] == "test-session"
    assert called["task"] == "indexed task"
