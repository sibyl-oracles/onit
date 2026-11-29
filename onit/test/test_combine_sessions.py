"""Tests for `onit sessions --combine`."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from onit.sessions import (  # noqa: E402
    _index_path,
    register_session,
    resolve_session,
)


@pytest.fixture
def sdir(tmp_path):
    return str(tmp_path / "sessions")


def _make(sdir, sid, tag, tasks):
    os.makedirs(sdir, exist_ok=True)
    path = os.path.join(sdir, f"{sid}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps({"task": t}) + "\n")
    register_session(sid, sessions_dir=sdir, tag=tag)


def test_combine_basic(sdir):
    for sid, tag, tasks in (
        ("id1", "reward", ["first task", "second task"]),
        ("id2", "reward-2", ["third task"]),
        ("id3", "reward-3", ["fourth task"]),
    ):
        _make(sdir, sid, tag, tasks)
    from onit.cli import _combine_sessions

    code = _combine_sessions(["reward", "reward-2", "reward-3"], "reward", sdir, assume_yes=True)
    assert code == 0
    # Merged file holds every turn in the order the identifiers were typed.
    path = os.path.join(sdir, "id1.jsonl")
    with open(path, encoding="utf-8") as f:
        tasks = [json.loads(line)["task"] for line in f if line.strip()]
    assert tasks == ["first task", "second task", "third task", "fourth task"]
    # The donors are gone -- file and index entry both.
    assert "id2" not in json.load(open(_index_path(sdir), encoding="utf-8"))
    assert "id3" not in json.load(open(_index_path(sdir), encoding="utf-8"))
    assert not os.path.exists(os.path.join(sdir, "id2.jsonl"))
    assert not os.path.exists(os.path.join(sdir, "id3.jsonl"))
    index = json.load(open(_index_path(sdir), encoding="utf-8"))
    assert set(index) == {"id1"}
    assert index["id1"]["turns"] == 4


def test_combine_updates_index_metadata(sdir):
    _make(sdir, "id1", "reward", ["one"])
    _make(sdir, "id2", "reward-2", ["two", "three"])
    from onit.cli import _combine_sessions

    code = _combine_sessions(["reward", "reward-2"], "reward", sdir, assume_yes=True)
    assert code == 0
    index = json.load(open(_index_path(sdir), encoding="utf-8"))
    assert index["id1"]["turns"] == 3
    assert set(index) == {"id1"}


def test_combine_asks_before_deleting(sdir, monkeypatch):
    _make(sdir, "id1", "reward", ["one"])
    _make(sdir, "id2", "reward-2", ["two"])
    from onit.cli import _combine_sessions

    answers = iter(["no"])
    monkeypatch.setattr("builtins.input", lambda *a: next(answers))
    code = _combine_sessions(["reward", "reward-2"], "reward", sdir)
    assert code == 0
    # Nothing was touched.
    assert "id2" in json.load(open(_index_path(sdir), encoding="utf-8"))
    with open(os.path.join(sdir, "id2.jsonl"), encoding="utf-8") as f:
        assert json.loads(f.readline())["task"] == "two"


def test_combine_duplicate_rows_refused(sdir, capsys):
    _make(sdir, "id1", "reward", ["one"])
    from onit.cli import _combine_sessions

    code = _combine_sessions(["reward", "reward"], "reward", sdir, assume_yes=True)
    assert code == 1
    assert "same session" in capsys.readouterr().err


def test_combine_target_not_in_sources_refused(sdir, capsys):
    _make(sdir, "id1", "reward", ["one"])
    _make(sdir, "id2", "other", ["two"])
    from onit.cli import _combine_sessions

    code = _combine_sessions(["reward"], "other", sdir, assume_yes=True)
    assert code == 1
    assert "one of the sessions" in capsys.readouterr().err


def test_combine_missing_identifier_refused(sdir, capsys):
    _make(sdir, "id1", "reward", ["one"])
    from onit.cli import _combine_sessions

    code = _combine_sessions(["reward", "no-such"], "reward", sdir, assume_yes=True)
    assert code == 1
    assert "no session matches 'no-such'" in capsys.readouterr().err


def test_combine_empty_name_refused(sdir, capsys):
    _make(sdir, "id1", "reward", ["one"])
    from onit.cli import _combine_sessions

    code = _combine_sessions(["reward"], "  ", sdir, assume_yes=True)
    assert code == 1
    assert "cannot be empty" in capsys.readouterr().err


def test_combine_dry_run(sdir, capsys):
    _make(sdir, "id1", "reward", ["one"])
    _make(sdir, "id2", "reward-2", ["two"])
    from onit.cli import _combine_sessions

    code = _combine_sessions(["reward", "reward-2"], "reward", sdir, assume_yes=True, dry_run=True)
    assert code == 0
    assert resolve_session("reward-2", sessions_dir=sdir) is not None
    with open(os.path.join(sdir, "id2.jsonl"), encoding="utf-8") as f:
        assert json.loads(f.readline())["task"] == "two"
    assert "Would merge" in capsys.readouterr().out


def test_combine_preserves_sidecars(sdir):
    # The emails sidecar of a merged session survives the combine, since it
    # belongs to a conversation that still exists under the surviving id.
    _make(sdir, "id1", "reward", ["one"])
    _make(sdir, "id2", "reward-2", ["two"])
    for sid in ("id1", "id2"):
        with open(os.path.join(sdir, f"{sid}.emails.json"), "w") as f:
            f.write("[]")
    from onit.cli import _combine_sessions

    code = _combine_sessions(["reward", "reward-2"], "reward", sdir, assume_yes=True)
    assert code == 0
    assert os.path.exists(os.path.join(sdir, "id1.emails.json"))
    assert not os.path.exists(os.path.join(sdir, "id2.emails.json"))


def test_combine_row_numbers_work(sdir):
    _make(sdir, "id1", "reward", ["one"])
    _make(sdir, "id2", "reward-2", ["two"])
    from onit.cli import _combine_sessions

    # Rows are numbered by recency, so id2 (registered last) is row 1.
    code = _combine_sessions(["1", "2"], "1", sdir, assume_yes=True)
    assert code == 0
    index = json.load(open(_index_path(sdir), encoding="utf-8"))
    assert set(index) == {"id2"}
    path = os.path.join(sdir, "id2.jsonl")
    with open(path, encoding="utf-8") as f:
        tasks = [json.loads(line)["task"] for line in f if line.strip()]
    assert tasks == ["two", "one"]  # target's turns first, then the donor's
