"""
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

What a task actually did, kept.

The session file next to this one records ``{task, response, timestamp}`` —
enough to replay a conversation, and nothing a later loop can learn from.  The
tool calls, the failures, the retries and the turn-by-turn token counts are all
computed while a task runs and then dropped on the floor.  This module writes
them down.

Two record kinds share one file per session:

  ``task``    one per completed task: the trajectory, the metrics, the signals
  ``rating``  a later verdict on an earlier task, appended rather than merged

Appending is the whole storage strategy.  A rating arrives minutes after the
task it judges, from a different process (the web UI), while the agent may
still be writing; rewriting a line in place would need a lock, and losing a
trajectory to a half-finished rewrite costs more than a reader that folds
ratings in at read time.  Use :func:`read_session` to get the folded view.
"""

import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone

from ..lib.secrets import redact as _redact_secrets
from .config import recording_enabled, trajectory_dir

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

# Written into every task record so a later reader can tell how a trajectory
# was produced without guessing from which keys happen to be present.
KIND_TASK = "task"
KIND_RATING = "rating"
# Lifecycle events from the loops themselves — a tool registry loading, a skill
# being proposed, a playbook bullet promoted.  Written into the same file as the
# runs they belong to (docs/self-improvement/SELF_IMPROVEMENT_PLAN.md §4.4: one event log, two loops)
# and ignored by :func:`read_session`, which folds only ratings into tasks.
KIND_EVENT = "event"

_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")

# A session id, as the store writes it.  Used to tell a session file
# from another ".jsonl" file that happens to live in the same directory.
_UUID_NAME = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

# Long enough that two distinct argument sets colliding is not a practical
# concern, short enough to read in a terminal.
_DIGEST_CHARS = 16


def _safe_name(value: str) -> str:
    """A session id reduced to something safe to use as a file name."""
    return _UNSAFE_NAME.sub("_", str(value or "unknown"))[:96] or "unknown"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def owner_hash(owner: str | None) -> str | None:
    """Stable pseudonym for a session owner.

    The owner is an email address in web mode.  Scoping later loops per owner
    needs a key that groups the same person's sessions together; it does not
    need the address itself, and a trajectory store is read back by machinery
    rather than by the person who typed into it.
    """
    if not owner:
        return None
    return "sha256:" + hashlib.sha256(str(owner).encode("utf-8")).hexdigest()[:32]


def args_digest(arguments: dict | None) -> str:
    """Digest of a tool call's arguments, order-independent."""
    try:
        payload = json.dumps(arguments or {}, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = repr(arguments)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:_DIGEST_CHARS]


def describe_tool_call(
    name: str, arguments: dict | None, *, ok: bool, ms: int, result_chars: int, redact: bool = True
) -> dict:
    """One tool call, as it is stored.

    Argument *names* are kept either way: which parameters a model reaches for
    is most of what makes a trajectory diagnosable, and a parameter name is not
    the thing that carries a file path or a pasted credential.  The values are
    kept only when a deployment has asked for them.
    """
    record = {
        "name": name,
        "ok": bool(ok),
        "ms": int(ms),
        "result_chars": int(result_chars),
        "arg_keys": sorted(str(k) for k in (arguments or {})),
        "args_digest": args_digest(arguments),
    }
    if not redact:
        # The deployment opted into keeping values, but the guarantee that
        # nothing credential-shaped reaches disk still holds: redact the
        # values, keep the shape.  A paste that happened to be an argument is
        # the leak this exists to stop.
        record["args"] = {
            str(k): _redact_secrets(str(v)) if isinstance(v, str) else v
            for k, v in (arguments or {}).items()
        }
    return record


def _turn_view(turn: dict) -> dict:
    """One turn of a ``TurnMetrics`` sink, trimmed to what is worth storing."""
    return {
        "n": turn.get("n"),
        "prompt_tokens": turn.get("prompt_tokens", 0),
        "completion_tokens": turn.get("completion_tokens", 0),
        "finish_reason": turn.get("finish_reason"),
        "ttft_s": turn.get("ttft_s"),
        "model_s": turn.get("model_s"),
        "tool_s": turn.get("tool_s", 0.0),
        # Rich per-call records when the loop supplied them, names otherwise:
        # a turn whose tools ran through a path that predates this field still
        # says which tools ran.
        "tools": turn.get("tool_runs") or [{"name": n} for n in (turn.get("tools") or [])],
    }


def verifier_signal(metrics: dict | None) -> str | None:
    """The fact-check's verdict as a weak outcome label, or None.

    ``verify_issues`` counts the claims the checker corrected and
    ``verify_s`` the time it took; both are written by
    ``TurnMetrics.add_verification()`` (model/serving/chat.py) whenever the
    check actually ran.  The distinction matters because a zero is two
    different things: a check that ran and found nothing is evidence, a
    check that never ran is nothing.  Only the first reads as "clean".

    The label is deliberately coarse — issues/clean, not a score — because
    the checker is itself a model and can be wrong.  Downstream loops should
    rank episodes with it, not train on it as ground truth.
    """
    metrics = metrics or {}
    if not metrics.get("verify_s"):
        return None
    try:
        issues = int(metrics.get("verify_issues") or 0)
    except (TypeError, ValueError):
        return None
    return "issues" if issues > 0 else "clean"


def derive_signals(metrics: dict | None, stop_reason: str | None = None) -> dict:
    """Outcome signals that cost nothing, read off a finished run.

    None of these is a verdict on whether the answer was right.  They are the
    cheap half of the reward: a run that hit three tool errors, retried the API
    twice and truncated its answer went badly whatever the answer said.

    ``stop_reason`` comes from the run's ``RunState`` (model/serving/state.py)
    and is the one signal the metrics cannot supply: whether the loop finished
    or gave up.  It is read from that object rather than re-derived here, so
    the two records of how a run ended cannot drift apart.

    ``verifier`` reads the fact-check that runs on every answer by default
    (model/serving/verify.py), whose issue count is already in the metrics
    blob.  It is a weak label, not a verdict: "issues" means the checker
    found and corrected at least one claim, "clean" means it ran and found
    nothing.  A run the checker never reached — short answer, no evidence
    gathered, check skipped or timed out — stays None, because absence of a
    finding is not a finding (docs/self-improvement/SELF_IMPROVEMENT_PLAN.md §8 item 1).
    """
    metrics = metrics or {}
    turns = metrics.get("turns") or []
    tool_errors = 0
    for turn in turns:
        for call in turn.get("tool_runs") or []:
            if not call.get("ok", True):
                tool_errors += 1
    return {
        "tool_errors": tool_errors,
        "stop_reason": stop_reason or "",
        "retries": int(metrics.get("api_retries", 0) or 0),
        "truncations": sum(1 for t in turns if t.get("finish_reason") == "length"),
        "compactions": int(metrics.get("compactions", 0) or 0),
        # Filled in later, by a person or a verifier, via append_rating().
        "user_rating": None,
        # Read off the metrics rather than left blank: the fact-check already
        # ran, so its verdict is free.  None when the check never ran.
        "verifier": verifier_signal(metrics),
    }


def build_record(
    *,
    session_id: str,
    turn: int,
    task: str,
    response: str,
    metrics: dict | None = None,
    tools_available: list | None = None,
    owner: str | None = None,
    topic_hint: str | None = None,
    model: str | None = None,
    stop_reason: str | None = None,
    playbook_version=None,
    episodes_used: list | None = None,
    playbook_items: list | None = None,
) -> dict:
    """Assemble one task record.  Pure: writes nothing, raises nothing."""
    metrics = metrics or {}
    return {
        "schema": SCHEMA_VERSION,
        "kind": KIND_TASK,
        "session_id": session_id,
        "turn": int(turn),
        "ts": _now(),
        "owner": owner_hash(owner),
        "model": model,
        "topic_hint": topic_hint,
        # Task and response are the model-facing surfaces: a key the user
        # pasted into the task, or one the model echoed back in the answer,
        # arrives here verbatim.  The store is read back by later loops, so
        # nothing credential-shaped may reach disk.
        "task": _redact_secrets(task),
        "response": _redact_secrets(response),
        "tools_available": sorted(tools_available or []),
        "trajectory": [_turn_view(t) for t in (metrics.get("turns") or [])],
        "metrics": {k: v for k, v in metrics.items() if k != "turns"},
        "signals": derive_signals(metrics, stop_reason=stop_reason),
        # What the agent was told beyond the task itself.  Empty until the
        # loops that fill it exist; present from the start because a run
        # recorded without it cannot be compared against one recorded with it,
        # and comparing those two is the entire point of recording either.
        "learned_context": {
            "playbook_version": playbook_version,
            "episodes_used": list(episodes_used or []),
            # Which playbook bullets the run was shown.  Without these the
            # run cannot be credited or blamed for the playbook, and the
            # counters on the bullets would be guesswork.
            "playbook_items": list(playbook_items or []),
        },
    }


def session_file(session_id: str, config_data: dict | None = None) -> str:
    """Path of the trajectory file for a session."""
    return os.path.join(trajectory_dir(config_data), f"{_safe_name(session_id)}.jsonl")


def _append(path: str, record: dict) -> bool:
    """Append one JSON line.  Never raises: this is not the user's task."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        return True
    except Exception as e:  # pragma: no cover - disk full, permissions, …
        logger.debug("trajectory write failed for %s: %s", path, e)
        return False


def write_record(record: dict, config_data: dict | None = None) -> str | None:
    """Append a record to its session's file.  Returns the path, or None."""
    if not recording_enabled(config_data):
        return None
    path = session_file(record.get("session_id", ""), config_data)
    return path if _append(path, record) else None


def record_task(
    *,
    session_id: str,
    turn: int,
    task: str,
    response: str,
    config_data: dict | None = None,
    **kwargs,
) -> str | None:
    """Build and append one task record.

    The single call the agent loop makes.  Best-effort by construction: a
    trajectory that fails to write must not turn a completed task into a failed
    one, so nothing here propagates.
    """
    if not recording_enabled(config_data):
        return None
    try:
        record = build_record(
            session_id=session_id, turn=turn, task=task, response=response, **kwargs
        )
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("trajectory record build failed: %s", e)
        return None
    return write_record(record, config_data)


def append_rating(
    *,
    session_id: str,
    turn: int,
    rating,
    comment: str | None = None,
    source: str = "user",
    config_data: dict | None = None,
) -> str | None:
    """Record a verdict on an earlier task.

    ``rating`` is normalized to +1 / -1 / None so that a thumbs-up from the web
    UI, a "good" from a gateway and a 1 from a script all land as one value.
    """
    if not recording_enabled(config_data):
        return None
    record = {
        "schema": SCHEMA_VERSION,
        "kind": KIND_RATING,
        "session_id": session_id,
        "turn": int(turn),
        "ts": _now(),
        "rating": normalize_rating(rating),
        "comment": _redact_secrets((comment or "")[:2000]) or None,
        "source": source,
    }
    return write_record(record, config_data)


_POSITIVE = {"1", "+1", "up", "good", "yes", "true", "👍"}
_NEGATIVE = {"-1", "down", "bad", "no", "false", "👎"}


def normalize_rating(rating) -> int | None:
    """+1, -1 or None, from whatever spelling arrived."""
    if rating is None:
        return None
    if isinstance(rating, bool):
        return 1 if rating else -1
    if isinstance(rating, (int, float)):
        if rating > 0:
            return 1
        if rating < 0:
            return -1
        return None
    text = str(rating).strip().lower()
    if text in _POSITIVE:
        return 1
    if text in _NEGATIVE:
        return -1
    return None


def read_session(session_id: str, config_data: dict | None = None) -> list[dict]:
    """Task records for a session, with later ratings folded in.

    Ratings are stored as their own lines (see the module docstring); a reader
    that ignored them would see every ``user_rating`` as None.
    """
    path = session_file(session_id, config_data)
    tasks: list[dict] = []
    ratings: dict[int, dict] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a torn line loses one record, not the file
                if record.get("kind") == KIND_RATING:
                    ratings[record.get("turn")] = record
                elif _is_task_record(record):
                    tasks.append(record)
    except FileNotFoundError:
        return []
    except OSError as e:  # pragma: no cover - permissions
        logger.debug("trajectory read failed for %s: %s", path, e)
        return []

    for record in tasks:
        record.setdefault("session_id", session_id)
        rating = ratings.get(record.get("turn"))
        if rating:
            signals = record.setdefault("signals", {})
            signals["user_rating"] = rating.get("rating")
            if rating.get("comment"):
                signals["user_comment"] = rating["comment"]
            # Where the verdict came from: the terminal's "\rate", the web
            # UI's thumb, or a gateway.  A loop that wants to weight the
            # evidence needs to know which, and the answer is written on
            # the rating line rather than derived from it.
            if rating.get("source"):
                signals["user_rating_source"] = rating["source"]
    _label_in_place(tasks)
    return tasks


def _label_in_place(records: list) -> list:
    """Give each record the implicit label, at read time.

    The implicit signal is read off the task that *follows* one, so it
    can only be computed over a session's records together.  That is
    why this is here, in the reader, rather than in a separate pass
    that a caller might forget to run.

    It used to live in ``corpus.label_corpus``, which annotated the
    records it had in memory and returned.  Nothing wrote them back,
    and the one production caller then re-read the corpus from disk --
    so the labels were gone by the time the reflector saw the records.
    The result was a contrast with no bad side: the runs existed, the
    labels existed, and the two never met.

    Labelling on read makes the label a property of the record, which
    is what every consumer already assumed it was.
    """
    if not records:
        return records
    from .signals import label_records

    label_records(records)
    return records


def _is_task_record(record: dict) -> bool:
    """Whether a line in a session file is a recorded run.

    A session file holds three kinds of line: the task records, the
    rating lines, and the event log's own entries.  The task record is
    the one with a response - it is the only line that records
    something the agent actually said.

    The check is on the record's *shape*, not on its "kind" field
    alone.  A record written by an older build may carry no "kind" at
    all, and a derived file that lands beside the trajectories carries
    a "task" and a "turn" but no response, because it is a label, not
    a run.  Requiring a response is what separates the two.
    """
    if not isinstance(record, dict):
        return False
    kind = record.get("kind", KIND_TASK)
    if kind != KIND_TASK:
        return False
    return record.get("response") is not None


def _is_session_name(name: str) -> bool:
    """Whether a file name in the trajectory directory is a session file.

    The directory holds more than sessions: the event log is
    "loop.jsonl", and older installs left a "labels.jsonl" beside the
    trajectories.  Both end in ".jsonl", and a walk that accepted every
    one of them read the event log and the label rows back as recorded
    runs - a store of 1,022 tasks reporting 2,044.

    The name is not a reliable discriminator.  A session id is whatever
    the caller passed to ``record_task``, and the store has always
    accepted any string: the tests use "s1", and the agent uses a UUID.
    Filtering on "is it a UUID" would reject the first and quietly
    drop sessions written by anything that names its own.

    So the name is only screened for the two files the store itself
    owns, and the real test is applied to each line when the file is
    read: a task record has a response, and nothing else does.
    """
    if name in _DERIVED_NAMES:
        return False
    return True


# The files the store keeps in the trajectory directory that are not
# sessions.  Both are derived, and both are disposable.
_DERIVED_NAMES = frozenset({"loop", "labels"})


def _session_names(directory: str) -> list:
    """The session file names in a trajectory directory, sorted."""
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    return [
        n[: -len(".jsonl")]
        for n in names
        if n.endswith(".jsonl") and _is_session_name(n[: -len(".jsonl")])
    ]


def _split_membership(config_data: dict | None = None) -> dict:
    """Which records belong to which split, by id and by question.

    Two indexes, because a split is drawn from recorded *runs* but the
    corpus contains repeated *questions*: "weather today" was asked 21
    times, and those 21 runs are one question with 21 answers.  Indexing
    by id alone would put 20 of them outside the holdout, and a loop
    could then be shown the answer to the question it is about to be
    asked.  The question index is what closes that.

    The set is read once per walk, not once per record: this runs over
    the whole corpus on every filtered read.
    """
    from .eval import read_split, task_key

    split = read_split(config_data)
    by_id = set()
    by_task = set()
    for bucket, name in (("holdout", "holdout"), ("dev", "dev")):
        for item in split.get(name) or []:
            item_id = item.get("id")
            if item_id:
                by_id.add((bucket, str(item_id)))
            key = task_key(item.get("task") or "")
            if key:
                by_task.add((bucket, key))
    return {"by_id": by_id, "by_task": by_task}


def _record_split(record: dict, membership: dict) -> str | None:
    """Which split a record belongs to, by id first and question second.

    The question is the fallback for the reason above: a record that
    asked a holdout question is a holdout record whatever its own id
    says.
    """
    record_id = "%s#%s" % (record.get("session_id", "?"), record.get("turn", "?"))
    for bucket, member in membership["by_id"]:
        if member == record_id:
            return bucket
    from .eval import task_key

    key = task_key(record.get("task") or "")
    if key:
        for bucket, member in membership["by_task"]:
            if member == key:
                return bucket
    return None


def iter_records(
    config_data: dict | None = None,
    *,
    owner: str | None = None,
    model: str | None = None,
    split: str | None = None,
    exclude_holdout: bool = False,
):
    """Every task record on disk, oldest session file first.

    The entry point for the loops that come after this one — reflection,
    skill mining, holdout construction.

    ``owner`` scopes the result to one session owner (the hashed pseudonym
    ``owner_hash()`` produces, or None for owner-less records).  ``model``
    scopes it to one model.

    Both filters exist because the corpus is neither single-tenant nor
    single-model: twelve models are represented, and in web mode each
    session carries its owner's hash.  A loop that reads *every* record and
    then filters afterwards still has read another tenant's data, so the
    filter is here, at the point the record is produced, rather than
    downstream.

    The default is unfiltered, and that is deliberate: this function is also
    what ``onit learn`` reports on, and a status report that hid another
    tenant's tasks would be lying about what is on disk.  Every *retrieval*
    path passes an explicit filter; the reporting path does not.
    """
    directory = trajectory_dir(config_data)
    # The split membership is resolved once, before the walk.  Resolving it
    # per record would re-read the split file a thousand times over a
    # thousand-record corpus, and the split does not change mid-walk.
    membership = None
    if split or exclude_holdout:
        membership = _split_membership(config_data)
    for name in _session_names(directory):
        for record in read_session(name, config_data):
            if owner is not None and record.get("owner") != owner:
                continue
            if model is not None and record.get("model") != model:
                continue
            if membership is not None:
                bucket = _record_split(record, membership)
                if exclude_holdout and bucket == "holdout":
                    continue
                if split and bucket != split:
                    continue
            yield record
