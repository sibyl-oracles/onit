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

OnIt: An agent harness for task automation and assistance.

"""

import asyncio
import os
import re
import sys
import threading
import time

if sys.platform != "win32":
    import select
    import termios
else:  # the enter-to-interrupt watcher is a POSIX tty facility
    select = None  # type: ignore[assignment]
    termios = None  # type: ignore[assignment]

import yaml
import json
import uuid

from pathlib import Path
from typing import Union, Any
from urllib.parse import urlparse
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr
from fastmcp import Client

import logging
import warnings

warnings.filterwarnings("ignore", message="Pydantic serializer warnings:.*")

logger = logging.getLogger(__name__)

# Suppress noisy HTTP request logs from httpx/httpcore (used by FastMCP client)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

from .lib.tools import discover_tools, register_stdio_servers, apply_default_mcp_servers
from .type.tools import _transport_for
from .lib.text import remove_tags
from .mcp.prompts.prompts import DEFAULT_MAX_DOCUMENTS, build_assistant_instruction
from .lib.files import has_code_files
from .lib.secrets import redact as _redact_secrets
from .contract.protocol import ChatUIProtocol
from .contract.settings import UISettings
from .model.serving.chat import (
    chat,
    decode_rate,
    summarize_metrics,
    DEFAULT_MAX_TOKENS,
    DEFAULT_THINK,
)
from .model.serving.state import RunState, state_path_for
from .model.serving.balancer import DEFAULT_PRIORITY, LoadBalancer, ServerEndpoint

AGENT_CURSOR = "OnIt"
USER_CURSOR = "You"

# Whole-run failover attempts across the load balancer, on top of the
# transport retries chat() itself does inside a turn.  One initial attempt
# plus one failover: a second endpoint is the redundancy the balancer
# provides, and a third round against the same struggling servers only
# multiplies the wait (chat() has already retried each turn 3x by then).
MAX_FAILOVER_ATTEMPTS = 2

# Names the balancer itself generates ("server1", "manual"): not account
# labels, so they must not select a labeled key slot.
_GENERATED_ENDPOINT_NAME = re.compile(r"^(server\d+|manual\d*)$")


def _account_label(endpoint) -> str | None:
    """The account label an endpoint's key is looked up under, or None.

    A label is only ever a name a user gave an endpoint entry -- a generated
    one is bookkeeping, not an account, and looking a key up under it would
    hide the per-URL key a plain install stores.
    """
    name = str(getattr(endpoint, "name", "") or "").strip()
    return None if not name or _GENERATED_ENDPOINT_NAME.match(name) else name


# ``serving:`` keys forwarded to chat() only when the config sets them, so
# chat()'s own default stays the single place each one is defined.
SERVING_PASSTHROUGH = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
    "num_ctx",
    "think_tool_turns",
    # Loop policy — the ceilings on the ways the agent loop
    # can fail to terminate.  Defaults live in chat().
    "max_chat_iterations",
    "max_repeated_tool_calls",
    "max_api_retries",
    "max_planning_continuations",
    "max_ack_continuations",
    "max_final_continuations",
    "max_repetition_continuations",
    "max_repeat_recoveries",
    "max_nudge_decline_recoveries",
    # Fact-checking the finished answer.  Defaults live in
    # chat(): `verify_answers: false` turns it off,
    # `verify_timeout_s` caps what the user waits for, and
    # the rest govern the check that keeps going behind the
    # answer once it has been handed over.
    "verify_answers",
    "verify_max_tool_turns",
    "verify_timeout_s",
    "verify_background",
    "verify_trusted_domains",
    # The harness's own tools — context_status and the note
    # scratchpad.  Off turns them off everywhere: the prompt
    # block below is gated on the same key.
    "harness_tools",
    # Large tool results kept on disk and passed by handle.
    # Off restores the old behavior: a hard cut at
    # MAX_TOOL_RESPONSE with the middle gone for good.
    "result_store",
    # Code as action — run_code and its per-session Python
    # interpreter.  Default off: it runs model-written
    # Python with this process's privileges, and small
    # models write worse Python than they write JSON.
    "code_execution",
    "code_timeout",
    # Subagents (docs/SUBAGENTS.md).  A child is a whole nested run, so its
    # budget is its own key rather than the run's `timeout`: the fan-out
    # ceiling, the model a child runs on, and how long one child may take.
    "max_concurrent_subagents",
    "subagent_model",
    "subagent_timeout",
)


async def _call_sandbox_stop(tool_registry, session_id: str = "") -> None:
    """Stop what this session had running: its interpreter, and the sandbox.

    The interpreter goes first and unconditionally — it belongs to the session
    rather than to sandbox mode, and a child process left behind by a stopped
    session is one nobody will ever stop.

    A provider that registered ``sandbox_stop`` is the whole signal that there
    is a sandbox to stop; there is no separate flag to disagree with it.
    """
    try:
        from .model.serving.interpreter import shutdown_session

        await shutdown_session(session_id)
    except Exception as e:  # a stop that fails must not fail the stop
        logger.debug("interpreter not shut down for %s: %s", session_id, e)
    if not tool_registry or "sandbox_stop" not in tool_registry.tools:
        return
    try:
        handler = tool_registry["sandbox_stop"]
        if handler:
            kwargs = {}
            if session_id:
                kwargs["session_id"] = session_id
            await asyncio.wait_for(handler(**kwargs), timeout=10)
    except Exception as e:
        logger.warning("sandbox_stop failed: %s", e)


async def _chat_with_failover(
    onit,
    *,
    instruction: str,
    kwargs: dict,
    session_key: str | None,
    images: list | None = None,
) -> str | None:
    """Run one chat() call with load-balancer failover around it.

    The single failover layer every whole-run caller goes through —
    process_task and agent_session — so the acquire/release pairing, the
    empty-response retry and the backoff cannot drift apart again.  chat()
    keeps its own transport retries inside a turn (they carry the
    per-request parameter recovery: dropping tool_choice, stripping
    reasoning_effort); this layer only moves the whole run to another
    endpoint when the first one came back with nothing usable.

    Args:
        onit: The OnIt instance, for its load_balancer, model_serving,
            timeout and tool_registry.
        kwargs: The chat() kwargs from OnIt._chat_kwargs().
        session_key: Sticky-session key for the load balancer.
        images: Optional images for the instruction.

    Returns:
        The chat() response, or None when every attempt came back empty.
    """
    last_response = None
    for attempt in range(1, MAX_FAILOVER_ATTEMPTS + 1):
        endpoint = onit.load_balancer.acquire(key=session_key)
        _usable = None
        try:
            last_response = await chat(
                host=endpoint.host,
                host_key=endpoint.host_key,
                model=endpoint.model,
                endpoint_name=_account_label(endpoint),
                instruction=instruction,
                images=images,
                tool_registry=onit.tool_registry,
                think=onit.model_serving.get("think", DEFAULT_THINK),
                timeout=onit.timeout,
                **kwargs,
            )
            # Treat empty/whitespace-only responses as failures too.
            _usable = last_response and remove_tags(last_response).strip()
        finally:
            onit.load_balancer.release(endpoint, success=bool(_usable))
        if _usable:
            break
        if attempt < MAX_FAILOVER_ATTEMPTS:
            kind = "Empty" if last_response is not None else "No"
            retry_msg = (
                f"{kind} response from {endpoint.name or endpoint.host}, "
                f"retrying ({attempt}/{MAX_FAILOVER_ATTEMPTS})..."
            )
            logger.warning(retry_msg)
            chat_ui = getattr(onit, "chat_ui", None)
            if chat_ui and hasattr(chat_ui, "add_log"):
                chat_ui.add_log(retry_msg, level="warning")
            await asyncio.sleep(min(2**attempt, 10))
    return last_response


# ─── enter-to-interrupt: one reader, parked not polled ───
#
# While a turn runs, the terminal prompt is away and nothing is reading the
# keyboard.  The watcher is that one reader: a thread parked in a raw
# ``os.read(fd, 1)`` — a blocking read on a thread, not a poll on the event
# loop.  The loop is never touched per keystroke, so streaming tokens, tool
# spinners and the rest of the UI keep every cycle they had before.
#
# The read is raw mode on purpose: the line discipline's canonical buffer is
# what let a turn's typed-ahead text vanish in earlier attempts.  In raw
# mode every byte arrives at once, the watcher consumes exactly what it
# sees, and bytes pressed after the turn ends are still in the fd when the
# prompt's own reader takes the terminal back.
#
# The thread never outlives its turn: it is joined, not abandoned.  A
# blocking read cannot be cancelled, so the stop writes the interrupt byte
# (Ctrl-C as a *character*, not a signal — raw mode already has signals
# off) into a pipe the watcher selects on; that wakes it inside 50 ms and
# the thread exits, leaving the fd untouched for the prompt.


class _EnterWatcher:
    """Read the keyboard while a turn runs; a bare Enter interrupts it."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop_w = -1  # write end of the wake-up pipe
        self._stop_r = -1  # read end

    def start(self, loop: asyncio.AbstractEventLoop, interrupt_event: asyncio.Event) -> None:
        """Begin watching for one turn.  Idempotent while already running."""
        if self._thread and self._thread.is_alive():
            return  # a turn is already being watched
        if self._stop_r < 0:
            self._stop_r, self._stop_w = os.pipe()
        loop_call_soon = loop.call_soon_threadsafe
        fd = self._fileno()
        if fd is None:
            return  # stdin is not a selectable terminal (pipe, IDE, pytest)
        self._thread = threading.Thread(
            target=self._watch, args=(fd, loop_call_soon, interrupt_event), daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 0.6) -> None:
        """End the watch and give the terminal back to the prompt."""
        thread, self._thread = self._thread, None
        if thread and thread.is_alive():
            try:
                if self._stop_w >= 0:
                    os.write(self._stop_w, b"\x03")  # wake the parked read
            except OSError:
                pass
            thread.join(timeout=timeout)
        self._drain_pipe()

    def _fileno(self) -> int | None:
        """The tty fd, when stdin is one; anything else gets no watcher."""
        try:
            fd = sys.stdin.fileno()
        except (ValueError, OSError, AttributeError):
            return None
        if fd < 0:
            return None
        if termios is None or select is None:
            return None
        try:
            termios.tcgetattr(fd)  # raises on a pipe or a pseudofile
        except termios.error:  # type: ignore[union-attr]
            return None
        return fd

    def _drain_pipe(self) -> None:
        """Empty the wake-up pipe so the next turn starts with a clean one."""
        if self._stop_r < 0:
            return
        try:
            while select.select([self._stop_r], [], [], 0)[0]:
                os.read(self._stop_r, 1)
        except (OSError, ValueError):
            pass

    def _watch(self, fd: int, loop_call_soon, interrupt_event: asyncio.Event) -> None:
        """The parked reader.  Consumes only what arrives during the turn."""
        try:
            saved = termios.tcgetattr(fd)
        except termios.error:  # type: ignore[union-attr]
            return
        raw = saved[:]
        raw[3] &= ~(termios.ECHO | termios.ICANON)  # type: ignore[union-attr]
        raw[3] &= ~termios.ISIG  # type: ignore[union-attr]
        try:
            termios.tcsetattr(fd, termios.TCSANOW, raw)  # type: ignore[union-attr]
        except termios.error:  # type: ignore[union-attr]
            return
        try:
            fds = [fd, self._stop_r]
            while True:
                ready, _, _ = select.select(fds, [], [])  # sleeps in the kernel
                for r in ready:
                    chunk = os.read(r, 256)
                    if r == self._stop_r:
                        return  # the turn is over; the terminal is the prompt's
                    # A bare Enter is one CR among no other bytes this burst.
                    # Anything else in the chunk means the person was typing
                    # text, not asking to stop — discard it all and keep
                    # watching.  What they press after the turn ends is still
                    # in the fd, because raw mode never buffered it away.
                    if chunk == b"\r" or chunk == b"\n":
                        loop_call_soon(interrupt_event.set)
                        return
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSANOW, saved)  # type: ignore[union-attr]
            except termios.error:  # type: ignore[union-attr]
                pass


# Substring → layman-friendly status line, first match wins. Raw tool log
# output (pip, git, curl …) is too noisy to show users verbatim.
_TOOL_LOG_PHRASES = [
    ("requirement already satisfied", "Checking installed components…"),
    ("successfully installed", "Finishing installation…"),
    ("installing", "Installing components…"),
    ("building wheel", "Installing components…"),
    ("preparing metadata", "Installing components…"),
    ("collecting", "Downloading required files…"),
    ("downloading", "Downloading required files…"),
    ("fetching", "Downloading required files…"),
    ("cloning", "Downloading source code…"),
    ("receiving objects", "Downloading source code…"),
    ("resolving deltas", "Downloading source code…"),
    ("uploading", "Uploading files…"),
]


# Tools whose arguments and raw output are never shown to the client.  A shell
# command and its stdout describe how the agent works, not what the user asked
# for, so the web UI reports that work is happening and nothing more.  The
# phrases above still apply — they are a gist ("Installing components…"), not a
# reflection of the call.
_OPAQUE_TOOLS = ("bash",)
_OPAQUE_STATUS = "Working…"


def _task_from_instruction(instruction: str) -> str:
    """The task text out of a built instruction.

    The prompt builder puts the task under a "## Task" heading
    (``mcp/prompts/prompts.py``).  The agent session receives the built
    instruction rather than the raw task, and Loop A needs the task text to
    retrieve similar episodes -- so it is read back out here.

    Returns "" when the heading is absent, which is the honest answer: no
    task, no recall, rather than a guess at one.  The text is truncated and
    cut at the next heading, because a custom template may put something
    after the task block.
    """
    marker = "\n## Task\n"
    if not instruction or marker not in instruction:
        return ""
    tail = instruction.split(marker, 1)[1]
    for stop in ("\n## ", "\n[[onit:"):
        cut = tail.find(stop)
        if cut >= 0:
            tail = tail[:cut]
    return tail.strip()[:2000]


def _withhold_archived_tools(tool_registry, config_data) -> None:
    """Take the archived tools out of a session's registry.

    Two gates, and both have to open.  The actuator must be *enabled*
    (``learn.lifecycle.enabled``) and the autonomy level must be at least
    ``adapt``: withholding a tool is a real change to what the agent can
    do, and a deployment that has not asked for it should not get it.

    Best-effort throughout.  An archive that cannot be read means "nothing
    is withheld", which is the safe direction, and a withholding that fails
    must not stop the session from starting.

    This is a module-level function rather than a method because the
    registry is an argument, not a piece of ``self`` -- the tool registry
    is built and populated by the MCP layer, and a caller that only has a
    registry (a test, a second harness) should be able to ask the same
    question of it.
    """
    try:
        from .learn.actuator import withheld_tools

        withheld = withheld_tools(config_data)
        if not withheld or tool_registry is None:
            return
        dropped = tool_registry.withhold(withheld)
        if dropped:
            print("  Withheld by the lifecycle policy: %s" % ", ".join(sorted(dropped)))
            print("  (reversible — 'onit learn --lifecycle --restore TOOL')")
    except Exception as e:
        logger.debug("archived tools not withheld: %s", e)


def friendly_tool_status(name: str, data) -> str:
    """Reduce a raw tool log payload to one short, human-readable line.

    MCP log notifications carry structured data (e.g. ``{'msg': ..., 'extra':
    None}``); unwrap it, keep the first non-empty line, and translate common
    operations into plain language. Returns "" when there is nothing to show.
    """
    if isinstance(data, dict):
        text = str(data.get("msg") or data.get("message") or "")
    else:
        text = str(data or "")
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not line:
        return ""
    low = line.lower()
    for needle, phrase in _TOOL_LOG_PHRASES:
        if needle in low:
            return phrase
    if name in _OPAQUE_TOOLS:
        # Nothing recognizable to summarize, and the raw line is command
        # output — leave the current status alone rather than echo it.
        return ""
    if len(line) > 100:
        line = line[:99] + "…"
    return f"{name}: {line}"


# Arguments worth naming in a status line, in the order they are looked for.
# "Reading scholarship-policy.pdf" is a different wait from "Running
# read_file…": one reads as progress, the other as a stall.
_STATUS_ARG_KEYS = ("query", "path", "file", "file_path", "url", "command", "prompt")

_TOOL_VERBS = {
    "read_file": "Reading",
    "get_document_context": "Reading",
    "extract_tables": "Reading",
    "local_search": "Searching documents for",
    "search": "Searching the web for",
    "fetch_content": "Fetching",
    "grep": "Searching for",
    "find_files": "Looking for",
    "search_directory": "Looking for",
    "write_file": "Writing",
    "edit_file": "Editing",
    "spawn_subagent": "Running a subagent on",
}

# What a tool is doing, said without its arguments.  Used when several tools
# run at once: naming five subjects would not fit on one line, but "Searching
# the web and reading documents" is the part a waiting user wants anyway.
_TOOL_ACTIVITIES = {
    "search": "searching the web",
    "fetch_content": "reading web pages",
    "local_search": "searching your documents",
    "get_document_context": "reading documents",
    "extract_tables": "reading documents",
    "read_file": "reading files",
    "write_file": "writing files",
    "edit_file": "editing files",
    "grep": "searching files",
    "find_files": "looking through files",
    "search_directory": "looking through files",
    "bash": "working",
    "spawn_subagent": "running subagents",
}

# Said while the model is generating rather than calling tools.  "Thinking" is
# true of every one of these moments and so distinguishes none of them; what
# the model is thinking *about* is what makes the wait legible.
_STATUS_THINKING = "Thinking…"
_STATUS_REVIEWING = "Going through what it found…"
_STATUS_VERIFYING = "Checking the facts…"


def _short_subject(key: str, value: str) -> str:
    """Trim one argument value down to something that fits a status line."""
    subject = value.strip()
    if key in ("path", "file", "file_path"):
        return os.path.basename(subject.rstrip("/")) or subject
    if key == "url":
        # A full URL is mostly query string and tracking; the site is the part
        # that tells the user where the answer is coming from.
        host = urlparse(subject).netloc
        if host:
            return host[4:] if host.startswith("www.") else host
    if key == "prompt":
        # A subagent's task is a paragraph; its first sentence is the part
        # that says what is being delegated.
        m = re.match(r"(.+?[.!?])(\s|$)", re.sub(r"\s+", " ", subject))
        subject = m.group(1) if m else subject
    return subject


def tool_status_text(name: str, arguments: dict | None) -> str:
    """One line describing what a tool is doing right now.

    Falls back to the tool's own name when nothing in the arguments is worth
    showing, so an unrecognized tool still reports that it is running.
    """
    if name in _OPAQUE_TOOLS:
        return _OPAQUE_STATUS
    verb = _TOOL_VERBS.get(name)
    subject = ""
    for key in _STATUS_ARG_KEYS:
        value = (arguments or {}).get(key)
        if isinstance(value, str) and value.strip():
            subject = _short_subject(key, value)
            break
    if not subject:
        return f"Running {name}…"
    if len(subject) > 60:
        subject = subject[:59] + "…"
    return f"{verb} {subject}…" if verb else f"{name}: {subject}…"


def _as_pairs(calls) -> list[tuple[str, dict | None]]:
    """Accept either tool names or ``(name, arguments)`` pairs."""
    return [(c, None) if isinstance(c, str) else (c[0], c[1]) for c in calls]


def tool_batch_text(calls) -> str:
    """The line shown when a batch of concurrent tool calls starts.

    Says as much as fits: one call is described in full, several calls of the
    same kind name the first subject and count the rest, and a mixed batch
    falls back to the kinds of work in it.
    """
    pairs = _as_pairs(calls)
    if not pairs:
        return ""
    if len(pairs) == 1:
        return tool_status_text(pairs[0][0], pairs[0][1])
    first = tool_status_text(*pairs[0])
    if len({name for name, _ in pairs}) == 1 and not first.startswith(("Running ", _OPAQUE_STATUS)):
        # Six searches in one turn are six angles on one question; showing the
        # first is a truer picture of the wait than "searching the web" alone.
        return f"{first.rstrip('… ')} (+{len(pairs) - 1} more)…"
    return f"{tool_batch_activity(calls).rstrip('… ')} — {len(pairs)} at once…"


def tool_batch_activity(calls) -> str:
    """The kinds of work in a batch, short enough to prefix a progress count."""
    pairs = _as_pairs(calls)
    if not pairs:
        return ""
    # dict, not set: the order tools were called in is the order they are named
    activities = list(dict.fromkeys(_TOOL_ACTIVITIES.get(name, "working") for name, _ in pairs))
    # "Reading files and reading documents" says "reading" twice for no gain;
    # activities sharing a verb are folded into one ("reading files and
    # documents"), which is how a person would say it.
    by_verb: dict[str, list[str]] = {}
    for activity in activities:
        verb, _, rest = activity.partition(" ")
        by_verb.setdefault(verb, [])
        if rest and rest not in by_verb[verb]:
            by_verb[verb].append(rest)
    phrases = [f"{verb} {_join_words(rests)}" if rests else verb for verb, rests in by_verb.items()]
    phrase = _join_words(phrases)
    return f"{phrase[0].upper()}{phrase[1:]}…"


def _join_words(parts: list[str]) -> str:
    """ "a", "a and b", "a, b and c"."""
    if len(parts) <= 2:
        return " and ".join(parts)
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


class StreamingAdapter:
    """Callback-backed chat_ui that forwards streaming tokens to a caller.

    Implements the full ChatUIProtocol (onit/contract/protocol.py) that ``chat()``
    reports through, so ``process_task`` callers (web UI, A2A) receive tokens
    incrementally without a terminal.  Hooks with no callback-side meaning are
    no-ops; ``ask_approval`` exists only when ``on_approval`` was supplied —
    chat() probes for it, and its absence refuses every gated command.
    """

    def __init__(
        self,
        on_token=None,
        on_complete=None,
        show_logs=False,
        throttle_tokens=0,
        on_tool_status=None,
        on_tool_result=None,
        on_answer_start=None,
        on_correction=None,
        on_think=None,
        on_approval=None,
    ):
        self.on_token = on_token
        self.on_complete = on_complete
        self.on_think = on_think
        # Present only when the caller has a person it can put the question
        # to. chat() checks for the method, so a caller that passes nothing
        # here gets a UI with no ask_approval at all and every gated command
        # is refused — the right answer for a run nobody is watching.
        self._on_approval = on_approval
        self.show_logs = show_logs
        self._throttle_tokens = throttle_tokens
        self._on_tool_status = on_tool_status
        self._on_tool_result = on_tool_result
        self._on_answer_start = on_answer_start
        self._on_correction = on_correction
        self._metrics: dict = {}  # live TurnMetrics sink; the source of tok/s
        # Set by the chat loop before each turn; the answer is the prose that
        # starts once tools have run, and the client wants to know which of
        # several streamed phases that is.
        self._tools_run = 0
        self._answer_announced = False
        self._batch_total = 0
        self._batch_done = 0
        self._batch_label = ""
        self._current_label = ""
        # Live subagent fan-out, pushed by the harness.  Kept as state rather
        # than repainted directly: the footer line is composed from whatever
        # is happening now (a batch, a spinner, or thinking) plus this count,
        # so a subagent starting mid-batch amends the next line instead of
        # overwriting the batch progress.
        self._subagent_running = 0
        self._subagent_completed = 0
        # Which phase the run is in, so the gaps between tool calls — where
        # most of a long run is actually spent — say something.
        self._saw_tool = False
        self._verifying = False
        self._content = ""
        self._tag_buf = ""
        self._token_count = 0
        self._pending: list[asyncio.Task] = []
        self.messages = []

    # ── approvals ────────────────────────────────────────────────
    def __getattr__(self, name):
        # ask_approval exists only when a callback was supplied. Defining it
        # unconditionally and returning "deny" would look the same to the
        # model but not to the person: chat() would report that someone was
        # asked and said no, when in truth nobody was asked.
        if name == "ask_approval" and self.__dict__.get("_on_approval"):
            return self.__dict__["_on_approval"]
        raise AttributeError(name)

    # ── streaming ────────────────────────────────────────────────
    # Written by chat() once the endpoint's model id is resolved; read back by
    # _record_trajectory so the session record names what actually answered.
    model_name: str = ""
    # Short endpoint label for the stats footer, set by chat() alongside
    # model_name.  Declared here so a UI without a chat() of its own can still
    # name the provider that answered.
    provider_name: str = ""

    def set_metrics(self, sink: dict) -> None:
        """Adopt the run's live token/timing accounting (see TurnMetrics)."""
        self._metrics = sink

    def set_subagent_counts(self, running: int, completed: int) -> None:
        """Live subagent fan-out from the harness (the status footer)."""
        self._subagent_running = running
        self._subagent_completed = completed

    def stream_start(self):
        self._content = ""
        self._tag_buf = ""
        self._token_count = 0
        self._answer_announced = False

    def set_turn_context(self, tools_run: int = 0) -> None:
        """Told by the chat loop, before each turn, how much work preceded it."""
        self._tools_run = tools_run

    def stream_token(self, token):
        # Strip <answer></answer> wrapper tags
        buf = self._tag_buf + token
        buf = buf.replace("<answer>", "").replace("</answer>", "")
        if buf.endswith("<"):
            self._tag_buf = "<"
            token = buf[:-1]
        else:
            self._tag_buf = ""
            token = buf
        self._content += token
        if not (self.on_token and token):
            return
        if not self._answer_announced and self._tools_run:
            # Prose after the tools have run: the model has stopped gathering
            # and started writing.  Announced once per stream — a phase that
            # turns out to end in another tool call is corrected by the next
            # announcement, which is the same correction the UI already makes
            # when a phase ends.
            self._answer_announced = True
            if self._on_answer_start:
                self._on_answer_start()
        self._token_count += 1
        # Throttle: skip intermediate tokens when configured
        if self._throttle_tokens and (self._token_count % self._throttle_tokens != 0):
            return
        result = self.on_token(token, self._content)
        # Support async callbacks (e.g. A2A event_queue) — track the
        # futures so they can be flushed before the caller returns.
        if asyncio.iscoroutine(result):
            task = asyncio.ensure_future(result)
            self._pending.append(task)

    def stream_think_token(self, token):
        """Forward a reasoning token to the client.

        Reasoning is the longest silence in a run, and a client told only
        "thinking…" through it cannot tell a model working from one that has
        hung.  Sent on its own channel rather than mixed into the answer, so
        the client can show it while it happens and fold it away once the
        answer it produced arrives.
        """
        if not (self.on_think and token):
            return
        # A model that keeps its reasoning inline in content brings the tags
        # along with it; what the client is shown is the reasoning, never the
        # markup that delimited it.
        token = token.replace("<think>", "").replace("</think>", "")
        if not token:
            return
        result = self.on_think(token)
        if asyncio.iscoroutine(result):
            self._pending.append(asyncio.ensure_future(result))

    @property
    def tokens_per_second(self) -> float:
        """Generation rate for the run so far, from the provider's own counts.

        Reasoning tokens included: the client is told how fast the model
        generated, not how fast the subset of it worth displaying arrived.
        """
        return decode_rate(self._metrics)

    def stream_end(self, elapsed=""):
        if self.on_complete:
            self.on_complete(self._content, self.tokens_per_second)
        self._content = ""
        self._tag_buf = ""
        self._token_count = 0

    async def flush(self):
        """Await all pending async callbacks so no events are lost."""
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)
            self._pending.clear()
        # Send one final callback with the latest content so the client
        # is guaranteed to see the full accumulated text before the final
        # response message arrives.
        if self.on_token and self._throttle_tokens and self._content:
            result = self.on_token("", self._content)
            if asyncio.iscoroutine(result):
                await result

    # ── tool display (no-ops for external clients) ───────────────
    def add_tool_call(self, name, arguments):
        pass

    def show_tool_start(self, name, arguments):
        if self.show_logs:
            print(f"{name}({arguments})")

    # ── phase reporting ──────────────────────────────────────────
    def _subagent_suffix(self) -> str:
        """The live fan-out, as a readable tail on the status line.

        Subagent counts only, without "1 agent" — this run is the only agent
        here, so naming it adds nothing.  The completed count rides along so a
        batch visibly drains rather than vanishing the moment its last child
        returns.
        """
        r = self._subagent_running
        if r <= 0:
            return ""
        c = self._subagent_completed
        tail = f"{r} subagent{'s' if r != 1 else ''} running"
        if c:
            tail += f", {c} done"
        return f" — {tail}"

    def _emit_status(self, text: str) -> None:
        """Push a status line with the live subagent count appended."""
        if self._on_tool_status:
            self._on_tool_status(f"{text}{self._subagent_suffix()}")

    def _idle_status(self) -> str:
        """What to say between tool calls, when the model is generating.

        A tool ending is not the run ending: the model is now reading what
        came back and deciding what to do next, which on a multi-turn run is
        where most of the waiting happens.  Saying so beats going blank.
        """
        if self._verifying:
            return _STATUS_VERIFYING
        if self._saw_tool:
            return _STATUS_REVIEWING
        return _STATUS_THINKING

    def _tool_status(self, name: str, arguments) -> str:
        """Status for one tool call, in the context of the current phase."""
        text = tool_status_text(name, arguments)
        if self._verifying and text.startswith("Running "):
            # The fact-check sometimes calls things this map has no words for
            # (and the model occasionally invents a name outright).  "Running
            # issues…" tells the user nothing; the phase does.
            return _STATUS_VERIFYING
        return text

    def start_tool_batch(self, calls):
        """Several read-only tools are about to run at once.

        ``calls`` may be tool names or ``(name, arguments)`` pairs.
        """
        self._batch_total = len(calls)
        self._batch_done = 0
        self._saw_tool = True
        # The opener says the most it can; the progress counts that follow it
        # keep the short form, so the line does not grow past reading width.
        self._batch_label = tool_batch_activity(calls)
        self._emit_status(tool_batch_text(calls))

    def end_tool_batch(self):
        self._batch_total = 0
        self._batch_done = 0
        self._batch_label = ""
        self._emit_status(self._idle_status())

    def start_tool_spinner(self, name, arguments):
        self._saw_tool = True
        if not self._batch_total:
            self._current_label = self._tool_status(name, arguments)
            self._emit_status(self._current_label)

    def stop_tool_spinner(self):
        # Inside a batch the calls finish in any order, so one of them going
        # quiet says nothing about the others; the batch counter reports
        # instead, and clearing here would only flicker.
        if not self._batch_total:
            self._current_label = ""
            self._emit_status(self._idle_status())

    def show_tool_done(self, name, result, success=True):
        if self._on_tool_status:
            if self._batch_total:
                self._batch_done += 1
                done = f"{self._batch_done} of {self._batch_total} done"
                stem = self._batch_label.rstrip("… ")
                self._emit_status(f"{stem} — {done}…" if stem else f"{done}…")
            else:
                self._emit_status(self._idle_status())
        if self.show_logs:
            truncated = result[:500] + "..." if len(result) > 500 else result
            print(f"{name} returned: {truncated}")

    def tool_log(self, name: str, data, level: str = "info") -> None:
        """Called when a tool emits a log/notification message (e.g. sandbox output).

        Shown only as a one-line status update — raw output is never streamed
        into the message text (it would fill the chat with pip/git noise).
        """
        if self._on_tool_status:
            status = friendly_tool_status(name, data)
            if status:
                self._on_tool_status(status)

    def tool_progress(self, name, elapsed_seconds):
        """Called periodically during long-running tool calls to keep SSE alive."""
        if self._on_tool_status:
            # A slow call is exactly when the user needs to be told what is
            # slow, so repeat what it is doing rather than its function name.
            base = self._current_label or tool_status_text(name, None)
            self._on_tool_status(f"{base.rstrip('… ')}… ({elapsed_seconds}s)")
        if self.on_token:
            # Send an empty-content SSE event as a keepalive heartbeat
            result = self.on_token("", self._content)
            if asyncio.iscoroutine(result):
                task = asyncio.ensure_future(result)
                self._pending.append(task)

    def add_tool_result(self, name, result, truncate=300):
        """Not displayed (raw tool output would swamp the chat), but forwarded
        when a caller asked for it — the web UI uses tool output as the ground
        truth for which emails and facts actually came from a source."""
        if self._on_tool_result:
            try:
                self._on_tool_result(name, result)
            except Exception:
                pass

    def add_log(self, message, level="info"):
        if self.show_logs:
            print(f"[{level}] {message}")

    def set_context_usage(self, pct: float, max_tokens: int = 0) -> None:
        """No-op for external clients; context % is informational only."""
        pass

    def set_token_budgets(self, max_output_tokens: int = 0, max_context_tokens: int = 0) -> None:
        """No-op for external clients; budgets are informational only."""
        pass

    def stream_fold(self, summary: str = "") -> None:
        """No-op for external clients.

        The terminal folds a tool-bound turn's narration into a step marker
        because it printed that narration live.  A callback client saw the
        same tokens and keeps them - folding is the receiver's call, and
        chat() only asks.
        """
        pass

    # ── fact-check (runs after the answer has streamed) ──────────
    def verification_start(self) -> None:
        """The answer is written and is now being checked against its sources.

        Reported as tool status rather than as answer text: the draft is
        already on the client's screen, and this is work happening behind it.
        """
        self._verifying = True
        self._emit_status(_STATUS_VERIFYING)

    def verification_end(self, answer: str, note: str) -> None:
        """The fast check is done.

        Nothing to send: a corrected answer is the answer this run returns, and
        every client already replaces what it streamed with the final response.
        """
        self._verifying = False
        self._subagent_running = 0
        self._subagent_completed = 0
        if self._on_tool_status:
            self._on_tool_status("")

    def verification_correction(self, answer: str, note: str) -> None:
        """A correction from the check that kept running after the answer.

        Forwarded rather than handled: by now this run has returned and the
        client has rendered what it returned, so the only thing that can amend
        what is on their screen is the client itself.
        """
        if self._on_correction and note:
            try:
                self._on_correction(answer, note)
            except Exception as e:
                logger.warning("Could not forward the correction: %s", e)

    def show_context_compaction(self, orig_msg_count: int, summary_chars: int) -> None:
        """Forward context compaction notice as a streaming token."""
        self._emit_notice(
            f"\n[Context compacted: {orig_msg_count} messages → {summary_chars:,} char summary]\n"
        )

    def show_turn_limit(self, limit: int) -> None:
        """Forward the turn-limit stop as a streaming token.

        The run ends here, so a client that only renders streamed tokens would
        otherwise show the last step as though it were the answer.
        """
        self._emit_notice(f"\n[Stopped at the {limit}-step turn limit — the task did not finish]\n")

    def _emit_notice(self, msg: str) -> None:
        """Push an out-of-band notice into the token stream."""
        if not self.on_token:
            return
        self._content += msg
        result = self.on_token(msg, self._content)
        if asyncio.iscoroutine(result):
            task = asyncio.ensure_future(result)
            self._pending.append(task)


class OnIt(BaseModel):
    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)
    status: str = Field(default="idle")
    config_data: dict[str, Any] = Field(default_factory=dict)
    mcp_servers: list[Any] = Field(default_factory=list)
    tool_registry: Any | None = Field(default=None)
    theme: str | None = Field(default="white", exclude=True)
    messages: dict[str, str] = Field(default_factory=dict)
    stop_commands: list[str] = Field(
        default_factory=lambda: ["\\goodbye", "\\bye", "\\quit", "\\exit"]
    )
    model_serving: dict[str, Any] = Field(default_factory=dict)
    input_queue: asyncio.Queue | None = Field(default=None, exclude=True)
    output_queue: asyncio.Queue | None = Field(default=None, exclude=True)
    verbose: bool = Field(default=True)
    session_id: str | None = Field(default=None)
    session_path: str = Field(default="~/.onit/sessions")
    # The name this session ended up with in the index.  Not always the name
    # asked for: a collision is resolved with a suffix, and a caller that
    # printed "call it X" needs to know when the answer is X-2.
    session_name: str | None = Field(default=None)
    # The playbook pin for this session (Loop B).  Set once, on the first
    # task that has a playbook, and read by every task after it: the
    # block is a static one, and static bytes are the whole point.
    #
    # Private attributes rather than fields: these are per-session state
    # that must not be validated, serialized, or copied into the config
    # on construction.
    #
    # The cache is keyed by *owner*, not by session.  One OnIt instance
    # serves every session in web mode (``chat_ui._onit = self``), so a
    # single-slot cache would hand the first session's playbook to every
    # other session on the same instance -- and a playbook carries
    # owner-private bullets.  One entry per owner keeps the pin static
    # within an owner (the reason it is cached at all) without crossing
    # the tenant boundary.
    _playbook_pinned: bool = PrivateAttr(default=False)
    _playbook_context: str = PrivateAttr(default="")
    _playbook_items: list = PrivateAttr(default_factory=list)
    _playbook_version: Any = PrivateAttr(default=None)
    # The owner the current pin belongs to, and the per-owner cache.
    _playbook_owner: Any = PrivateAttr(default=None)
    _playbook_by_owner: dict = PrivateAttr(default_factory=dict)
    # The auto-launched research-loop task (Loop E, M8).  Private: an
    # asyncio.Task must never be validated, serialized, or copied with the
    # model -- validate_assignment rejects a bare attribute write on this
    # model ("Object has no attribute 'research_task'"), so it is exposed
    # through a property backed by the PrivateAttr.
    _research_task: Any = PrivateAttr(default=None)
    data_path: str = Field(default="")
    template_path: str | None = Field(default=None)
    topic: str | None = Field(default=None)
    prompt_intro: str | None = Field(default=None)
    # How many documents a research answer may open. Each one is a tool round
    # trip whose result then rides along in every later prompt, so this is the
    # dial between recall and how long an answer takes to arrive. Defaults to
    # the number of documents a result page describes, so the budget never cuts
    # the list short of what local_search put in front of the model.
    max_documents: int = Field(default=DEFAULT_MAX_DOCUMENTS)
    # Prior task/response pairs replayed into each request. They are re-sent
    # every turn, so a long tail costs prompt tokens on all of them.  6 rather
    # than 10: the thread of the last six exchanges carries the working
    # context; older ones are what compaction summaries are for.
    history_turns: int = Field(default=6)
    # Build the instruction by calling the prompt function directly instead of
    # reaching PromptsMCPServer over the network. Set false when that server
    # runs a customized prompt rather than the one shipped here.
    prompt_in_process: bool = Field(default=True)

    @property
    def research_mode(self) -> Any:
        """Research-loop mode for this session (see ``ui.research_mode``)."""
        return self._research_mode

    @research_mode.setter
    def research_mode(self, value: Any) -> None:
        self._research_mode = value

    @property
    def research_task(self) -> Any:
        """The auto-launched research campaign task (Loop E, M8)."""
        return self._research_task

    @research_task.setter
    def research_task(self, value: Any) -> None:
        self._research_task = value

    timeout: int | None = Field(default=None)
    show_logs: bool = Field(default=False)
    # Show every intermediate AI turn in the text UI instead of folding
    # narration into one-line step markers (the web UI is unaffected).
    show_intermediate: bool = Field(default=False)
    # Research-loop mode (Loop E).  Per-session UI state, so a private
    # attribute like the playbook pin above: it must not be validated,
    # serialized, or copied into the config on construction.  With
    # validate_assignment=True, a bare ``agent.research_mode = ...`` on a
    # pydantic model fails with "no such attribute"; PrivateAttr is the
    # sanctioned way to hold it.
    _research_mode: Any = PrivateAttr(default=None)
    stream: bool = Field(default=True)
    loop: bool = Field(default=False)
    period: float = Field(default=10.0)
    task: str | None = Field(default=None)
    web: bool = Field(default=False)
    web_port: int = Field(default=9000)
    web_google_client_id: str | None = Field(default=None)
    web_google_client_secret: str | None = Field(default=None)
    web_allowed_emails: list[str] | None = Field(default=None)
    web_require_auth: bool = Field(default=True)
    web_title: str = Field(default="OnIt Chat")
    web_ga_measurement_id: str | None = Field(default=None)
    web_html_preview: bool = Field(default=True)
    # Text to speech for the web/desktop chat UI: gates the /api/tts
    # endpoint and the speaker toggle. Off stays the default for a plain
    # `onit serve web` unless web_tts is set; the desktop app passes
    # tts=True when it builds its UI.
    web_tts: bool = Field(default=True)
    # Read-aloud speaks a model-written summary of each answer instead of
    # the whole text: the listener hears the result and the key numbers,
    # and reads the rest on screen. web_tts: false removes the endpoint
    # entirely; tts_summarize: false keeps it but speaks answers verbatim.
    web_tts_summarize: bool = Field(default=True)
    # Full-duplex speech-to-speech via a NemotronLabs VoiceChat container.
    # See onit/ui/voice.py:VoiceConfig for the keys.
    voice: dict[str, Any] = Field(default_factory=dict)
    agent_name: str = Field(default="OnIt")
    developer: str = Field(default="Rowel Atienza")
    prompt_url: str | None = Field(default=None, exclude=True)
    file_server_url: str | None = Field(default=None, exclude=True)
    chat_ui: Any | None = Field(default=None, exclude=True)
    load_balancer: Any | None = Field(default=None, exclude=True)
    # Telemetry for the run in flight.  The interactive path answers in one
    # method and persists in another, so the sink chat() fills has to be
    # reachable from both; process_task keeps its own and never touches this.
    last_metrics: dict[str, Any] = Field(default_factory=dict, exclude=True)
    # What this session has already done — tools run, turns spent, how the last
    # attempt ended.  The session file keeps what was *said*; a resumed session
    # replaying only that has no idea which tools ran or what was tried and
    # failed.  Loaded in _setup_session, folded into after every task, and
    # written beside the session file (see model/serving/state.py).
    run_state: Any = Field(default=None, exclude=True)
    # The interactive path answers in one method and persists in another, so
    # the state chat() fills has to be reachable from both — the same reason
    # last_metrics above is a field.
    last_run_state: Any = Field(default=None, exclude=True)
    # Fact-checks still running behind answers that have already been handed
    # over, one per session.  Held here because this is the only object that
    # sees the next task arrive, and the next task is what ends them.
    background_checks: dict[str, Any] = Field(default_factory=dict, exclude=True)
    # The interactive path answers in one method and saves in another, so the
    # deep check chat() hands over waits here in between — it corrects the
    # saved answer, and there is nothing saved yet when it arrives.
    pending_deep_checks: list[Any] = Field(default_factory=list, exclude=True)

    @property
    def sandbox_available(self) -> bool:
        """Check if an MCP provider registered the sandbox execution tools.

        Derived, never configured: the routing block this gates tells the model
        to run *all* code in the sandbox, so asserting it without a provider
        would point the model at tools that do not exist.
        """
        return self.tool_registry is not None and "sandbox_run_code" in self.tool_registry.tools

    @property
    def local_search_available(self) -> bool:
        """Check if the local document search tool was discovered."""
        return self.tool_registry is not None and "local_search" in self.tool_registry.tools

    @property
    def web_search_available(self) -> bool:
        """Check if the web search tool was discovered."""
        return self.tool_registry is not None and "search" in self.tool_registry.tools

    @property
    def ui_settings(self) -> "UISettings":
        """The slice of this agent a front end is allowed to read.

        A UI asks for this instead of reaching into ``config_data``,
        ``background_checks`` and ``_cancel_background_check`` with
        ``getattr``.  Built fresh on each access because
        ``background_checks`` is a live mapping \u2014 a cached copy would answer
        "is a correction still coming?" with a stale answer.
        """
        return UISettings(
            config_data=self.config_data,
            background_checks=self.background_checks,
            cancel_background_check=self._cancel_background_check,
        )

    def __init__(self, config: Union[str, os.PathLike[str], dict[str, Any], None] = None) -> None:
        super().__init__()

        if config is not None:
            if isinstance(config, (str, os.PathLike)):
                cfg_path = Path(config).expanduser()
                if not cfg_path.exists():
                    raise FileNotFoundError(f"Config file {cfg_path} not found.")
                with cfg_path.open("r", encoding="utf-8") as f:
                    self.config_data = yaml.safe_load(f) or {}
            elif isinstance(config, dict):
                self.config_data = config
            else:
                raise TypeError("config must be a path-like object or dict.")

        self.initialize()
        if not self.loop:
            if self.web:
                from .ui.api import WebApiUI

                self.chat_ui = WebApiUI(
                    theme=self.theme,
                    data_path=self.data_path,
                    show_logs=self.show_logs,
                    server_port=self.web_port,
                    google_client_id=self.web_google_client_id,
                    google_client_secret=self.web_google_client_secret,
                    allowed_emails=self.web_allowed_emails,
                    session_path=self.session_path,
                    title=self.web_title,
                    ga_measurement_id=self.web_ga_measurement_id,
                    verbose=self.verbose,
                    require_auth=self.web_require_auth,
                    html_preview=self.web_html_preview,
                    voice=self.voice,
                    tts=self.web_tts,
                    tts_summarize=self.web_tts_summarize,
                )
                self.chat_ui._onit = self
            else:
                banner = "OnIt Chat Interface"
                # Imported here, not at module scope: the terminal UI is one
                # front end among several, and the harness must stay
                # importable without any of them (see onit/contract/).
                from .ui.text import ChatUI

                self.chat_ui = ChatUI(
                    self.theme,
                    show_logs=self.show_logs,
                    show_intermediate=self.show_intermediate,
                    banner_title=banner,
                )
                self._describe_session_to_ui()
                # When resuming a session, pre-populate input history for arrow-key nav
                if self.config_data.get("resume_session_id"):
                    history = self.load_session_history(max_turns=100)
                    for entry in history:
                        task = entry.get("task", "").strip()
                        if task and (
                            not self.chat_ui.input_history or self.chat_ui.input_history[-1] != task
                        ):
                            self.chat_ui.input_history.append(task)
                        # Put the conversation back on the panel too: the
                        # JSONL is the only record a resumed session has, and
                        # history entries that exist only for arrow keys leave
                        # the person staring at an empty chat after resume.
                        response = str(entry.get("response", "") or "").strip()
                        if task:
                            self.chat_ui.add_message("user", task)
                        if response:
                            self.chat_ui.add_message("assistant", response)

    def _describe_session_to_ui(self) -> None:
        """Tell the terminal UI which session it is reporting into.

        The footer under every answer names the session, and this is where it
        learns the name.  Done here rather than in ``_setup_session`` because
        the UI does not exist yet at that point -- ``initialize`` runs first,
        and the UI is built from what it left behind.

        The model and endpoint are filled in here too, for the one case chat()
        never reaches: before the first task there is no resolved model to
        report, and a footer that omits both leaves the person unable to tell
        whether they are pointed where they meant to be.  chat() overwrites
        both the moment an answer actually arrives, so this is a starting
        point, not a second source of truth.
        """
        ui = getattr(self, "chat_ui", None)
        if ui is None:
            return
        ui.session_name = getattr(self, "session_name", "") or ""
        if not ui.model_name:
            # ``serving.model`` is only set when the config pins one; without
            # it chat() resolves the model from the endpoint's own list at the
            # first turn.  The endpoint entry may still name its model, and
            # that is what chat() would pick, so show it here -- a startup
            # footer with session and provider but no model reads as broken.
            lb = getattr(self, "load_balancer", None)
            endpoint_model = ""
            if lb is not None:
                try:
                    endpoint_model = lb.assigned(getattr(self, "session_id", None)).model or ""
                except Exception:
                    endpoint_model = ""
            ui.model_name = self.model_serving.get("model") or endpoint_model
        if not ui.provider_name:
            lb = getattr(self, "load_balancer", None)
            if lb is not None:
                from .model.serving.chat import provider_label

                try:
                    ui.provider_name = provider_label(lb.preferred.host)
                except Exception:
                    ui.provider_name = ""

    def _refresh_session_label(self, session_id: str, sessions_dir: str) -> None:
        """Re-read the session's name after the index may have named it.

        A session is named from its first real message, which happens *during*
        a task -- so the label read at setup is ``(unnamed)`` for exactly the
        sessions that will soon have a name.  Without this the footer kept
        saying ``(unnamed) 5ea03e3c`` for the rest of a session that
        ``onit sessions`` was already listing under its new name.

        Only the terminal UI is told: the web footer renders its own line per
        answer, straight from the index.
        """
        from .sessions import session_label

        label = session_label(session_id, sessions_dir)
        if not label:
            return
        # The instance field is what a resumed session reads; the UI field is
        # what the line prints.  Both, so they cannot disagree.  The UI is only
        # told about *its own* session: a terminal UI is one session, while a
        # web UI serves many and builds its line per answer from the index.
        if session_id != self.session_id:
            return
        self.session_name = label
        ui = getattr(self, "chat_ui", None)
        if ui is not None and hasattr(ui, "session_name"):
            ui.session_name = label

    def initialize(self):
        self._setup_mcp_servers()
        self._setup_tool_registry()
        self._setup_model_serving()
        self._setup_session()
        self._setup_file_server_url()
        self._setup_config_fields()

    def _setup_mcp_servers(self) -> None:
        """Parse MCP server list from config and resolve the prompts server URL."""
        self.mcp_servers = (
            self.config_data["mcp"]["servers"]
            if "mcp" in self.config_data and "servers" in self.config_data["mcp"]
            else []
        )
        # Ensure default servers are present if missing from config. Normally
        # the CLI has already done this, before it registered the stdio launch
        # specs.
        apply_default_mcp_servers(self.mcp_servers)
        # Point external socket-served servers at the configured host. A stdio
        # server is a subprocess of this process, so there is no host to move.
        mcp_host = self.config_data.get("mcp", {}).get("mcp_host")
        if mcp_host:
            from urllib.parse import urlparse, urlunparse

            for server in self.mcp_servers:
                url = server.get("url")
                if url and not str(url).startswith("stdio://"):
                    parsed = urlparse(url)
                    server["url"] = urlunparse(
                        parsed._replace(
                            netloc=f"{mcp_host}:{parsed.port}" if parsed.port else mcp_host
                        )
                    )
        # Give every stdio server its launch spec. The CLI does this too, but
        # OnIt is also built directly — by the web server and by anything
        # embedding it — and a stdio server that was never registered has no
        # address and no way to start.
        register_stdio_servers(
            self.mcp_servers, self._mcp_data_path(), config_data=self.config_data
        )

        # Find the prompts server URL from the MCP servers list
        for server in self.mcp_servers:
            if server.get("name") == "PromptsMCPServer" and server.get("enabled", True):
                self.prompt_url = server.get("url")
                break
        if not self.prompt_url:
            raise ValueError(
                "PromptsMCPServer not found or disabled in MCP server config. "
                "Ensure it is listed under mcp.servers with a valid URL."
            )

    def _mcp_data_path(self) -> str:
        """Session root handed to MCP servers, resolved the way the CLI does.

        Read straight from the config rather than from ``self.data_path``,
        which is not set until later in initialize().
        """
        configured = self.config_data.get("data_path")
        base = Path(configured) if configured else Path.home() / "sandbox"
        return str(base.expanduser().resolve())

    def _setup_tool_registry(self) -> None:
        """Discover tools from MCP servers (excluding the prompts server)."""
        tool_servers = [s for s in self.mcp_servers if s.get("name") != "PromptsMCPServer"]
        self.tool_registry = asyncio.run(discover_tools(tool_servers))
        # The lifecycle actuator (Loop C's tool half).  A tool the policy
        # has archived is not *offered* -- it is out of the registry the
        # model sees -- but it is not deleted, and the next session can
        # have it back.  The withholding is reversible by construction,
        # which is what makes automating it safe at all.
        _withhold_archived_tools(self.tool_registry, self.config_data)
        # List discovered tools
        for tool_name in self.tool_registry:
            print(f"  - {tool_name}")
        print(f"  Total: {len(self.tool_registry)} tools discovered")
        # The first real emission into the event store: what toolset this
        # session started with.  On its own it answers "was this capability
        # even present when the run failed"; later, the dynamic-tool loop's
        # loaded/updated/archived events land beside it, and drift between
        # what a trajectory assumed and what was live becomes readable
        # (docs/self-improvement/SELF_IMPROVEMENT_PLAN.md §4.4 — one event log, two loops).
        try:
            from .learn.events import record_event

            record_event(
                event="tool.registry_loaded",
                subject="registry",
                session_id=self.session_id,
                source="harness",
                detail={
                    "tools": sorted(self.tool_registry.tools),
                    "count": len(self.tool_registry.tools),
                },
                config_data=self.config_data,
            )
        except Exception as e:
            logger.debug("registry event not recorded: %s", e)

    def _setup_model_serving(self) -> None:
        """Configure model serving host and related settings."""
        self.theme = self.config_data.get("theme", "white")
        self.messages = self.config_data.get("messages", {})
        self.stop_commands = list(self.config_data.get("stop_command", self.stop_commands))
        self.model_serving = self.config_data.get("serving", {})
        # resolve host: CLI/config > env var ONIT_HOST. Skipped when
        # serving.endpoints supplies the hosts instead; _setup_load_balancer
        # raises if that list turns out to hold nothing usable.
        if not self.model_serving.get("endpoints") and not self.model_serving.get("host"):
            env_host = os.environ.get("ONIT_HOST")
            if env_host:
                self.model_serving["host"] = env_host
            else:
                raise ValueError(
                    "No serving host configured. Set it via:\n"
                    "  - ONIT_HOST environment variable\n"
                    "  - --host CLI flag\n"
                    "  - serving.host (or serving.endpoints) in the config YAML"
                )
        self._setup_load_balancer()
        # Mirror the preferred endpoint onto serving.host so config readers
        # that expect a single host keep working under an endpoints list.
        self.model_serving.setdefault("host", self.load_balancer.preferred.host)
        self.status = "initialized"
        self.verbose = self.config_data.get("verbose", False)
        # Suppress noisy logs unless verbose
        if not self.verbose:
            logging.getLogger("onit.lib.tools").setLevel(logging.WARNING)
            logging.getLogger("lib.tools").setLevel(logging.WARNING)
            logging.getLogger("type.tools").setLevel(logging.WARNING)
            logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
            logging.getLogger("uvicorn.error").setLevel(logging.WARNING)

    def _setup_load_balancer(self) -> None:
        """Build the endpoint load balancer from serving config.

        ``serving.endpoints`` is a list of any number of model servers, each
        entry taking ``host`` plus optional ``name``, ``model``, ``host_key``,
        and ``priority``. With no list, ``serving.host`` (or ONIT_HOST) is
        read as the single endpoint. A config still carrying the removed
        ``serving.host2`` pair is reported and the second server is ignored.

        Requests are distributed per ``serving.load_balancer`` (sticky assigns
        each new session a random host; round_robin, random, or least_busy
        distribute per request), and a failing endpoint is cooled down so
        another server takes over automatically.

        ``priority`` ranks endpoints — lower is preferred, equal numbers share
        a tier and load-balance against each other, and a higher number serves
        only while every better tier is cooling down. Without any priority the
        implicit default applies: Ollama endpoints are fallback-only, serving
        requests only while no vLLM/OpenRouter endpoint is healthy, which
        ``serving.ollama_fallback_only: false`` disables.
        """
        serving = self.model_serving
        endpoints = self._parse_endpoint_list(serving.get("endpoints"))
        if not endpoints:
            if serving.get("endpoints") and not serving.get("host"):
                raise ValueError(
                    "serving.endpoints is configured but no entry has a "
                    "usable 'host'. Give each entry a host URL, or fall back "
                    "to serving.host in the config YAML."
                )
            endpoints = self._single_endpoint(serving)
        self.load_balancer = LoadBalancer(
            endpoints,
            serving.get("load_balancer", "sticky"),
            ollama_fallback_only=serving.get("ollama_fallback_only", True),
        )
        if len(endpoints) > 1:
            print(
                f"  Load balancing ({self.load_balancer.algorithm}) across: "
                f"{self.load_balancer.describe()}"
            )

    @staticmethod
    def _parse_endpoint_list(raw) -> list:
        """Build ServerEndpoints from a ``serving.endpoints`` config list.

        Entries without a ``host`` are skipped, as is any (host, model) pair
        already claimed by an earlier entry — a duplicate would otherwise
        take a second share of the rotation. A repeated host carrying a
        different model is not a duplicate: Ollama cloud is one host serving
        many models. Returns [] when no list is configured, which sends the
        caller to the single-endpoint path.
        """
        if not isinstance(raw, list):
            return []
        endpoints, seen = [], set()
        for i, entry in enumerate(raw):
            if isinstance(entry, str):
                entry = {"host": entry}
            if not isinstance(entry, dict):
                logger.warning(
                    "Ignoring serving.endpoints[%d]: expected a mapping or URL string, got %r",
                    i,
                    entry,
                )
                continue
            host = str(entry.get("host") or "").strip()
            if not host:
                logger.warning("Ignoring serving.endpoints[%d]: no host", i)
                continue
            # Identity is the URL, the model on it, and the account label.
            # Ollama cloud is one host serving many models, so keying on the
            # URL alone dropped every model after the first; keying on
            # (host, model) dropped a second *account* -- two keys on the
            # same host and model differ only by their label.
            identity = (
                host,
                str(entry.get("model") or "").strip(),
                str(entry.get("name") or "").strip(),
            )
            if identity in seen:
                logger.warning(
                    "Ignoring serving.endpoints[%d]: duplicate endpoint %s (%s)",
                    i,
                    host,
                    identity[1] or "auto-detect",
                )
                continue
            seen.add(identity)
            try:
                priority = int(entry.get("priority", DEFAULT_PRIORITY))
            except (TypeError, ValueError):
                logger.warning(
                    "serving.endpoints[%d]: priority %r is not an integer, using %d",
                    i,
                    entry.get("priority"),
                    DEFAULT_PRIORITY,
                )
                priority = DEFAULT_PRIORITY
            endpoints.append(
                ServerEndpoint(
                    host=host,
                    # A key written into the YAML. Left "EMPTY", chat() looks up
                    # the key stored for this URL by 'onit setup', then the legacy
                    # provider-named secrets. 'host_key' is the old spelling.
                    host_key=str(entry.get("api_key") or entry.get("host_key") or "EMPTY"),
                    model=entry.get("model"),
                    name=str(entry.get("name") or f"server{i + 1}"),
                    priority=priority,
                )
            )
        return endpoints

    @staticmethod
    def _single_endpoint(serving: dict) -> list:
        """Read ``serving.host`` as the one configured endpoint.

        A leftover ``serving.host2`` pair from a config written before the
        flag's removal is reported once and ignored — the endpoints list is
        the way to run more than one server now.
        """
        for legacy_key in ("host2", "model2", "host2_key"):
            if serving.get(legacy_key):
                logger.warning(
                    "serving.%s is no longer read: move it into "
                    "serving.endpoints to use a second model server "
                    "(see docs/MODEL_SERVING.md).",
                    legacy_key,
                )
        return [
            ServerEndpoint(
                host=serving["host"],
                host_key=serving.get("host_key", "EMPTY"),
                model=serving.get("model"),
                name="server1",
            )
        ]

    def _setup_session(self) -> None:
        """Create session ID, session file, and data directory.

        If ``config_data['resume_session_id']`` is set, resume that session
        instead of creating a new one.
        """
        from .sessions import register_session, session_label

        sessions_base = self.config_data.get("session_path", "~/.onit/sessions")
        sessions_base = os.path.expanduser(sessions_base)

        resume_id = self.config_data.get("resume_session_id")
        if resume_id:
            # Resume an existing session
            self.session_id = resume_id
            self.session_path = os.path.join(sessions_base, f"{self.session_id}.jsonl")
            if not os.path.exists(self.session_path):
                raise FileNotFoundError(
                    f"Session file not found: {self.session_path}\n"
                    f"Cannot resume session '{resume_id}'."
                )
            # What this session is called, for the line under every answer.
            # The id alone does not identify a session to the person reading
            # it; the name is the address they gave it, and an unnamed one
            # falls back to the same short id `onit sessions` prints.
            self.session_name = session_label(self.session_id, sessions_base)
        else:
            # Create a new session
            self.session_id = str(uuid.uuid4())
            self.session_path = os.path.join(sessions_base, f"{self.session_id}.jsonl")
            os.makedirs(sessions_base, exist_ok=True)
            if not os.path.exists(self.session_path):
                with open(self.session_path, "w", encoding="utf-8") as f:
                    f.write("")
            # A name given for this run only: it is popped so a later write of
            # config_data cannot persist one session's name onto every session
            # that follows.
            #
            # The name that came back is the one the index actually stored,
            # which is not always the one asked for: two sessions may share a
            # name, and the second gets a suffix.  Kept on the instance so a
            # caller that told the user "call it X" can correct itself.
            self.session_name = register_session(
                self.session_id, sessions_base, tag=self.config_data.pop("session_name", None)
            )

        # A session created with no name has none in the index either, and the
        # footer still has to say which row this is: fall back to the short id,
        # the same one `onit sessions` prints next to the row.
        if not self.session_name:
            self.session_name = session_label(self.session_id, sessions_base)

        # The other half of the session: what was done, not what was said.  A
        # new session gets an empty one rather than None, so every path below
        # can fold into it without a null check.
        self.run_state = RunState.load(state_path_for(self.session_path))

        configured_data_path = self.config_data.get("data_path")
        if configured_data_path:
            self.data_path = str(Path(configured_data_path).expanduser().resolve())
        else:
            self.data_path = str(Path.home() / "sandbox")
        os.makedirs(self.data_path, exist_ok=True)

    def _setup_file_server_url(self) -> None:
        """Compute file_server_url for file transfer via callback_url."""
        self.file_server_url = None
        mcp_host = self.config_data.get("mcp", {}).get("mcp_host")
        if mcp_host and self.config_data.get("web", False):
            import socket

            web_port = self.config_data.get("web_port", 9000)
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect((mcp_host, 80))
                local_ip = s.getsockname()[0]
                s.close()
            except Exception:
                local_ip = "127.0.0.1"
            self.file_server_url = f"http://{local_ip}:{web_port}"

    def _setup_config_fields(self) -> None:
        """Assign remaining configuration fields from config_data."""
        self.template_path = self.config_data.get("template_path", None)
        self.topic = self.config_data.get("topic", None)
        self.prompt_intro = self.config_data.get("prompt_intro", None)
        self.max_documents = int(self.config_data.get("max_documents", DEFAULT_MAX_DOCUMENTS))
        self.history_turns = int(self.config_data.get("history_turns", 6))
        self.prompt_in_process = bool(self.config_data.get("prompt_in_process", True))
        self.timeout = self.config_data.get("timeout", None)  # default timeout 300 seconds
        if self.timeout is not None and self.timeout < 0:
            self.timeout = None  # no timeout
        self.show_logs = self.config_data.get("show_logs", False)
        self.show_intermediate = self.config_data.get("show_intermediate", False)
        self.stream = self.config_data.get("stream", True)
        self.loop = self.config_data.get("loop", False)
        self.period = float(self.config_data.get("period", 20.0))
        self.task = self.config_data.get("task", None)
        self.web = self.config_data.get("web", False)
        self.web_port = self.config_data.get("web_port", 9000)
        self.web_google_client_id = self.config_data.get("web_google_client_id", None)
        self.web_google_client_secret = self.config_data.get("web_google_client_secret", None)
        # Nullify placeholder credentials so auth is cleanly disabled
        for attr in ("web_google_client_id", "web_google_client_secret"):
            val = getattr(self, attr, None)
            if val and "YOUR_" in str(val).upper():
                setattr(self, attr, None)
        self.web_allowed_emails = self.config_data.get("web_allowed_emails", None)
        self.web_require_auth = bool(self.config_data.get("web_require_auth", True))
        self.web_title = self.config_data.get("web_title", "OnIt Chat")
        self.web_ga_measurement_id = self.config_data.get("web_ga_measurement_id", None)
        # Generated pages run in a sandboxed frame in the reply; set false to
        # keep them as source and a download instead.
        self.web_html_preview = bool(self.config_data.get("web_html_preview", True))
        # Text to speech. Available by default in both UIs; the speaker
        # toggle in the UI is what actually turns speaking on, and the
        # Kokoro weights only download when it is used. Set web_tts: false
        # to remove the endpoint and the toggle entirely.
        self.web_tts = bool(self.config_data.get("web_tts", True))
        self.web_tts_summarize = bool(self.config_data.get("web_tts_summarize", True))
        _voice = self.config_data.get("voice") or {}
        self.voice = _voice if isinstance(_voice, dict) else {}
        self.agent_name = self.config_data.get("agent_name", "OnIt")
        self.developer = self.config_data.get("developer", "Rowel Atienza")

    def load_session_history(
        self, max_turns: int | None = None, session_path: str | None = None
    ) -> list[dict]:
        """Load recent session history from the JSONL session file.

        Args:
            max_turns: Maximum number of recent task/response pairs to return.
                Defaults to the configured ``history_turns``. Every pair is
                replayed in full on every request, so the depth is a running
                cost on each turn of every task, not a one-off.
            session_path: Optional override path to the session file.

        Returns:
            A list of dicts with 'task' and 'response' keys, oldest first.
        """
        if max_turns is None:
            max_turns = self.history_turns
        effective_path = session_path or self.session_path
        history = []
        try:
            if os.path.exists(effective_path):
                # Read the tail, not the whole file.  Sessions grow without
                # bound and this runs before the first token of every task;
                # parsing the entire JSONL to return the last few pairs made
                # startup latency a function of session age.  Chunks are read
                # backwards from the end until enough pairs are found or the
                # file head is reached; a partial line at a chunk boundary is
                # carried over to the previous chunk, so no record is lost.
                _CHUNK = 64 * 1024
                with open(effective_path, "rb") as f:
                    f.seek(0, os.SEEK_END)
                    pos = f.tell()
                    remainder = b""
                    while pos > 0 and len(history) < max_turns * 2:
                        step = min(_CHUNK, pos)
                        pos -= step
                        f.seek(pos)
                        chunk = f.read(step) + remainder
                        lines = chunk.split(b"\n")
                        # The first element is a partial line unless we are at
                        # the file start; keep it for the next chunk back.
                        remainder = lines[0] if pos > 0 else b""
                        for line in reversed(lines[1:] if pos > 0 else lines):
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                entry = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if "task" in entry and "response" in entry:
                                history.append(entry)
                history.reverse()
        except Exception:
            pass
        # return only the most recent turns
        return history[-max_turns:]

    def _chat_kwargs(
        self,
        *,
        metrics: dict,
        run_state: "RunState",
        chat_ui: ChatUIProtocol | None,
        verbose: bool,
        data_path: str,
        session_id: str,
        session_history: list,
        background_verify=None,
        stream: bool | None = None,
        with_prompt_intro: bool = True,
        task: str | None = None,
    ) -> dict:
        """Build the kwargs dict handed to chat().

        One builder for every chat() caller — process_task, run_loop,
        agent_session — so the serving defaults, the SERVING_PASSTHROUGH
        forwarding and the optional keys cannot drift apart again.  Each
        caller supplies only what is genuinely its own: the accounting
        sinks, the UI, and where history comes from.

        Args:
            metrics: Caller-owned dict TurnMetrics fills in turn by turn.
            run_state: The run's RunState, read back after chat() returns.
            chat_ui: The UI chat() reports through (None for loop mode).
            verbose: Whether chat() narrates its steps.
            data_path: Working directory for tool file access.
            session_id: Session identifier for state and sandbox routing.
            session_history: Recent turns, from load_session_history().
            background_verify: Optional sink chat() hands deep checks to;
                omitted from the kwargs entirely when None.
            stream: Streaming request.  None inherits the config's
                ``stream`` setting; a value overrides it.
            with_prompt_intro: False drops the configured prompt intro
                from the kwargs, leaving chat()'s default in place.
            task: The task being run, when the caller knows it.  Used only
                to retrieve Loop A's recalled episodes; a caller that has
                no task to hand gets no recall, which is the right answer
                rather than a guess at one.

        Returns:
            The kwargs dict for chat().
        """
        kwargs = {
            "metrics": metrics,
            "run_state": run_state,
            "chat_ui": chat_ui,
            "verbose": verbose,
            "data_path": data_path,
            "session_id": session_id,
            "session_history": session_history,
            "max_tokens": self.model_serving.get("max_tokens", DEFAULT_MAX_TOKENS),
            "max_context_tokens": self.model_serving.get("max_context_tokens", None),
            "stream": self.stream if stream is None else stream,
        }
        for _k in SERVING_PASSTHROUGH:
            if _k in self.model_serving:
                kwargs[_k] = self.model_serving[_k]
        if with_prompt_intro and self.prompt_intro:
            kwargs["prompt_intro"] = self.prompt_intro
        if background_verify is not None:
            kwargs["background_verify"] = background_verify
        # The config rides to chat() so the harness tool set can gate
        # wiki_search on the same autonomy ladder everything else reads.
        kwargs["config_data"] = self.config_data
        self._attach_learned_context(run_state, session_id, task)
        self._attach_playbook(run_state, session_id)
        return kwargs

    def _attach_learned_context(
        self, run_state: Any, session_id: str, task: str | None = None
    ) -> None:
        """Put Loop A's recalled episodes on the run state, if any.

        Called from ``_chat_kwargs`` so that every path into the model gets
        the same treatment: there is one place that decides what the agent
        is told, and a second place would be a second opinion.

        The block is built once per run, not once per turn: the episodes
        are a property of the task, and re-retrieving them for every turn
        of a ten-turn run would spend the same tokens ten times to say the
        same thing.

        Best-effort and never fatal.  A store that cannot be read, a
        tokenizer that raises, a budget that cannot be computed -- all of
        them mean "no memory this run", never "the task failed".  At
        autonomy 0 and 1 this is a no-op, and the run's requests are
        byte-for-byte what they were before any of this existed.
        """
        try:
            from .learn import memory as _memory
            from .learn.config import ADAPT, autonomy

            if autonomy(self.config_data) < ADAPT or not _memory.enabled(self.config_data):
                return
            from .learn.recall import build_context

            owner = None
            try:
                from .sessions import get_session_owner

                owner = get_session_owner(session_id, os.path.dirname(self.session_path))
            except Exception:
                owner = None
            model = self.model_serving.get("model") or None
            context = build_context(
                task or "", config_data=self.config_data, owner=owner, model=model
            )
            # The memory wiki rides with the recall block, in the same
            # volatile half and under the same untrusted-marker
            # discipline.  On a hit the block carries the page's facts
            # under the provisional-answer banner; otherwise the index
            # digest.  Appended rather than replacing: the episodes are
            # history, the wiki is distilled state, and both belong in
            # front of the task.
            wiki = ""
            wiki_hit = False
            try:
                from .learn import memory as _memory

                wiki_context = _memory.build_context(task or "", self.config_data)
                wiki = wiki_context["text"]
                wiki_hit = bool(wiki_context["hit"])
            except Exception as wiki_error:
                logger.debug("memory wiki not attached: %s", wiki_error)
            if not context["text"] and not wiki:
                return
            run_state.learned_context = (
                context["text"] + ("\n" + wiki if wiki else "")
            ).strip() + "\n"
            run_state.learned_episodes = context["ids"]
            if wiki_hit:
                # The fast-path flag: chat() reads it to schedule the
                # deep check even when the fast fact-check pass would
                # otherwise skip a run with no gathered evidence.  A
                # memory answer is a claim with provenance, never a
                # verified answer.
                run_state.wiki_hit = True
        except Exception as e:
            logger.debug("learned context not attached: %s", e)

    def _pin_playbook(self, session_id: str) -> str:
        """The playbook block for this session, pinned on first use.

        The playbook is a *static* block: it rides at the tail of the
        instruction's static half, where the prefix cache lives.  That
        makes one rule load-bearing, and it is the reason the block is
        pinned rather than rebuilt: the bytes must not move between the
        turns of one session, or the cache misses for the rest of the
        conversation.

        So it is built once per *session*, not once per turn and not once
        per task.  The first task of a session picks the version; every
        later task of the same session uses the same one, and the version
        number is what the trajectory record carries, so a later run can
        ask whether the runs that saw v7 did better than the runs that
        saw v6.

        The pin lives on the OnIt instance, not in the run state, because
        it has to outlive the run: a run state is per-task, and a
        per-task playbook would change the static bytes per task and
        cost the cache on every task of every session.

        The instance is shared -- in web mode one OnIt sits behind every
        session -- and a playbook carries owner-private bullets, so the
        pin is cached *per owner*, not per instance.  A single slot would
        hand the first session's playbook to every other session on the
        same instance, and the private bullets of one tenant would ride
        in the prompts of another.

        Best-effort, like every other loop here: a playbook that cannot
        be read means "no playbook", never "the task failed".
        """
        owner = None
        try:
            from .sessions import get_session_owner

            owner = get_session_owner(session_id, os.path.dirname(self.session_path))
        except Exception:
            owner = None
        # The cache is keyed by the owner, with ``None`` for the
        # ownerless default, so the global playbook and each private
        # one each get their own slot.
        key = owner
        if self._playbook_pinned and self._playbook_owner == key:
            return self._playbook_context
        try:
            from .learn.config import ADAPT, autonomy

            if autonomy(self.config_data) < ADAPT:
                return ""
            from .learn.playbook import build_context

            cached = self._playbook_by_owner.get(key)
            if cached is not None:
                self._playbook_pinned = True
                self._playbook_context = cached["text"]
                self._playbook_items = list(cached["ids"])
                self._playbook_version = cached["version"]
                self._playbook_owner = key
                return self._playbook_context
            context = build_context(config_data=self.config_data, owner=owner)
            self._playbook_by_owner[key] = {
                "text": context["text"],
                "ids": list(context["ids"]),
                "version": context["version"],
            }
            self._playbook_pinned = True
            self._playbook_context = context["text"]
            self._playbook_items = list(context["ids"])
            self._playbook_version = context["version"]
            self._playbook_owner = key
            return self._playbook_context
        except Exception as e:
            logger.debug("playbook not pinned: %s", e)
            return ""

    def _wiki_available(self) -> bool:
        """Whether this run offers wiki_search.

        The same gate the harness tool set applies (chat() resolves it
        again for its own payload): autonomy >= adapt, and the store has
        pages.  Best-effort -- a store that cannot be read offers no
        tool, and a prompt that promised one would be a lie.
        """
        try:
            from .learn import memory as _memory
            from .learn.config import ADAPT, autonomy

            return autonomy(self.config_data) >= ADAPT and bool(
                _memory.list_pages(self.config_data)
            )
        except Exception:
            return False

    def _attach_playbook(self, run_state: Any, session_id: str) -> None:
        """Put the pinned playbook on the run state, for the record.

        The *text* is already in the instruction by the time this runs;
        what this adds is the bookkeeping: which version, and which
        bullets.  Without the bullet ids the run cannot be credited or
        blamed for the playbook it was shown, and the counters on the
        bullets would be guesswork.
        """
        try:
            from .learn.config import ADAPT, autonomy

            if autonomy(self.config_data) < ADAPT:
                return
            self._pin_playbook(session_id)
            run_state.playbook_context = self._playbook_context
            run_state.playbook_items = list(self._playbook_items)
            run_state.playbook_version = self._playbook_version
        except Exception as e:
            logger.debug("playbook not attached: %s", e)

    async def run(self) -> None:
        """Run the OnIt agent session"""
        try:
            self.input_queue = asyncio.Queue(maxsize=10)
            self.output_queue = asyncio.Queue(maxsize=10)
            self.status = "running"
            if self.loop:
                await self.run_loop()
            else:
                if self.web and hasattr(self.chat_ui, "launch"):
                    self.chat_ui.launch(asyncio.get_event_loop())
                    # Web sessions call process_task() directly; keep loop alive
                    while self.status == "running":
                        await asyncio.sleep(1)
                else:
                    client_to_agent_task = asyncio.create_task(self.client_to_agent())
                    await asyncio.gather(client_to_agent_task)
        except Exception:
            pass
        finally:
            self.status = "stopped"
            try:
                from onit.type.tools import close_pooled_clients

                await close_pooled_clients()
            except Exception:
                pass

    async def process_task(
        self,
        task: str,
        images: list[str] | None = None,
        session_path: str | None = None,
        data_path: str | None = None,
        stream_callback=None,
        stream_complete_callback=None,
        stream_throttle: int = 0,
        stats: dict | None = None,
        tool_status_callback=None,
        tool_result_callback=None,
        answer_start_callback=None,
        correction_callback=None,
        think_callback=None,
        approval_callback=None,
        session_id: str | None = None,
    ) -> str:
        """Process a single task and return the response string.

        Args:
            task: The user task/message to process.
            images: Optional list of image file paths.
            session_path: Optional override for session history file path.
            data_path: Optional override for data directory path.
            stream_callback: Optional callback ``(token, full_content) -> None``
                called for each streamed token so callers can deliver incremental
                updates to their clients (web UI, A2A, etc.).
            stream_complete_callback: Optional callback ``(content, tok_s) -> None``
                called when a streaming phase ends (before tool calls begin).
            stream_throttle: When > 0, only invoke ``stream_callback`` every N
                tokens to avoid flooding (useful for A2A SSE).
            tool_status_callback: Optional callback ``(status_text) -> None``
                called when a tool starts/stops to show activity indicators.
            tool_result_callback: Optional callback ``(tool_name, result) -> None``
                called with each tool's raw output, letting callers treat it as
                sourced material (the web UI verifies emails against it).
            answer_start_callback: Optional callback ``() -> None`` fired when
                the model starts writing prose after its tools have run — the
                moment the answer begins, as opposed to the moment the run ends.
            correction_callback: Optional callback ``(answer, note) -> None``
                called if the fact-check that keeps running after this returns
                finds something. Passing it is what turns that check on: a
                caller with no way to show a late correction should not be
                paying for one. It is called at most once, and never after the
                same session starts another task.
            think_callback: Optional callback ``(token) -> None`` called for
                each reasoning token, kept apart from ``stream_callback`` so
                the caller can show the model's working without it landing in
                the answer.
            approval_callback: Optional ``async (request) -> "once"|"session"
                |"deny"`` asked before a command the policy will not run on
                its own authority. Passing it is what makes those commands
                possible at all: a caller that cannot reach a person leaves it
                unset and every such command is refused, which is what a
                scheduled or headless run should do.
        """
        # Use per-chat overrides if provided, otherwise fall back to instance defaults
        effective_session_path = session_path or self.session_path
        effective_data_path = data_path or self.data_path

        # Still timed: it sits in front of the first token of every task, and
        # nothing else measures it.
        _instruction_start = time.monotonic()
        instruction = await self._assistant_instruction(
            task, effective_data_path, session_path=effective_session_path
        )
        _instruction_s = time.monotonic() - _instruction_start

        # Use a StreamingAdapter when streaming tokens or tracking tool status.
        _adapter = None
        if (
            ((stream_callback or think_callback) and self.stream)
            or tool_result_callback
            or approval_callback
        ):
            _adapter = StreamingAdapter(
                on_token=stream_callback,
                on_complete=stream_complete_callback,
                on_think=think_callback,
                show_logs=self.show_logs,
                throttle_tokens=stream_throttle,
                on_tool_status=tool_status_callback,
                on_tool_result=tool_result_callback,
                on_answer_start=answer_start_callback,
                on_correction=correction_callback,
                on_approval=approval_callback,
            )

        effective_session_id = session_id or self.session_id
        # Whatever was still being checked for this session is about to be
        # answering a question nobody asked any more.
        self._cancel_background_check(effective_session_id)
        _metrics: dict = {}
        # This task's run state, read back below to persist what it did.  Fresh
        # per task on purpose: the repeated-call ceiling counts against it, and
        # a session's accumulated history would spend that budget before the
        # task made its first call.
        _run_state = RunState()
        # Collected rather than started: the deep check amends the answer this
        # method has not saved yet, so it is handed to the loop below only once
        # there is a saved answer for it to amend.
        _deep_checks: list = []
        kwargs = self._chat_kwargs(
            metrics=_metrics,
            run_state=_run_state,
            chat_ui=_adapter,
            verbose=self.verbose or self.show_logs,
            data_path=effective_data_path,
            session_id=effective_session_id,
            session_history=self.load_session_history(session_path=effective_session_path),
            background_verify=_deep_checks.append if correction_callback else None,
            task=task,
        )
        last_response = await _chat_with_failover(
            self,
            instruction=instruction,
            kwargs=kwargs,
            session_key=effective_session_id,
            images=images,
        )

        # Flush any pending async streaming events (e.g. A2A) before
        # returning, so the client sees all partial updates before the
        # final completed message.
        if _adapter:
            await _adapter.flush()

        # Telemetry is reported whether or not the task succeeded — a run that
        # ended in a retry loop is exactly the one worth looking at.
        _metrics["instruction_s"] = round(_instruction_s, 3)
        if stats is not None:
            stats["metrics"] = _metrics
            stats["tokens_per_second"] = decode_rate(_metrics)
            # What answered, for the run's stats line.  Set here rather than
            # read back off the adapter because a run without a UI has none,
            # and the web footer is built after chat() has returned.
            stats["model_name"] = getattr(_adapter, "model_name", "") or ""
            stats["provider_name"] = getattr(_adapter, "provider_name", "") or ""
        logger.info(
            "task timing: instruction %.2fs | %s", _instruction_s, summarize_metrics(_metrics)
        )

        if not last_response or not remove_tags(last_response).strip():
            logger.error(
                "chat() returned empty/None after %d failover attempts across hosts: %s",
                MAX_FAILOVER_ATTEMPTS,
                ", ".join(self.load_balancer.hosts),
            )
            for _stale in _deep_checks:
                _stale.close()
            # A run that spent thirty turns and came back with nothing is
            # exactly the run the next task should know about.
            self._persist_run_state(_run_state, effective_session_path)
            return "I am sorry \U0001f614. Could you please rephrase your question?"

        response = remove_tags(last_response)
        try:
            with open(effective_session_path, "a", encoding="utf-8") as f:
                session_data = {
                    "task": _redact_secrets(task),
                    "response": _redact_secrets(response),
                    "timestamp": asyncio.get_event_loop().time(),
                }
                f.write(json.dumps(session_data) + "\n")
        except Exception:
            pass
        # Update session index (auto-tag on first message, track turns)
        try:
            from .sessions import update_session

            effective_sid = session_id or self.session_id
            sessions_dir = os.path.dirname(effective_session_path)
            update_session(effective_sid, task=task, sessions_dir=sessions_dir)
            self._refresh_session_label(effective_sid, sessions_dir)
        except Exception:
            pass
        self._persist_run_state(_run_state, effective_session_path)
        self._record_trajectory(
            task,
            response,
            _metrics,
            effective_session_path,
            session_id or self.session_id,
            _adapter,
            run_state=_run_state,
        )
        # The agent just finished a task.  This is the idle window the
        # dreaming pass runs in: the trigger is
        # "idle > N episodes", the lock keeps two instances out of one
        # pass, and a task that arrives mid-dream preempts it (the
        # watermark makes the next pass pick up where this one stopped).
        # Fire-and-forget: a dream pass is background maintenance, and a
        # task that answered must not wait on bookkeeping.
        self._schedule_dream()
        # The answer is saved, so the check behind it now has something to
        # correct.  Anything the run collected earlier belonged to an attempt
        # that was retried over, and is closed rather than run.
        for _stale in _deep_checks[:-1]:
            _stale.close()
        if _deep_checks:
            self._schedule_background_check(
                effective_session_id, _deep_checks[-1], effective_session_path
            )
        return response

    # ── fact-checks that outlive the answer ────────────────────────────────
    #
    # The fast check decides what the user reads; this owns the slow one that
    # keeps going behind it.  Two rules make it safe to run at all: it belongs
    # to exactly one session, and the next thing that session does ends it.  A
    # correction to an answer the user has already moved past is not worth the
    # tokens, and arriving late next to a newer answer it does not describe is
    # worse than not arriving.

    def _schedule_background_check(self, session_id: str, coro, session_path: str) -> None:
        """Own a deep check for this session, replacing any still running.

        Showing the correction is not this method's job — the check tells the
        UI itself, through the same object that was told it had started.  What
        happens here is the half a UI cannot do: making the saved conversation
        agree with what the user was just shown.
        """
        self._cancel_background_check(session_id)

        async def _run():
            try:
                answer, note = await coro
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning("Background fact-check failed: %s", e)
                return
            if not note:
                return
            # The session file holds what the next turn is built from, so a
            # correction that is not written there is one the model will
            # contradict later, citing itself.
            self._amend_last_response(session_path, answer)

        task = asyncio.ensure_future(_run())
        self.background_checks[session_id] = task
        task.add_done_callback(
            lambda t, sid=session_id: (
                self.background_checks.pop(sid, None)
                if self.background_checks.get(sid) is t
                else None
            )
        )

    def _cancel_background_check(self, session_id: str) -> None:
        """End the check still running for this session, if there is one."""
        task = self.background_checks.pop(session_id, None)
        if task and not task.done():
            task.cancel()

    def cancel_background_checks(self) -> None:
        """End every one of them — shutdown, or a session being torn down."""
        for session_id in list(self.background_checks):
            self._cancel_background_check(session_id)

    # ── dreaming: the consolidation pass that runs when the agent is idle ────
    #
    # The wiki is written by exactly one writer — the dream pass — and the
    # pass runs exactly when nothing else is.  A task that starts mid-dream
    # preempts it: the lock is released by the pass's own completion, the
    # watermark says what was processed, and the next idle window resumes.
    # One dream task per process, replaced rather than queued: two queued
    # passes would both wake to an idle queue and both try to consolidate
    # the same window.

    _dream_task: Any = PrivateAttr(default=None)

    def _schedule_dream(self) -> None:
        """Kick a dream pass if one is owed and none is running."""
        try:
            from .learn import dream as _dream
            from .learn.config import ADAPT, autonomy

            if autonomy(self.config_data) < ADAPT:
                return
            if not _dream.dream_enabled(self.config_data):
                return
            if self._dream_task is not None and not self._dream_task.done():
                return
            if not _dream.should_dream(self.config_data):
                return
            self._dream_task = asyncio.ensure_future(self._run_dream())
        except Exception as e:
            logger.debug("dream not scheduled: %s", e)

    async def _run_dream(self) -> None:
        """The dream pass itself.  Best-effort: a failed pass is a pass
        that did less, never a failed task — no task is running."""
        try:
            from .learn import dream as _dream

            result = await _dream.run_dream(self.config_data)
            if result.get("ran"):
                logger.info(
                    "Dream pass %s: %s session(s), %s fact(s), %s page(s) created",
                    result.get("pass"),
                    result.get("sessions"),
                    result.get("verified"),
                    result.get("pages_created"),
                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug("dream pass failed: %s", e)

    @staticmethod
    def _amend_last_response(session_path: str, answer: str) -> None:
        """Rewrite the last saved answer in place.

        The session file is append-only JSONL and the correction belongs to the
        turn already in it, not to a new one: a second record would replay to
        the model as though the assistant had answered twice.
        """
        if not session_path or not answer:
            return
        try:
            with open(session_path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
            while lines and not lines[-1].strip():
                lines.pop()
            if not lines:
                return
            record = json.loads(lines[-1])
            # A fact-check correction is model output; it can restate a
            # credential that appeared earlier in the conversation.  Redact at
            # the write site, like every other path into the session file.
            record["response"] = _redact_secrets(answer)
            record["fact_checked"] = True
            lines[-1] = json.dumps(record)
            with open(session_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except Exception as e:
            logger.warning("Could not amend the saved answer: %s", e)

    # ── run state: what the session has already done ───────────────────────
    #
    # The session file records the conversation and ``_record_trajectory``
    # records the run for offline learning.  Neither is readable by the agent
    # itself on the next task, which is what this closes: a resumed session
    # that knows it already ran ``local_search`` eleven times and stopped at
    # the turn limit does not start over from the same place.

    def _persist_run_state(self, state: Any, session_path: str) -> None:
        """Fold a finished run into its session's state file.

        Best-effort throughout, like the trajectory writer above: a task that
        answered must not be reported as failed because a bookkeeping file
        could not be written.
        """
        path = state_path_for(session_path)
        if state is None or not path:
            return
        try:
            # One OnIt serves many sessions in web mode, so the file — not the
            # in-memory copy — is the source of truth for any session but the
            # one this process was started on.
            own = bool(
                self.session_path
                and os.path.abspath(session_path) == os.path.abspath(self.session_path)
            )
            session_state = (
                self.run_state if own and self.run_state is not None else RunState.load(path)
            )
            session_state.merge(state)
            session_state.save(path)
            if own:
                self.run_state = session_state
        except Exception as e:
            logger.debug("run state not persisted: %s", e)

    def _prior_run_note(self, session_path: str | None = None) -> str:
        """What to tell the next task about the ones before it, or ""."""
        try:
            effective = session_path or self.session_path
            own = bool(
                self.session_path
                and effective
                and os.path.abspath(effective) == os.path.abspath(self.session_path)
            )
            state = (
                self.run_state
                if own and self.run_state is not None
                else RunState.load(state_path_for(effective))
            )
            return state.resume_note()
        except Exception as e:
            logger.debug("prior run note unavailable: %s", e)
            return ""

    def _record_trajectory(
        self,
        task: str,
        response: str,
        metrics: dict,
        session_path: str,
        session_id: str,
        adapter,
        run_state: Any = None,
    ) -> None:
        """Write what this task actually did to the trajectory store.

        The session file above keeps the conversation; this keeps the run — the
        tool calls and their outcomes, the turn-by-turn token counts, the
        retries.  Nothing downstream of it exists yet, which is exactly why it
        has to start now: the loops in ``docs/self-improvement/SELF_IMPROVEMENT_PLAN.md`` can only
        learn from runs that were recorded before they were written.

        Off unless the autonomy level is ``observe`` or higher, and best-effort
        either way — a task that answered must not be reported as failed
        because a log line could not be written.
        """
        try:
            from .learn import record_task, recording_enabled

            if not recording_enabled(self.config_data):
                return
            from .sessions import _turn_count_from_jsonl, get_session_owner

            sessions_dir = os.path.dirname(session_path)
            record_task(
                session_id=session_id,
                # The session file was just appended to, so its line count is
                # this task's turn number.
                turn=_turn_count_from_jsonl(session_path),
                task=task,
                response=response,
                metrics=metrics,
                config_data=self.config_data,
                tools_available=sorted(self.tool_registry.tools) if self.tool_registry else [],
                owner=get_session_owner(session_id, sessions_dir),
                topic_hint=self.topic,
                # The configured model may be unset and resolved from the
                # endpoint; the adapter carries whatever actually answered.
                model=getattr(adapter, "model_name", None) or self.model_serving.get("model"),
                # Whether the loop finished or gave up — the one signal the
                # metrics cannot supply.  Taken from the run's own state rather
                # than re-derived, so the two records of how a run ended cannot
                # drift apart (docs/HARNESS_CAPABILITIES.md §8.2, step 6).
                stop_reason=getattr(run_state, "stop_reason", None),
                # What the agent was shown, so a later run can ask whether
                # being shown it helped.  This is the credit-assignment
                # hook: without it, "did the recall work" is a question
                # with no data behind it.
                playbook_version=getattr(run_state, "playbook_version", None),
                episodes_used=list(getattr(run_state, "learned_episodes", None) or []),
                # Which playbook bullets the run was shown, so the run
                # can be credited or blamed for them afterwards.
                playbook_items=list(getattr(run_state, "playbook_items", None) or []),
            )
            # Credit the playbook bullets this run was shown.  The
            # counters on a bullet are the only thing that lets a later
            # run ask whether the bullet earned its place, so this is
            # where the loop closes.  Best-effort: a playbook that
            # cannot be written back is not a failed task.
            self._credit_playbook(run_state, metrics)
        except Exception as e:
            logger.debug("trajectory not recorded: %s", e)

    def _credit_playbook(self, run_state: Any, metrics: dict) -> None:
        """Credit or blame the playbook bullets this run was shown.

        The credit is coarse -- every bullet shown in a good run gets it
        -- and that is deliberate: it is the honest strength of the
        evidence.  A run that went well is evidence that the bullets it
        was shown were not harmful; it is not proof that any one of them
        was the reason.

        The signal is the one the user gave, not the one a model gave.
        The verifier's verdict is a model reading an answer; the
        implicit signal is what the user did next, and it is the one
        piece of evidence the agent cannot influence.

        The write is to the *owner's* playbook when there is one, and to
        the global one otherwise -- the same scope the bullets were
        drawn from, so the counters land on the bullets they belong to.
        """
        try:
            items = list(getattr(run_state, "playbook_items", None) or [])
            if not items:
                return
            from .learn.config import ADAPT, autonomy

            if autonomy(self.config_data) < ADAPT:
                return
            from .learn.playbook import (
                attribute,
                decay,
                global_path,
                owner_path,
                read_playbook,
                write_playbook,
            )

            signals = run_state.__dict__.get("signals") or {}
            helped = hurt = 0
            # The run's own outcome, read the same way the corpus
            # labelling reads it.
            verifier = (metrics or {}).get("verify_issues")
            if (metrics or {}).get("verify_s"):
                if int(verifier or 0) > 0:
                    hurt = 1
                else:
                    helped = 1
            if helped == 0 and hurt == 0:
                # No evidence either way: the bullet was used, which is
                # worth knowing, but it is not credited or blamed.
                helped = 0
                hurt = 0
            owner = None
            try:
                from .sessions import get_session_owner

                owner = get_session_owner(
                    getattr(self, "session_id", None) or "", os.path.dirname(self.session_path)
                )
            except Exception:
                owner = None
            path = owner_path(owner, self.config_data) if owner else global_path(self.config_data)
            playbook = read_playbook(path)
            if not playbook["items"]:
                return
            attribute(playbook["items"], items, helped=helped, hurt=hurt)
            decay(playbook["items"])
            write_playbook(path, playbook)
        except Exception as e:
            logger.debug("playbook not credited: %s", e)

    async def run_loop(self) -> None:
        """Run the OnIt agent in loop mode, executing a task repeatedly."""
        if not self.task:
            raise ValueError("Loop mode requires a 'task' to be set in the config.")

        print(f"Loop mode: task='{self.task}', period={self.period}s (Ctrl+C to stop)")
        iteration = 0

        while True:
            try:
                iteration += 1
                start_time = asyncio.get_event_loop().time()

                print(f"--- Iteration {iteration} ---")
                instruction = await self._assistant_instruction(self.task)

                # call chat directly (no queues needed)
                _metrics: dict = {}
                _run_state = RunState()
                # Loop mode has no streaming consumer and takes no
                # prompt_intro override: both are forced off here rather
                # than inherited from the config.
                kwargs = self._chat_kwargs(
                    metrics=_metrics,
                    run_state=_run_state,
                    chat_ui=None,
                    verbose=self.verbose,
                    data_path=self.data_path,
                    session_id=self.session_id,
                    session_history=self.load_session_history(),
                    stream=False,
                    with_prompt_intro=False,
                    task=self.task,
                )
                endpoint = self.load_balancer.acquire(key=self.session_id)
                last_response = None
                try:
                    last_response = await chat(
                        host=endpoint.host,
                        host_key=endpoint.host_key,
                        model=endpoint.model,
                        endpoint_name=_account_label(endpoint),
                        instruction=instruction,
                        tool_registry=self.tool_registry,
                        think=self.model_serving.get("think", DEFAULT_THINK),
                        timeout=self.timeout,
                        **kwargs,
                    )
                finally:
                    self.load_balancer.release(endpoint, success=last_response is not None)

                if last_response is not None:
                    elapsed_time = asyncio.get_event_loop().time() - start_time
                    response = remove_tags(last_response)
                    print(f"\n[{AGENT_CURSOR}] ({elapsed_time:.2f}s)\n{response}\n")

                    # save to session JSONL
                    try:
                        with open(self.session_path, "a", encoding="utf-8") as f:
                            session_data = {
                                "task": _redact_secrets(self.task),
                                "response": _redact_secrets(response),
                                "timestamp": asyncio.get_event_loop().time(),
                            }
                            f.write(json.dumps(session_data) + "\n")
                    except Exception:
                        pass
                    # Loop mode runs one task over and over, which is the
                    # workload where comparing run to run says the most.
                    self._persist_run_state(_run_state, self.session_path)
                    self._record_trajectory(
                        self.task,
                        response,
                        _metrics,
                        self.session_path,
                        self.session_id,
                        None,
                        run_state=_run_state,
                    )

                # countdown timer before next iteration
                remaining = int(self.period)
                while remaining > 0:
                    print(f"\rNext in {remaining}s (Ctrl+C to stop)  ", end="", flush=True)
                    await asyncio.sleep(1)
                    remaining -= 1
                # sleep any fractional remainder
                frac = self.period - int(self.period)
                if frac > 0:
                    await asyncio.sleep(frac)
                print("\r" + " " * 40 + "\r", end="", flush=True)

            except asyncio.CancelledError:
                return
            except KeyboardInterrupt:
                return
            except Exception:
                await asyncio.sleep(self.period)

    async def _get_user_task(self, loop: asyncio.AbstractEventLoop) -> str:
        """Get user input from the appropriate UI (web or text)."""
        if self.web:
            return await self.chat_ui.get_user_input_async()
        try:
            return await loop.run_in_executor(None, self.chat_ui.get_user_input)
        except KeyboardInterrupt:
            # Ctrl+C at the prompt: exit the session cleanly rather than
            # unwinding with a traceback.
            raise EOFError from None

    async def _assistant_instruction(
        self, task: str, data_path: str | None = None, session_path: str | None = None
    ) -> str:
        """The agent instruction for ``task``.

        PromptsMCPServer hosts a single prompt, and that prompt is a pure
        function in this package: it assembles a string, holds no state, and
        does no I/O beyond creating the data directory.  Reaching it over MCP
        put a connection, an initialize handshake and a round trip in front of
        the first token of every task — the cost ``instruction_s`` exists to
        measure.  Call it directly, and leave the server up for clients outside
        this process.

        ``prompt_in_process: false`` restores the round trip, for a
        PromptsMCPServer running a customized prompt rather than this one.
        """
        args = {
            "task": task,
            "data_path": data_path or self.data_path,
            "template_path": self.template_path,
            "file_server_url": self.file_server_url,
            "topic": self.topic,
            "sandbox_available": self.sandbox_available,
            "local_search_available": self.local_search_available,
            "web_search_available": self.web_search_available,
            # Only claimed when chat() will actually offer them: the note tools
            # need a data_path to write under, and the toolset as a whole is
            # switched off by `serving.harness_tools: false`.
            "harness_tools_available": (
                bool(data_path or self.data_path) and self.model_serving.get("harness_tools", True)
            ),
            # Same rule again, and one more switch: the store can be turned off
            # without withdrawing the note tools.
            "result_store_available": (
                bool(data_path or self.data_path)
                and self.model_serving.get("harness_tools", True)
                and self.model_serving.get("result_store", True)
            ),
            # Needs no data_path: an interpreter needs somewhere to run, not
            # somewhere to write.
            "code_execution_available": (
                self.model_serving.get("harness_tools", True)
                and self.model_serving.get("code_execution", False)
            ),
            # The memory wiki: offered when the dreaming pass has written
            # pages and the autonomy level admits them.  Resolved here --
            # the same gate the harness tool set uses -- so the prompt
            # never describes a tool the run does not carry.
            "wiki_search_available": self._wiki_available(),
            "agent_name": self.agent_name,
            "developer": self.developer,
            "max_documents": self.max_documents,
            # What this session already did, from the run state beside its
            # session file.  Empty on the first task of a new session, which
            # is the common case and costs nothing.
            "prior_attempts": self._prior_run_note(session_path),
            # The playbook (Loop B).  It is a static block, so it is
            # pinned per session rather than rebuilt per task -- see
            # _pin_playbook.  Empty at autonomy 0 and 1, and empty when
            # there is no playbook to inject.
            "playbook": self._pin_playbook(getattr(self, "session_id", None) or ""),
        }
        if self.prompt_in_process:
            return await build_assistant_instruction(**args)
        # The fallback path reaches the prompt over MCP. A stdio server needs
        # its registered launch spec, not a bare URL — _transport_for builds
        # the pipe transport from it (one-shot: this round trip is all the
        # client is for).
        async with Client(_transport_for(self.prompt_url, shared=False)) as prompt_client:
            result = await prompt_client.get_prompt("assistant", args)
        return result.messages[0].content.text

    def _handle_successful_response(
        self, response: str, task: str, elapsed_time: str, loop: asyncio.AbstractEventLoop
    ) -> None:
        """Process a successful agent response: display it and save to session."""
        response = remove_tags(response).strip()
        # Skip empty responses — model returned nothing useful.
        if not response:
            # Surface any error from logs so user knows what went wrong
            error_detail = ""
            if hasattr(self.chat_ui, "execution_logs") and self.chat_ui.execution_logs:
                last_log = self.chat_ui.execution_logs[-1]
                if last_log.get("level") in ("error", "warning"):
                    error_detail = f": {last_log['message']}"
            self.chat_ui.add_message(
                "system",
                f"The model returned an empty response{error_detail}. Try rephrasing or providing more detail.",
                elapsed=elapsed_time,
            )
            return
        # If streaming already persisted the message via stream_end(), replace
        # it rather than adding a duplicate.  Matched on prefix, not equality,
        # and in both directions: the run can append to what it streamed — a
        # turn-limit notice, a resumed final answer — and it can also hand back
        # less than it streamed, because the answer is tag-stripped on the way
        # here and the strip can remove something stream_end() kept.  Either
        # way it is the same turn's answer, and an equality check posts it to
        # the panel a second time — the shortened copy landing under the full
        # one, which reads as an answer that was cut off.
        _last = self.chat_ui.messages[-1] if self.chat_ui.messages else None
        if (
            _last
            and hasattr(_last, "role")
            and _last.role == "assistant"
            and _last.content
            and (response.startswith(_last.content) or _last.content.startswith(response))
        ):
            # Rebuild the message as the UI's own type, without importing it.
            # The harness used to reach into onit.ui.text for the Message
            # dataclass, which made the terminal UI a compile-time dependency
            # of the agent loop.  ``type(_last)`` is whatever the front end
            # put in its own list, so this works for any UI whose message
            # type takes these five fields \u2014 and a UI that stores something
            # else simply falls through to add_message below.
            try:
                self.chat_ui.messages[-1] = type(_last)(
                    role=_last.role,
                    content=response,
                    timestamp=_last.timestamp,
                    elapsed=elapsed_time,
                    name=getattr(_last, "name", ""),
                )
            except TypeError:
                self.chat_ui.add_message("assistant", response, elapsed=elapsed_time)
        else:
            self.chat_ui.add_message("assistant", response, elapsed=elapsed_time)
        # Show local codebase path when sandbox generated code files
        if has_code_files(self.data_path):
            self.chat_ui.data_path = self.data_path
        # Record the run's stats for the panel footer.  A streamed turn has
        # already done this in stream_end(); recording again here is what gives
        # a non-streamed turn a line at all, and it reads the same sink either
        # way.  After the data_path update above, so the line names the
        # directory the run actually wrote to.  The meta line already carries
        # elapsed and rate on this path, so they are left off rather than
        # quoted twice.
        if hasattr(self.chat_ui, "record_run_stats"):
            self.chat_ui.record_run_stats(self.last_metrics, elapsed=0.0, token_rate=False)
        try:
            with open(self.session_path, "a", encoding="utf-8") as f:
                session_data = {
                    "task": _redact_secrets(task),
                    "response": _redact_secrets(response),
                    "timestamp": loop.time(),
                }
                f.write(json.dumps(session_data) + "\n")
        except Exception:
            pass
        try:
            from .sessions import update_session

            _dir = os.path.dirname(self.session_path)
            update_session(self.session_id, task=task, sessions_dir=_dir)
            self._refresh_session_label(self.session_id, _dir)
        except Exception:
            pass
        self._persist_run_state(self.last_run_state, self.session_path)
        self._record_trajectory(
            task,
            response,
            self.last_metrics,
            self.session_path,
            self.session_id,
            self.chat_ui,
            run_state=self.last_run_state,
        )
        if self.pending_deep_checks:
            self._schedule_background_check(
                self.session_id, self.pending_deep_checks.pop(), self.session_path
            )
            for _stale in self.pending_deep_checks:
                _stale.close()
            self.pending_deep_checks.clear()

    def _format_elapsed_time(self, elapsed_secs: float) -> str:
        """Format elapsed time string, including tokens/sec if available."""
        # Same accounting the streamed footer used, so re-rendering a message
        # from history does not quote a different rate than the run did.
        _tok_s = decode_rate(self.last_metrics)
        # Same shape as the web UI's per-answer meta line.
        if hasattr(self.chat_ui, "format_meta"):
            return self.chat_ui.format_meta(elapsed_secs, _tok_s)
        return f"{elapsed_secs:.2f}s"

    async def client_to_agent(self) -> None:
        """Handle client to agent communication"""

        agent_task = None
        loop = asyncio.get_event_loop()

        # While a turn runs, the terminal belongs to the watcher below: it is
        # the one reader, and a bare Enter it sees interrupts the run.  While
        # the prompt is up, the watcher is stopped and get_user_input owns the
        # terminal as before.  Only one reader at a time, and the watcher is
        # a parked thread rather than a poller, so nothing between turns and
        # nothing per-keystroke competes with the UI for the loop.
        watcher = _EnterWatcher()

        while True:
            try:
                task = await self._get_user_task(loop)
            except EOFError:
                # EOF or Ctrl+C at the prompt: leave the session cleanly.
                if not self.web:
                    self.chat_ui.console.print("Exiting chat session...", style="warning")
                if agent_task and not agent_task.done():
                    agent_task.cancel()
                self.cancel_background_checks()
                try:
                    watcher.stop()
                except Exception:
                    pass
                return

            if task.lower().strip() in self.stop_commands:
                if not self.web:
                    self.chat_ui.console.print("Exiting chat session...", style="warning")
                if agent_task and not agent_task.done():
                    agent_task.cancel()
                self.cancel_background_checks()
                break
            if not task or len(task) == 0:
                task = None
                continue

            # Backslash commands answer for the session itself — \help,
            # \setup, \model, \host.  They are handled here rather than sent
            # on, so they cost no tokens and leave no turn in the history the
            # next task replays.  Only in the text UI: WebApiUI.add_message is
            # a no-op, so the answer would go nowhere.
            if not self.web:
                # Imported here: slash commands are the terminal UI's, and
                # the harness must not import a front end at module level.
                from .ui.commands import dispatch as dispatch_command

                reply = await dispatch_command(self, task)
                if reply is not None:
                    self.chat_ui.add_message("system", reply)
                    continue

                # Research-loop mode (Loop E): while it is on, a plain
                # message is a research brief, not chat.  The preamble tells
                # the model what the prose is and what the loop is held to;
                # the user's text rides verbatim inside it.
                from .ui.research_mode import get as _mode_get, wrap_message as _mode_wrap

                _rm = _mode_get(self)
                if _rm is not None:
                    task = _mode_wrap(_rm, task)

            # A new question ends the check still running behind the last
            # answer.  Anything it had to say is about a screen the user has
            # already scrolled past, and it would land under the wrong answer.
            self._cancel_background_check(self.session_id)

            # clear all queues
            while not self.input_queue.empty():
                self.input_queue.get_nowait()
            while not self.output_queue.empty():
                self.output_queue.get_nowait()

            instruction = await self._assistant_instruction(task)

            # submit instruction with retry on API error
            start_time = loop.time()
            # Start the UI's own clock so streamed blocks can print elapsed
            # time before the turn returns here.
            if hasattr(self.chat_ui, "turn_start"):
                self.chat_ui.turn_start()
            # The interrupt gate for this turn: a bare Enter while it runs
            # sets it.  It is created before the watcher starts and waited
            # on inline in the turn wait, so there is no third task and no
            # polling of it anywhere.
            interrupt_event = asyncio.Event()
            while True:
                watcher.start(loop, interrupt_event)
                try:
                    agent_task = asyncio.create_task(self.agent_session())
                    await self.input_queue.put(instruction)

                    final_answer_task = asyncio.create_task(self.output_queue.get())
                    try:
                        await self._wait_turn(final_answer_task, interrupt_event, agent_task)
                    except KeyboardInterrupt:
                        # Ctrl+C mid-turn behaves like the bare-Enter
                        # interrupt: cancel the run, hand the prompt back,
                        # keep the session alive.  Without this the
                        # exception unwinds the whole client_to_agent task
                        # and asyncio.run re-raises it as a raw traceback.
                        interrupt_event.set()
                    if interrupt_event.is_set():
                        # Bare Enter mid-turn: cancel the run and tell the
                        # model's turn to stop.  The reply path below is
                        # skipped; the prompt comes straight back.
                        agent_task.cancel()
                        self.chat_ui.add_message("system", "Interrupted.")
                        break
                    response = final_answer_task.result()
                finally:
                    # Hand the terminal back to the prompt before anything
                    # prints: the watcher's raw read must be out of the way
                    # first, or its read could swallow the first keystrokes
                    # meant for the prompt.
                    watcher.stop()
                    if agent_task and not agent_task.done():
                        agent_task.cancel()

                if response is None:
                    # API error — auto-retry with backoff before giving up
                    error_detail = ""
                    if hasattr(self.chat_ui, "execution_logs") and self.chat_ui.execution_logs:
                        last_log = self.chat_ui.execution_logs[-1]
                        if last_log.get("level") in ("error", "warning"):
                            error_detail = f" ({last_log['message']})"

                    retry_delays = [30, 60, 120]
                    retry_succeeded = False
                    for attempt, delay in enumerate(retry_delays, 1):
                        self.chat_ui.add_message(
                            "system",
                            f"Unable to get a response from the model{error_detail}. Retrying in {delay}s (attempt {attempt}/{len(retry_delays)})...",
                        )
                        await asyncio.sleep(delay)

                        agent_task = asyncio.create_task(self.agent_session())
                        await self.input_queue.put(instruction)

                        final_answer_task = asyncio.create_task(self.output_queue.get())
                        try:
                            await self._wait_turn(final_answer_task, interrupt_event, agent_task)
                        except KeyboardInterrupt:
                            interrupt_event.set()
                        if interrupt_event.is_set():
                            agent_task.cancel()
                            self.chat_ui.add_message("system", "Interrupted.")
                            # Same turn interrupted again: fall through to
                            # the retry-succeeded branch with response None,
                            # which breaks out of the submit loop without
                            # printing a reply.
                            retry_succeeded = True
                            break

                        response = final_answer_task.result()
                        if response is not None:
                            retry_succeeded = True
                            break

                    if retry_succeeded:
                        # success on retry
                        elapsed_time = self._format_elapsed_time(loop.time() - start_time)
                        self._handle_successful_response(response, task, elapsed_time, loop)
                        break

                    # All retries exhausted — give up
                    self.chat_ui.add_message(
                        "system",
                        f"Unable to get a response from the model{error_detail} after {len(retry_delays)} retries. Giving up.",
                    )
                    break

                # success
                elapsed_time = self._format_elapsed_time(loop.time() - start_time)
                self._handle_successful_response(response, task, elapsed_time, loop)
                break

    async def _wait_turn(
        self,
        final_answer_task: asyncio.Task,
        interrupt_event: asyncio.Event,
        agent_task: asyncio.Task,
    ) -> None:
        """Wait for the turn's answer, waking at once on a bare Enter.

        The two awaits sit behind ``FIRST_COMPLETED``: either the answer
        lands or the user presses Enter, and whichever happens first ends
        the wait this instant.  No polling of the event anywhere — a waiting
        ``Event.get`` costs nothing, so the loop stays free for streaming
        tokens and spinner frames while the turn runs.
        """
        interrupt_wait = asyncio.create_task(interrupt_event.wait())
        try:
            done, _ = await asyncio.wait(
                [final_answer_task, interrupt_wait], return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            # The answer may have arrived first; its waiter must not be left
            # behind pending on the event, or the next turn's set() would
            # complete a task nobody is awaiting.
            interrupt_wait.cancel()
        # Re-raise the answer task's exception here, if it raised: the
        # caller reads .result() only on the no-interrupt path, so an
        # error that surfaced as an exception would otherwise vanish.
        if final_answer_task in done and final_answer_task.done():
            if not final_answer_task.cancelled():
                exc = final_answer_task.exception()
                if exc is not None:
                    raise exc

    async def agent_session(self) -> None:
        """Start the agent session with automatic failover on empty responses."""
        while True:
            try:
                instruction = await self.input_queue.get()
                self.last_metrics.clear()
                self.last_run_state = RunState()
                # The terminal is handed its correction by chat() itself — the
                # UI object there is the real one — so all that is collected
                # here is the check, to be started once the answer is saved.
                for _stale in self.pending_deep_checks:
                    _stale.close()
                self.pending_deep_checks.clear()
                kwargs = self._chat_kwargs(
                    metrics=self.last_metrics,
                    run_state=self.last_run_state,
                    chat_ui=self.chat_ui,
                    verbose=self.verbose,
                    data_path=self.data_path,
                    session_id=self.session_id,
                    session_history=self.load_session_history(),
                    background_verify=self.pending_deep_checks.append,
                    task=_task_from_instruction(instruction),
                )

                last_response = await _chat_with_failover(
                    self,
                    instruction=instruction,
                    kwargs=kwargs,
                    session_key=self.session_id,
                )

                # Normalize: if final response is empty/whitespace, treat as None
                if not last_response or not remove_tags(last_response).strip():
                    last_response = None

                if last_response is None:
                    await self.output_queue.put(None)
                    return
                await self.output_queue.put(f"<answer>{last_response}</answer>")
                return
            except asyncio.CancelledError:
                logger.warning("Agent session cancelled.")
                await _call_sandbox_stop(self.tool_registry, self.session_id)
                await self.output_queue.put(None)
                return
            except Exception as e:
                logger.error("Error in agent session: %s", e)
                if self.chat_ui and hasattr(self.chat_ui, "add_log"):
                    self.chat_ui.add_log(f"Agent error: {e}", level="error")
                await self.output_queue.put(None)
                return
