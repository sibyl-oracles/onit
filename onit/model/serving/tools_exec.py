"""Tool dispatch for the chat loop: executing a model's tool calls.

This module was extracted from ``chat.py`` (task 2.3 of the serving refactor).
It holds everything between "the model asked for a tool" and "the result is in
the conversation": budgets and decay for tool results, the approval gate,
repeated-call steering, sequential and parallel execution, and the fallback
parsers for a model that emitted a tool call as raw text instead of the
structured form.

Everything here is re-exported by ``chat.py``; imports from ``chat`` keep
working unchanged.
"""

import asyncio
import base64
import contextlib
import importlib
import json
import logging
import mimetypes
import os
import re
import time
import types
import uuid
from typing import Any, List, Optional

from openai import APITimeoutError

from .messages import _reasoning_text
from .results import CONTINUATION_PREFIX, handle_of, is_continued, is_decayed
from ...contract.protocol import ChatUIProtocol
from ...lib.schema import coerce_arguments, validate_arguments
from ...learn import describe_tool_call, redact_tool_args


logger = logging.getLogger(__name__)


# Tool results kept at full length; older ones are trimmed to their opening.
# 2 rather than 3: older results already carry a handle (or a re-call path),
# so the third full copy was the most expensive of the three and the least
# likely to be read again.
TOOL_RESULT_KEEP_FULL = 2
# Enough for the head of a search page to be evidence rather than just a table
# of contents: a chunk is DEFAULT_CHUNK_SIZE (1600) characters, so this holds
# the top three ranked passages once JSON escaping is paid for. At 1500 the
# surviving head of a local_search result was its document summaries alone —
# every matched passage fell outside it, leaving the model a list of titles and
# no quotes, which is the one thing worse than dropping the result entirely.
# Still trims a maximum-size (MAX_TOOL_RESPONSE) result to ~37%.  4,000
# rather than 6,000: local_search now puts the ranking and document openings
# first, so the head no longer needs three full passages to stay evidence.
TOOL_RESULT_DECAY_CHARS = 4000
# What a decayed result says when there is no handle behind it — a run with no
# result store, or a result that was small enough to pass through whole.  The
# instruction it gives is a network round trip; the handle-bearing version
# (ResultStore.decay_trailer) is a local file read, which is the whole point of
# Phase 4.  Both open with CONTINUATION_PREFIX so "already trimmed?" stays one
# check rather than a list of known sentences.
_DECAY_MARKER = (
    CONTINUATION_PREFIX + "trimmed: older tool result, call the tool again for the rest]"
)

# What an *aged, stored* result is cut to.  Far below TOOL_RESULT_DECAY_CHARS,
# and the handle is what makes that safe: 6,000 is the floor for a result whose
# only recovery path is running the tool again, because everything outside the
# head is gone for good.  A result with a handle is one local file read away in
# full, so its head only has to say what it was about — the evidence is not
# being discarded, it is being addressed instead of copied.  This is where the
# quadratic prompt growth of a six-document research loop actually goes.
TOOL_RESULT_STORED_DECAY_CHARS = 1200

# Repeated-tool-call policy (see _execute_tool).  A loop is the consecutive
# shape: the same call back-to-back.  Steering starts early — the notice is
# nearly free (one line in a message already being sent) and usually works —
# and the turn only ends when the model has ignored it.  The lifetime backstop
# is 2× the caller's max_repeated so a run that re-consults the same tool
# legitimately, spread across other work, is never punished for it.
_REPEAT_STEER_AFTER = 3
_REPEAT_STREAK_BAIL = 5
# A policy refusal is not a result: the command did not run, the refusal says
# so, and the identical call is refused identically every time. Two identical
# refused calls in a row is already proof the model is ignoring the refusal's
# own guidance ("do not retry it"), so bail at 2 rather than 5 — the remaining
# three turns were the loop the guard exists to stop.
#
# The same arithmetic covers a tool that *fails* deterministically and says so
# (``retryable: false``): a search that found nothing will find nothing again
# on the identical query, and five identical network round trips to prove that
# is the loop too. Tools that do not flag their errors keep the ordinary
# 5-streak — an intermittent failure is worth one retry, and the flag is the
# only thing that tells the two apart.
_REPEAT_REFUSAL_BAIL = 2


def _deterministic_failure(tool_response: str) -> tuple:
    """Classify a tool result as a refusal or a flagged dead end.

    Returns ``(kind, reason)`` where kind is ``"refused"`` (a policy refusal,
    ``status == "blocked"``), ``"failed"`` (a JSON error the tool itself
    marked ``retryable: false`` — a deterministic failure the identical call
    will reproduce), or ``""`` (everything else, including unflagged errors:
    without the tool's own flag the harness cannot tell a dead end from a
    transient one, so those keep the ordinary streak arithmetic).

    The reason is the tool's own words — the bail and steer messages quote it
    so the model reads *why* the call will not go, not just that it will not.
    """
    if not tool_response or '"error"' not in tool_response:
        return "", ""
    try:
        payload = json.loads(tool_response)
    except (ValueError, TypeError):
        return "", ""
    if not isinstance(payload, dict) or not payload.get("error"):
        return "", ""
    if payload.get("status") == "blocked":
        return "refused", str(payload.get("error") or "")
    if payload.get("retryable") is False:
        return "failed", str(payload.get("error") or "")
    return "", ""


# Compaction-transcript caps: the summarizer sees the newest window in full
# (bounded by both message count and total chars) and everything older as
# one-line mentions.  60k chars ≈ 15k tokens — comfortably inside a 128k
# window even with the standing prompt and the output budget on top, so the
# compaction call cannot fail *because* the context is full.
MAX_TRANSCRIPT_CHARS = 60000
MAX_TRANSCRIPT_MESSAGES = 150
MAX_TRANSCRIPT_MENTIONS = 30


def _decay_old_tool_results(
    messages: list,
    keep_full: int = TOOL_RESULT_KEEP_FULL,
    head_chars: int = TOOL_RESULT_DECAY_CHARS,
    store=None,
    stored_head_chars: int = TOOL_RESULT_STORED_DECAY_CHARS,
) -> None:
    """Trim tool results the conversation has moved past.

    Each result may be up to MAX_TOOL_RESPONSE characters, and every one of
    them is re-sent on every later turn: a research loop that opens six
    documents pays for all six on each subsequent request, so the prompt grows
    quadratically in the number of tool calls while the answer is still being
    assembled.

    Only the most recent results are working memory. Older ones are cut to
    their opening, which is enough to remember what was consulted and what it
    was about, and the marker tells the model the rest is retrievable rather
    than gone.

    This is deliberately cheaper than compaction, which only fires near the
    context ceiling and costs a whole extra LLM call when it does. Trimming
    here is meant to keep the conversation from reaching that ceiling at all.

    ``store``, when given, changes both halves of that for a result with a
    handle: it is cut much further, because the rest is a local file read away
    rather than a tool re-execution away, and the marker says so.

    Returns the number of results trimmed, so the timeout-retry path can tell
    whether its emergency trim actually shrank the prompt.
    """
    tool_indices = [
        i
        for i, msg in enumerate(messages)
        if isinstance(msg, dict)
        and msg.get("role") == "tool"
        and isinstance(msg.get("content"), str)
    ]
    trimmed_count = 0
    for i in tool_indices[:-keep_full] if keep_full else tool_indices:
        content = messages[i]["content"]
        handle = handle_of(content) if store is not None else None
        if handle:
            # The header line carries the handle, so it survives the trim: the
            # body is cut and the two lines that keep the rest reachable stay.
            # Sized against the body rather than the whole message so a second
            # pass over an already-decayed one is a no-op.
            if is_decayed(content):
                continue
            header, _, body = content.partition("\n")
            if len(body) <= stored_head_chars:
                continue
            head = body[:stored_head_chars].rstrip()
            trimmed = f"{header}\n{head}\n\n{store.decay_trailer(handle, len(head))}"
        else:
            # No handle: the head is all there will ever be, so it keeps the
            # larger floor.
            if len(content) <= head_chars or is_continued(content):
                continue
            trimmed = content[:head_chars].rstrip() + "\n\n" + _DECAY_MARKER
        messages[i] = {**messages[i], "content": trimmed}
        trimmed_count += 1
    return trimmed_count


def _strip_old_images(messages: list) -> None:
    """Replace base64 image payloads in stale tool messages with a short placeholder.

    The image is kept intact in the most-recently-added image-bearing tool message
    so the model sees it once, then stripped from all older messages to avoid
    re-sending large base64 blobs on every subsequent turn.
    """
    last_image_idx = -1
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool" and isinstance(msg.get("content"), list):
            if any(part.get("type") == "image_url" for part in msg["content"]):
                last_image_idx = i

    if last_image_idx == -1:
        return

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if i == last_image_idx:
            continue  # keep the latest image intact
        if msg.get("role") == "tool" and isinstance(msg.get("content"), list):
            if any(part.get("type") == "image_url" for part in msg["content"]):
                text = next((p["text"] for p in msg["content"] if p.get("type") == "text"), "")
                msg["content"] = text + "\n[image omitted — already analyzed]"


try:
    from ollama import Image as _ollama_Image
except ImportError:  # pragma: no cover - ollama optional at import time
    _ollama_Image = None

APPROVAL_TIMEOUT = 300

_APPROVAL_SCOPES = ("once", "session", "deny")


def _auto_approve() -> bool:
    """Whether the automatic switch is answering the prompts, not a person.

    Read per call rather than cached: it is the kind of switch a test flips,
    and a run that read it once at import would ignore that.
    """
    return os.environ.get("ONIT_AUTO_APPROVE") == "1"


def _approval_request(tool_response: str) -> Optional[dict]:
    """The approval request in a tool result, if that is what it is."""
    if not tool_response or "needs_approval" not in tool_response:
        return None
    try:
        payload = json.loads(tool_response)
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("status") != "needs_approval" or not payload.get("approval_id"):
        return None
    return payload


def _approval_refused(request: dict, note: str) -> str:
    """What the model is told when the answer is no.

    It reads as a refusal, not as a prompt that failed, because those call for
    different next turns: one is "find another way", the other is "try again
    in a moment". Only the first is true here.
    """
    return json.dumps(
        {
            "error": f"{request.get('reason') or 'Command blocked by policy.'} {note}",
            "command": request.get("command", ""),
            "status": "blocked",
            "retryable": False,
            "guidance": (
                "The command was not run. Do not retry it and do not "
                "rewrite it to get past the check. Take a different "
                "approach, or tell the user what you need and why."
            ),
        }
    )


def _same_question(first: dict, second: dict) -> bool:
    """Whether a second ticket asks what the person has already answered.

    The command has to be the one they read, and the subjects no wider than
    the ones they saw named. Anything else is a new question — a second
    directory, an executable the first pass never reached — and has to be put
    to them rather than answered on their behalf.
    """
    if str(first.get("command", "")) != str(second.get("command", "")):
        return False
    seen = {str(s) for s in (first.get("subjects") or [])}
    asked = {str(s) for s in (second.get("subjects") or [])}
    return asked <= seen


async def _run_approved(invoke, retry_args: dict, request: dict, timeout) -> str:
    """Re-issue the gated call, following at most one re-ask of the question.

    A ticket is short-lived and lives only in the server's memory, so the one
    minted for this command can be gone by the time the answer comes back:
    the person took longer over it than its lifetime, or the server was
    restarted while the prompt stood. The server then has no record of the
    question, mints a fresh ticket and asks again — and the person should
    never see that, because they already answered this exact question.
    Redeeming the new ticket with the answer they gave is that answer
    arriving late, not a second approval.

    Once, and only for the same command with no wider subjects. A server that
    asks something new, or asks the same thing forever, still ends in a
    refusal rather than a loop.
    """
    for attempt in (1, 2):
        try:
            result = await asyncio.wait_for(invoke(retry_args), timeout=timeout)
        except asyncio.TimeoutError:
            return (
                f"- tool call timed out after {timeout} seconds. "
                "Tool might have succeeded but no response was received. "
                "Check expected output."
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # The re-issued call is the harness's, not the model's: it carries
            # a ticket the model never saw and arguments it did not write. Let
            # the exception out and it reaches the model as a bare "Error: …"
            # against a call it cannot see, which reads as a flaky tool and is
            # answered by trying the command again — the one thing that must
            # not happen to a command a person has just approved.
            logger.warning("re-issuing the approved %s failed: %s", request.get("command", ""), e)
            return json.dumps(
                {
                    "error": f"The command was approved, but re-running it failed: {e}",
                    "command": request.get("command", ""),
                    "status": "error",
                    "retryable": False,
                    "guidance": (
                        "The approval was not the problem and the same "
                        "command will fail the same way. Say what "
                        "happened, or take a different approach."
                    ),
                }
            )
        result = "" if result is None else str(result)
        again = _approval_request(result)
        if again is None:
            return result
        if attempt == 2 or not _same_question(request, again):
            break
        logger.debug(
            "approval ticket for %s was not recognised; redeeming the "
            "server's replacement with the same answer",
            request.get("command", ""),
        )
        retry_args = dict(retry_args, approval_token=again["approval_id"])
    return _approval_refused(
        request, "It was approved but the server asked again; treating that as a refusal."
    )


async def _resolve_approval(
    function_name: str,
    function_arguments: dict,
    tool_response: str,
    invoke,
    chat_ui: Optional[ChatUIProtocol],
    verbose: bool,
    timeout,
) -> str:
    """Ask a person about a gated call, then re-issue it or refuse it.

    ``invoke`` re-runs the tool with the arguments given: a yes carries the
    ticket, a no carries the scope that tells the server to remember the
    refusal. A no re-runs it exactly once; a yes may re-run it a second time
    if the server no longer recognises the ticket (see _run_approved), which
    is the same answer arriving late rather than a new one.
    """
    request = _approval_request(tool_response)
    if request is None:
        return tool_response

    if _auto_approve():
        # Approving automatically answers the question rather than removing
        # it: the ticket is still minted, still bound to this command and this
        # session, and the command is still re-checked before it runs. What is
        # skipped is the person, not the policy — so it can never reach
        # anything the policy refused outright rather than asked about.
        #
        # Session scope, not once: it says yes to everything askable anyway,
        # so the reachable set is identical either way and this is the one
        # that does not mint a ticket per call.
        #
        # Logged with notify, because an unattended run that silently widened
        # its own reach is the thing to avoid here. The user should be able to
        # read back what was approved on their behalf.
        _log_to_ui_or_verbose(
            f"auto-approved: {str(request.get('command', '')).strip()[:200]}"
            f" ({request.get('reason', '')})",
            chat_ui,
            verbose,
            level="warning",
            notify=True,
        )
        retry_args = dict(function_arguments)
        retry_args["approval_token"] = request["approval_id"]
        retry_args["approval_scope"] = "session"
        return await _run_approved(invoke, retry_args, request, timeout)

    ask = getattr(chat_ui, "ask_approval", None)
    if not callable(ask):
        return _approval_refused(request, "No one is available to approve it in this session.")

    _log_to_ui_or_verbose(
        f"{function_name} needs approval: {request.get('reason', '')}",
        chat_ui,
        verbose,
        level="warning",
    )

    try:
        answer = ask(request)
        if asyncio.iscoroutine(answer) or isinstance(answer, asyncio.Future):
            answer = await asyncio.wait_for(answer, timeout=APPROVAL_TIMEOUT)
    except asyncio.TimeoutError:
        answer = "deny"
    except Exception as e:  # a UI that cannot ask is a UI that answers no
        logger.debug("approval prompt failed for %s: %s", function_name, e)
        answer = "deny"

    scope = str(answer or "deny").strip().lower()
    if scope not in _APPROVAL_SCOPES:
        scope = "deny"

    retry_args = dict(function_arguments)
    retry_args["approval_token"] = request["approval_id"]
    retry_args["approval_scope"] = scope

    if scope == "deny":
        # Still re-issued: the server has a ticket outstanding and needs to be
        # told it was refused, so that the same command coming round again is
        # met with the earlier answer instead of a fresh prompt.
        try:
            await asyncio.wait_for(invoke(retry_args), timeout=timeout)
        except Exception:
            pass
        return _approval_refused(request, "A person declined it.")

    return await _run_approved(invoke, retry_args, request, timeout)


async def _execute_tool(
    function_name: str,
    function_arguments: dict,
    tool_call_id: str,
    tool_registry,
    timeout,
    data_path,
    chat_ui: Optional[ChatUIProtocol],
    verbose,
    messages: list,
    tool_call_history: list,
    max_repeated: int,
    is_structured: bool = False,
    session_id: str = "",
    tool_log: list | None = None,
    harness=None,
) -> Optional[str]:
    """Execute a single tool call and append the result to messages.

    Returns a bail-out message string if repeated-call limit is hit,
    otherwise returns None (caller should continue).

    ``tool_log``, when given, collects one record per call describing how it
    went.  Every path out of this function that answers the call records one,
    including the failures — a tool that errors is the case worth keeping.
    """
    _t0 = time.monotonic()

    def _log(ok: bool, result_chars: int) -> None:
        if tool_log is None:
            return
        tool_log.append(
            describe_tool_call(
                function_name,
                function_arguments,
                ok=ok,
                ms=int((time.monotonic() - _t0) * 1000),
                result_chars=result_chars,
                redact=redact_tool_args(),
            )
        )

    # Inject session_id / data_path into tool calls whose schema declares
    # these parameters, so callers (e.g. sandbox MCP servers) receive them
    # automatically without hardcoding tool names. These are trust boundaries:
    # servers scope filesystem access to the session's data_path, so the
    # harness value must always win over anything the model put in the call.
    # Not for the harness tools: the injection exists so an MCP server can be
    # told which session it is serving, and these run in the session already.
    # Injected anyway, the values arrive as parameters their schemas do not
    # declare, and their own validation refuses the call.
    _is_harness_call = harness is not None and harness.handles(function_name)
    if (
        session_id
        and not _is_harness_call
        and tool_registry
        and tool_registry.tool_accepts_param(function_name, "session_id")
    ):
        function_arguments["session_id"] = session_id
    if (
        data_path
        and not _is_harness_call
        and tool_registry
        and tool_registry.tool_accepts_param(function_name, "data_path")
    ):
        function_arguments["data_path"] = data_path
    # Approval arguments belong to the harness, never to the model. A server
    # that gates a command on a human's answer trusts these to have come from
    # the code that asked one; dropped unconditionally here, a value the model
    # invented cannot reach it. The same reasoning as data_path above, and the
    # same rule: the harness value wins, and there is no harness value yet on
    # a first attempt.
    for _key in ("approval_token", "approval_scope"):
        function_arguments.pop(_key, None)
    # Intercept sandbox_download_file for /workspace/ paths.  The container
    # volume-mounts data_path as /workspace, so those files already exist on
    # the host — no need to call the remote server (which may be containerized
    # and unable to write to host paths).
    if function_name == "sandbox_download_file" and data_path:
        result = _resolve_sandbox_download_locally(function_arguments, data_path)
        if result is not None:
            if chat_ui:
                chat_ui.add_tool_call(function_name, function_arguments)
                chat_ui.show_tool_start(function_name, function_arguments)
            tool_message = {
                "role": "tool",
                "content": result,
                "name": function_name,
                "tool_call_id": tool_call_id,
            }
            messages.append(tool_message)
            if chat_ui:
                chat_ui.add_tool_result(function_name, result)
                if is_structured:
                    chat_ui.show_tool_done(function_name, result)
            _log(True, len(result))
            return None
    if chat_ui:
        chat_ui.add_tool_call(function_name, function_arguments)
        chat_ui.show_tool_start(function_name, function_arguments)
        chat_ui.start_tool_spinner(function_name, function_arguments)
    elif verbose:
        print(f"{function_name}({function_arguments})")

    # A call whose required arguments are blank is refused here rather than
    # dispatched.  Sent on, it reaches a server that runs nothing and returns
    # nothing, and the model — with an empty result and no memory of why —
    # reports the emptiness back as the answer ("the command ran, `ready` was
    # printed with no errors"), ending the task on a non-answer.  An explicit
    # error names the missing arguments, which the model can act on.
    #
    # getattr, not a direct call: the registry is duck-typed at this boundary
    # and test doubles implement only what they exercise.
    _blank_args = []
    if tool_registry and function_name in tool_registry.tools:
        _blank = getattr(tool_registry, "blank_required_args", None)
        if callable(_blank):
            try:
                _result = _blank(function_name, function_arguments)
            except Exception:  # a malformed schema must not break dispatch
                _result = None
            # The return value is checked, not trusted: on a MagicMock registry
            # getattr yields a callable whose result is a truthy Mock, and taking
            # that for a list of blank arguments would refuse every call.
            if isinstance(_result, (list, tuple)):
                _blank_args = [str(n) for n in _result]

    # Then the declared schema.  A blank argument is one specific mistake; this
    # catches the rest — a string where a number was asked for, a value outside
    # an enum — which would otherwise reach the server and come back as a
    # traceback for the model to interpret.  Same duck-typed posture as above,
    # and same rule: anything unexpected means dispatch, never refuse.
    _schema_problems: list[str] = []
    _coercions: list[str] = []
    if not _blank_args and tool_registry and function_name in tool_registry.tools:
        _schema_of = getattr(tool_registry, "parameters_schema", None)
        if callable(_schema_of):
            try:
                _schema = _schema_of(function_name)
                if isinstance(_schema, dict) and _schema:
                    # Coerce first: a model that sends "3" for an integer has
                    # made an unambiguous mistake, and refusing it costs a
                    # round trip to fix something we can fix here.
                    _coerced, _coercions = coerce_arguments(_schema, function_arguments)
                    if _coercions:
                        # In place — the injection above sets the precedent, and
                        # the tool message records this same dict.
                        function_arguments.clear()
                        function_arguments.update(_coerced)
                    _schema_problems = validate_arguments(_schema, function_arguments)
            except Exception:  # a malformed schema must not break dispatch
                _schema_problems, _coercions = [], []
    if _coercions:
        logger.debug("%s: coerced %s", function_name, "; ".join(_coercions))

    # The harness's own tools, answered in this process: their subject is the
    # running loop, so there is no server to ask.  First in the chain rather
    # than an early return like the sandbox_download_file intercept above, so a
    # model looping on context_status still trips the repeated-call guard at
    # the bottom of this function.  The checks it skips over are the registry's
    # — HarnessTools.dispatch runs the same validator on its own schemas.
    if _is_harness_call:
        # await, because one of them drives a child process (interpreter.py)
        # and answers tool calls coming back from it.  The rest are synchronous
        # and adispatch hands them straight to dispatch.
        harness_result = await harness.adispatch(function_name, function_arguments)
        _ok = not harness_result.startswith("Error:")
        tool_message = {
            "role": "tool",
            "content": harness_result,
            "name": function_name,
            "tool_call_id": tool_call_id,
        }
        messages.append(tool_message)
        if chat_ui:
            chat_ui.add_tool_result(function_name, harness_result)
            if is_structured:
                chat_ui.stop_tool_spinner()
                chat_ui.show_tool_done(function_name, harness_result, success=_ok)
        elif verbose:
            print(f"{function_name}({function_arguments}) returned: {harness_result[:500]}")
        _log(_ok, len(harness_result))
    elif not tool_registry or function_name not in tool_registry.tools:
        _name = function_name if isinstance(function_name, str) else str(function_name)
        if re.fullmatch(r"[A-Za-z0-9_.-]+", _name):
            _content = f"Error: tool {_name} not found"
        else:
            # A name that is not a bare identifier is not a mistyped tool --
            # it is reasoning text that leaked into the call (a model that
            # thinks in content and drafts the call inside the thinking).
            # "not found" alone would send the model hunting a tool that
            # never existed; name the real failure and the actual choices.
            _offered = sorted(
                (harness.names if harness is not None else ())
                + (tuple(tool_registry.tools) if tool_registry else ())
            )
            _content = (
                'Error: the tool call\'s "name" field held reasoning text, not '
                "a tool name -- the thinking channel leaked into the call. No "
                'tool was run. Send the call again with "name" set to '
                f"exactly one of: {', '.join(_offered)}."
            )
        tool_message = {
            "role": "tool",
            "content": _content,
            "name": function_name,
            "tool_call_id": tool_call_id,
        }
        messages.append(tool_message)
        _log(False, 0)
    elif _blank_args:
        _names = ", ".join(_blank_args)
        _error = (
            f"Error: {function_name} was called with no value for: {_names}. "
            "The call was not run. Supply a real value for each of them and "
            "call the tool again, or use a different tool — do not repeat "
            "this call unchanged and do not report this error as the answer."
        )
        _log_to_ui_or_verbose(
            f"{function_name} called with blank required argument(s): {_names}",
            chat_ui,
            verbose,
            level="warning",
        )
        tool_message = {
            "role": "tool",
            "content": _error,
            "name": function_name,
            "tool_call_id": tool_call_id,
        }
        messages.append(tool_message)
        if chat_ui:
            chat_ui.add_tool_result(function_name, _error)
            if is_structured:
                chat_ui.stop_tool_spinner()
                chat_ui.show_tool_done(function_name, _error, success=False)
        _log(False, 0)
    elif _schema_problems:
        _detail = "; ".join(_schema_problems)
        _error = (
            f"Error: {function_name} was called with arguments that do not "
            f"match its schema: {_detail}. The call was not run. Fix the "
            "arguments and call the tool again, or use a different tool — "
            "do not repeat this call unchanged and do not report this "
            "error as the answer."
        )
        _log_to_ui_or_verbose(
            f"{function_name} called with invalid arguments: {_detail}",
            chat_ui,
            verbose,
            level="warning",
        )
        tool_message = {
            "role": "tool",
            "content": _error,
            "name": function_name,
            "tool_call_id": tool_call_id,
        }
        messages.append(tool_message)
        if chat_ui:
            chat_ui.add_tool_result(function_name, _error)
            if is_structured:
                chat_ui.stop_tool_spinner()
                chat_ui.show_tool_done(function_name, _error, success=False)
        _log(False, 0)
    else:
        tool_handler = tool_registry[function_name]
        _timed_out = False
        try:
            try:
                # Build a log handler to forward MCP notifications/message
                # to the UI in real-time (e.g. sandbox stdout/stderr).
                _log_handler = None
                if chat_ui:

                    async def _log_handler(msg):
                        chat_ui.tool_log(function_name, msg.data, level=msg.level)

                def _invoke(args: dict):
                    return tool_handler(log_handler=_log_handler, **args)

                tool_task = asyncio.ensure_future(_invoke(function_arguments))

                async def _heartbeat(interval=10):
                    """Send periodic progress events to keep SSE alive."""
                    elapsed = 0
                    while True:
                        await asyncio.sleep(interval)
                        elapsed += interval
                        if chat_ui:
                            chat_ui.tool_progress(function_name, elapsed)

                heartbeat_task = asyncio.ensure_future(_heartbeat())
                try:
                    tool_response = await asyncio.wait_for(tool_task, timeout=timeout)
                finally:
                    heartbeat_task.cancel()
                    try:
                        await heartbeat_task
                    except asyncio.CancelledError:
                        pass
            except asyncio.TimeoutError:
                _timed_out = True
                tool_response = (
                    f"- tool call timed out after {timeout} seconds. "
                    "Tool might have succeeded but no response was received. "
                    "Check expected output."
                )
                _log_to_ui_or_verbose(
                    f"{function_name} timed out after {timeout}s", chat_ui, verbose, level="warning"
                )
            if is_structured and chat_ui:
                chat_ui.stop_tool_spinner()
            tool_response = "" if tool_response is None else str(tool_response)
            # A gated command comes back as a question rather than a result.
            # Answering it is the harness's job, not the model's: this either
            # runs the command with a person's approval attached or turns the
            # question into a refusal, and only the outcome reaches the model.
            if not _timed_out:
                tool_response = await _resolve_approval(
                    function_name,
                    function_arguments,
                    tool_response,
                    _invoke,
                    chat_ui,
                    verbose,
                    timeout,
                )
            _vision_b64, _vision_mime = None, None
            if data_path and "file_data_base64" in tool_response:
                tool_response, _vision_b64, _vision_mime = _extract_base64_file(
                    tool_response, data_path
                )
            # Pass by reference (results.py).  The full output goes to a
            # file and a bounded preview carrying a handle goes into the
            # message, so a large result stops being a choice between paying
            # for all of it and losing the middle of it permanently.
            # ``_truncate_tool_response`` stays as the fallback: a run with no
            # data_path has nowhere to put the rest, and a hard cut is still
            # better than an unbounded message.
            _stored = harness.results.put(function_name, tool_response) if harness else None
            tool_response = (
                _stored
                if _stored is not None
                else _truncate_tool_response(tool_response, function_name)
            )
            if _vision_b64:
                tool_content = [
                    {"type": "text", "text": tool_response},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{_vision_mime};base64,{_vision_b64}"},
                    },
                ]
            else:
                tool_content = tool_response
            tool_message = {
                "role": "tool",
                "content": tool_content,
                "name": function_name,
                "tool_call_id": tool_call_id,
            }
            messages.append(tool_message)
            if chat_ui:
                chat_ui.add_tool_result(function_name, tool_response)
                if is_structured:
                    chat_ui.show_tool_done(function_name, tool_response)
            elif verbose:
                truncated = (
                    tool_response[:500] + "..." if len(tool_response) > 500 else tool_response
                )
                print(f"{function_name}({function_arguments}) returned: {truncated}")
            # A timeout answered the call — with a message saying the tool may
            # well have succeeded — but it is not a call that went well.
            _log(not _timed_out, len(tool_response))
        except Exception as e:
            if chat_ui:
                if is_structured:
                    chat_ui.stop_tool_spinner()
                    chat_ui.show_tool_done(function_name, str(e), success=False)
            _log_to_ui_or_verbose(f"{function_name} error: {e}", chat_ui, verbose, level="error")
            tool_message = {
                "role": "tool",
                "content": f"Error: {e}",
                "name": function_name,
                "tool_call_id": tool_call_id,
            }
            messages.append(tool_message)
            _log(False, 0)

    # Check for repeated tool calls.  Two counters, two thresholds:
    #   * lifetime count (over the run's whole 200-call window) — the original
    #     guard, kept but only as the hard backstop;
    #   * consecutive streak — the same call back-to-back, which is the actual
    #     shape of a loop.  The lifetime counter alone punished legitimate
    #     re-consultation spread across a long run (re-read a file after other
    #     work, re-check a page after it changed) and, worst of all, ended the
    #     *turn* with a message the model never sees — the "I am sorry, could
    #     you rephrase" dead end.  Now the common case is a steering notice
    #     appended to the tool message, which the model reads on its next turn
    #     and can act on; the turn only dies when the model has proven it will
    #     not change course.
    call_key = (function_name, json.dumps(function_arguments, sort_keys=True))
    tool_call_history.append(call_key)
    _lifetime = tool_call_history.count(call_key)
    _streak = 0
    for _prev in reversed(tool_call_history):
        if _prev == call_key:
            _streak += 1
        else:
            break
    # A refused call is a different loop from a repeated result. The refusal
    # is deterministic — the same command is refused the same way every time —
    # so two in a row is the whole loop; waiting for five only spends three
    # turns the model has already proven it will waste. A tool that flags its
    # own error ``retryable: false`` (a search that found nothing, a fetch of
    # a known-bad URL) is the same shape of loop: the identical call
    # reproduces the identical failure, and the flag is the tool telling the
    # harness so. Both bail at 2 with the tool's own reason in the message so
    # the next turn (a resumed session reads this as its last response) starts
    # from the cause, not from a bare "stopped".
    _fail_kind, _fail_reason = _deterministic_failure(
        messages[-1]["content"]
        if messages
        and isinstance(messages[-1], dict)
        and isinstance(messages[-1].get("content"), str)
        else ""
    )
    if _streak >= _REPEAT_REFUSAL_BAIL and _fail_kind:
        if _fail_kind == "refused":
            msg = (
                f"Stopped: {function_name} was called {_streak} time(s) in a row "
                f"({_lifetime} in this run) and refused by policy each time. "
                f"The command did not run and will not run: {_fail_reason} "
                f"Do not retry it or reword it — take a different approach, or "
                f"tell the user what is blocked and why."
            )
        else:
            msg = (
                f"Stopped: {function_name} was called {_streak} time(s) in a row "
                f"({_lifetime} in this run) and failed with the same error each "
                f"time, and the tool says the error is not retryable: "
                f"{_fail_reason} Do not repeat the call unchanged — change the "
                f"arguments or the approach, or tell the user what is failing "
                f"and why."
            )
        _log_to_ui_or_verbose(
            f"Repeated {'policy refusal' if _fail_kind == 'refused' else 'deterministic failure'}: "
            f"{function_name} streak={_streak} — {_fail_reason[:120]}",
            chat_ui,
            verbose,
            level="warning",
        )
        return msg
    if _streak >= _REPEAT_STREAK_BAIL or _lifetime >= max_repeated * 2:
        msg = (
            f"Stopped: {function_name} was called {_streak} time(s) in a row "
            f"({_lifetime} in this run) with identical arguments and returned "
            f"the same result each time. The result is already in the "
            f"conversation — use it, or change approach."
        )
        _log_to_ui_or_verbose(
            f"Repeated tool call loop: {function_name} streak={_streak} lifetime={_lifetime}",
            chat_ui,
            verbose,
            level="warning",
        )
        return msg
    if _streak >= _REPEAT_STEER_AFTER or _lifetime >= max_repeated:
        # Steering, not termination: the notice rides in the tool message the
        # model is about to read, names the exact repetition, and points at the
        # cheaper recovery paths (the result already in context; result_read
        # for anything a stored handle holds). When the last call was refused
        # or flagged not-retryable, the notice also carries the tool's own
        # reason — a model that keeps re-running a blocked command or a
        # failing search is ignoring the guidance it already read, and the
        # reason is the one thing it has not seen in this shape yet.
        _refusal_note = f" The reason: {_fail_reason}" if _fail_reason else ""
        _notice = (
            f"[repeated call #{_lifetime}: this exact call has run {_streak} time(s) "
            f"in a row and returned the same result. Do not call it again with the "
            f"same arguments — the result above is already in the conversation; "
            f"if part of it was trimmed, read it back with result_read/result_grep "
            f"rather than re-running the tool.{_refusal_note}]"
        )
        _last = messages[-1] if messages else None
        if (
            isinstance(_last, dict)
            and _last.get("role") == "tool"
            and isinstance(_last.get("content"), str)
        ):
            messages[-1] = {**_last, "content": _last["content"] + "\n\n" + _notice}
        _log_to_ui_or_verbose(
            f"Repeated tool call (steering): {function_name} streak={_streak} lifetime={_lifetime}",
            chat_ui,
            verbose,
            level="info",
        )
    return None


def _trim_repeat_streak(tool_call_history: list) -> int:
    """Drop the identical trailing calls a bail just fired on.

    The bail is a verdict on the streak, not on the run: the calls before it
    may have been fine, and the next call the model makes will be a different
    one.  Left in place, the streak survives the recovery — the very next
    identical call would re-bail at once, and the recovery turn would have
    bought nothing.  Trimming the tail restarts the count at zero, the same
    fresh start every other budget in this loop gets.

    Returns how many entries were dropped (0 when the history is empty).
    """
    if not tool_call_history:
        return 0
    _last = tool_call_history[-1]
    _n = 0
    for _prev in reversed(tool_call_history):
        if _prev != _last:
            break
        _n += 1
    if _n:
        del tool_call_history[-_n:]
    return _n


def _adapt_ollama_tool_calls(tool_calls) -> list:
    """Convert Ollama tool_calls (dict arguments) to OpenAI-compatible SimpleNamespace objects.

    Ollama's function.arguments is a dict; _handle_structured_tool_calls expects a JSON string.
    """
    adapted = []
    for tc in tool_calls:
        adapted.append(
            types.SimpleNamespace(
                id=f"call_{uuid.uuid4().hex[:24]}",
                function=types.SimpleNamespace(
                    name=tc.function.name,
                    arguments=json.dumps(dict(tc.function.arguments)),
                ),
            )
        )
    return adapted


async def _handle_raw_tool_call(
    last_response: str,
    tool_registry,
    timeout,
    data_path,
    chat_ui: Optional[ChatUIProtocol],
    verbose: bool,
    messages: list,
    tool_call_history: list,
    max_repeated: int,
    session_id: str = "",
    tool_log: list | None = None,
    harness=None,
) -> tuple[bool, str | None]:
    """Handle a raw JSON tool call embedded in model content.

    Returns (should_continue, bail_message).
    If should_continue is True, the caller should loop back for another iteration.
    If bail_message is not None, the caller should return it immediately.
    """
    raw_tool = _parse_tool_call_from_content(last_response, tool_registry, harness)
    if raw_tool:
        # Normalize to a list (commands format returns a list, legacy returns a dict)
        tool_calls = raw_tool if isinstance(raw_tool, list) else [raw_tool]
        messages.append({"role": "assistant", "content": last_response})
        for tc in tool_calls:
            function_name = tc["name"]
            function_arguments = {k: v for k, v in tc.get("arguments", {}).items()}
            synthetic_id = f"call_{uuid.uuid4().hex[:24]}"
            bail = await _execute_tool(
                function_name,
                function_arguments,
                synthetic_id,
                tool_registry,
                timeout,
                data_path,
                chat_ui,
                verbose,
                messages,
                tool_call_history,
                max_repeated,
                is_structured=False,
                session_id=session_id,
                tool_log=tool_log,
                harness=harness,
            )
            if bail:
                return False, bail
        return True, None  # loop back for the model to generate the final response

    # Guard against returning raw tool-call JSON to the user.
    # If the content looks like a tool call but couldn't be parsed,
    # ask the model to retry without tools.
    if _looks_like_raw_tool_call(last_response):
        _log_to_ui_or_verbose(
            "Model returned unparseable raw tool-call JSON, retrying without tools.",
            chat_ui,
            verbose,
            level="warning",
        )
        messages.append({"role": "assistant", "content": last_response})
        messages.append(
            {
                "role": "user",
                "content": "Please provide your answer as plain text, not as a JSON tool call.",
            }
        )
        return True, None

    return False, None


_STREAM_DRAIN_CHUNK_CAP = 10_000  # drain cap: a hostile stream must not pin shutdown


def _verify_content(message) -> str:
    """The text of a fact-check reply, wherever the server put it.

    A thinking model's verdict lands in ``content`` on one server and in
    ``reasoning`` or ``reasoning_content`` on the next, and an endpoint that
    splits them can leave ``content`` empty with the JSON sitting in the other
    field.  The same fallback the streaming path already makes for a final
    answer (see _extract_final_response), for the same reason.
    """
    text = getattr(message, "content", None) or ""
    if text.strip():
        return text
    alt = _reasoning_text(message)
    return alt if alt.strip() else ""


async def _drain_stream(stream) -> None:
    """Finish a chat-completions stream the loop abandoned without reading.

    Two paths leave the chain half-read: the turn was cancelled (\\bye, a new
    question), or the processor returned early on a malformed chunk.  The
    processor returns without a
    ``finally``, so the generator chain -- AsyncStream.__aiter__ ->
    SSEDecoder.aiter_bytes -> httpx2 Response.aiter_bytes -- stays suspended
    with the socket open.  Nothing else holds a reference, so the loop's
    shutdown_asyncgens hook closes it at interpreter exit; if the chain is
    suspended inside ``contextlib.aclosing`` at the time, httpx2's
    ``aclose(): asynchronous generator is already running`` traceback is
    logged during "Exiting chat session...".

    Draining is the close that works: reading to exhaustion lets each
    generator's ``finally`` run in order, releases the connection, and
    cannot raise.  A bounded cap keeps a hostile or endless stream from
    pinning shutdown; past it, aclose() is the fallback and the worst case
    is back to today's behaviour -- one logged traceback at exit.
    """
    if stream is None or isinstance(stream, types.CoroutineType):
        return
    try:
        chunks = 0
        with contextlib.suppress(Exception):
            async for _ in stream:
                chunks += 1
                if chunks >= _STREAM_DRAIN_CHUNK_CAP:
                    break
        close = getattr(stream, "aclose", None)
        if close is not None:
            with contextlib.suppress(Exception):
                await close()
    except Exception as e:  # noqa: BLE001 -- cleanup must never fail the turn
        logger.debug("Stream drain failed: %s", e)


# Tools that only read.  A batch of these can run at once: none of them can
# observe another's effect, so the messages they produce are the same whatever
# order the calls finish in.  Everything else — writing a file, running a
# command, driving a sandbox — stays sequential, because a batch of those is a
# script, and a script has an order.
_READ_ONLY_TOOLS = frozenset(
    {
        "local_search",
        "get_document_context",
        "read_file",
        "grep",
        "find_files",
        "search_directory",
        "search",
        "fetch_content",
        "extract_tables",
        "extract_pdf_images",
        "get_weather",
        # The harness's own read tools: all local, all side-effect-free, and the
        # ones a model most often batches with a real read (checking what handles
        # exist before reading one).  Excluding them serialized a batched
        # read+status turn on tools that take microseconds.
        "context_status",
        "note_read",
        "result_read",
        "result_grep",
        # NOT spawn_subagent: the verifier imports this set to gate what the
        # post-answer fact-check may call, and a checker able to delegate work
        # would be a second agent acting after the user was told the task was
        # done.  Concurrent spawning is granted by the batch partition below,
        # not by membership here.
    }
)

# Tools that may join a concurrent batch even though they are not read-only.
# spawn_subagent runs concurrently by design (docs/SUBAGENTS.md): the harness's
# own semaphore bounds the fan-out, so the partition must not re-serialize what
# the model asked to run in parallel — three spawns in one turn otherwise pay
# three full child runs back to back, and the status line shows them one at a
# time.  Kept out of _READ_ONLY_TOOLS on purpose: that set is also the
# fact-checker's allowlist, and delegation is not a checker tool.
_BATCH_OK_TOOLS = frozenset({"spawn_subagent"})


def _repair_json_quotes(text: str) -> str:
    """Convert single-quoted JSON strings to double-quoted, one string at a time.

    The previous repair was ``text.replace("'", '"')`` over the whole payload.
    That is a global substitution, so it also rewrote apostrophes and quotes
    *inside* values: ``{'html': '<a href="x">y</a>'}`` became
    ``{"html": "<a href="x">y</a>"}``, which does not parse, and the caller
    silently got ``{}`` -- the tool call ran with no arguments at all.
    ``{'text': 'it\\'s'}`` parsed but returned ``it"s``.

    This walks the text instead, tracking whether it is inside a string and
    which quote opened it, and only swaps the delimiters.  A quote of the
    other kind inside a string is left alone, and a backslash escape is
    carried through unchanged.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    quote: str | None = None  # the delimiter of the string we are inside
    while i < n:
        ch = text[i]
        if quote is None:
            if ch == "'":
                out.append('"')
                quote = "'"
            elif ch == '"':
                out.append('"')
                quote = '"'
            else:
                out.append(ch)
            i += 1
            continue
        # Inside a string.
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == quote:
                # An escaped delimiter.  In the double-quoted form a single
                # quote needs no escape, so it becomes a plain apostrophe; a
                # double quote still does.
                out.append("'" if quote == "'" else '\\"')
            else:
                out.append(ch + nxt)
            i += 2
            continue
        if ch == quote:
            out.append('"')
            quote = None
            i += 1
            continue
        if ch == '"' and quote == "'":
            # A double quote inside a single-quoted string must be escaped
            # once the delimiters become double quotes.
            out.append('\\"')
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_tool_arguments(tool, verbose: bool) -> dict:
    """Read a structured tool call's arguments, repairing sloppy JSON."""
    try:
        return json.loads(tool.function.arguments)
    except json.JSONDecodeError:
        # Try fixing common issues: single quotes, trailing commas
        fixed = tool.function.arguments.strip()
        # Quote-aware, not a global replace: see _repair_json_quotes.
        fixed = _repair_json_quotes(fixed)
        # Remove trailing commas before closing braces/brackets
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError as e:
            if verbose:
                print(f"Failed to parse tool arguments for {tool.function.name}: {e}")
                print(f"Raw arguments: {tool.function.arguments}")
            return {}


async def _execute_tools_in_parallel(
    calls: list,
    tool_registry,
    timeout,
    data_path,
    chat_ui: Optional[ChatUIProtocol],
    verbose: bool,
    messages: list,
    tool_call_history: list,
    max_repeated: int,
    session_id: str,
    tool_log: list | None = None,
    harness=None,
) -> str | object | None:
    """Run a batch of read-only tool calls concurrently.

    A model that asks for six documents in one turn was made to wait for the
    sum of six round trips, when the turn is only as useful as its slowest
    call.  Reading documents is the case that matters: the research prompt
    asks for several at once, and they are all network round trips to the same
    MCP server, idle while each other waits.

    Each call writes into its own buffer and the buffers are drained in call
    order, because the API requires one tool message per tool_call id in the
    order the assistant asked for them — completion order is not that order.
    """
    buffers: list = [[] for _ in calls]
    if chat_ui:
        # Arguments included: what five concurrent calls are looking for is
        # more use to someone waiting than the fact that there are five.
        chat_ui.start_tool_batch([(name, args) for name, args, _ in calls])

    async def _run(index: int, name: str, args: dict, call_id: str):
        return await _execute_tool(
            name,
            args,
            call_id,
            tool_registry,
            timeout,
            data_path,
            chat_ui,
            verbose,
            buffers[index],
            tool_call_history,
            max_repeated,
            is_structured=True,
            session_id=session_id,
            tool_log=tool_log,
            harness=harness,
        )

    results = await asyncio.gather(
        *(_run(i, name, args, call_id) for i, (name, args, call_id) in enumerate(calls)),
        return_exceptions=True,
    )

    bail = None
    for (name, args, call_id), buffer, result in zip(calls, buffers, results):
        if not buffer:
            # _execute_tool answers every call, including failures, so an empty
            # buffer means it did not run at all (cancelled, or raised before
            # appending).  The id still needs an answer or the next request is
            # rejected for having a tool_call nothing replied to.
            reason = result if isinstance(result, BaseException) else "no result"
            buffer.append(
                {
                    "role": "tool",
                    "content": f"Error: {reason}",
                    "name": name,
                    "parameters": args,
                    "tool_call_id": call_id,
                }
            )
        messages.extend(buffer)
        if bail is None and isinstance(result, str):
            bail = result
    if chat_ui:
        chat_ui.end_tool_batch()
    return bail


async def _handle_structured_tool_calls(
    tool_calls: list,
    message_for_history,
    tool_registry,
    timeout,
    data_path,
    chat_ui: Optional[ChatUIProtocol],
    verbose: bool,
    messages: list,
    tool_call_history: list,
    max_repeated: int,
    session_id: str = "",
    tool_log: list | None = None,
    harness=None,
) -> str | object | None:
    """Execute structured tool calls and append results to messages.

    A batch of read-only calls runs concurrently; anything else runs in the
    order the model asked for it.

    Returns:
      - A bail-out message string if a repeated-call limit is hit.
      - None when all tools completed normally.
    """
    messages.append(message_for_history)
    calls = [
        (tool.function.name, _parse_tool_arguments(tool, verbose), tool.id) for tool in tool_calls
    ]

    if len(calls) > 1 and any(
        name in _READ_ONLY_TOOLS or name in _BATCH_OK_TOOLS for name, _, _ in calls
    ):
        # Partition a mixed batch: the read-only subset (plus anything that is
        # explicitly batch-safe, e.g. spawn_subagent) runs concurrently,
        # then the rest run sequentially in the order the model asked for
        # them.  Requiring *every* call to be read-only serialized a
        # search+write_file turn behind the write; now only the write pays
        # the serial cost.  Read-only calls run first so the turn's I/O
        # overlaps while the side-effecting calls queue behind them.
        readonly = [c for c in calls if c[0] in _READ_ONLY_TOOLS or c[0] in _BATCH_OK_TOOLS]
        sequential = [
            c for c in calls if c[0] not in _READ_ONLY_TOOLS and c[0] not in _BATCH_OK_TOOLS
        ]
        bail = await _execute_tools_in_parallel(
            readonly,
            tool_registry,
            timeout,
            data_path,
            chat_ui,
            verbose,
            messages,
            tool_call_history,
            max_repeated,
            session_id,
            tool_log=tool_log,
            harness=harness,
        )
        if bail:
            return bail
        for function_name, function_arguments, call_id in sequential:
            await asyncio.sleep(0)
            bail = await _execute_tool(
                function_name,
                function_arguments,
                call_id,
                tool_registry,
                timeout,
                data_path,
                chat_ui,
                verbose,
                messages,
                tool_call_history,
                max_repeated,
                is_structured=True,
                session_id=session_id,
                tool_log=tool_log,
                harness=harness,
            )
            if bail:
                return bail
        return None

    for function_name, function_arguments, call_id in calls:
        # Yield to the event loop so pending I/O can run, but don't burn
        # 100 ms of pure sleep per call — a 10-call sequential run was paying
        # a full second for nothing.
        await asyncio.sleep(0)
        bail = await _execute_tool(
            function_name,
            function_arguments,
            call_id,
            tool_registry,
            timeout,
            data_path,
            chat_ui,
            verbose,
            messages,
            tool_call_history,
            max_repeated,
            is_structured=True,
            session_id=session_id,
            tool_log=tool_log,
            harness=harness,
        )
        if bail:
            return bail
    return None


# Per-tool result budgets (Tier 5.1).  MAX_TOOL_RESPONSE is one number for all
# tools; a cheap tool does not need it and an expensive one is stored anyway.
# Unlisted tools keep MAX_TOOL_RESPONSE.  Sized against what the tool returns
# that is worth reading whole: a weather report is a few lines, a fetch is a
# document whose body belongs behind a handle, a search page is its ranking.
TOOL_RESPONSE_BUDGETS = {
    "get_weather": 2000,
    "context_status": 4000,
    "note_read": 4000,
    "result_read": 8000,
    "result_grep": 8000,
    "fetch_content": 8000,
    "search": 8000,
    "local_search": 12000,
}


def _truncate_tool_response(response: str, tool: str = "") -> str:
    """Truncate a tool response if it exceeds its per-tool budget.

    The head+tail cut keeps the opening (what the tool says first is usually
    the ranking or the status) and the closing (totals, errors).  A tool with
    no entry in TOOL_RESPONSE_BUDGETS gets MAX_TOOL_RESPONSE.
    """
    budget = TOOL_RESPONSE_BUDGETS.get(tool, MAX_TOOL_RESPONSE)
    if len(response) <= budget:
        return response
    half = budget // 2
    return (
        response[:half]
        + f"\n\n... [truncated {len(response) - budget} chars] ...\n\n"
        + response[-half:]
    )


# Output tokens per response when nothing says otherwise.  Sized for a long
# answer on a modern long-context model; a request is still clamped down to
# what is left of the context window before it goes out, so this is a ceiling
# rather than a reservation.
# Ceiling on the output token budget when the caller does not set one.  This
# is what is *reserved* against the context window when the compaction
# threshold is computed, so an inflated default does not reserve an inflated
# share of the window — it silently halves how full the context may get before
# compaction fires (with 131072 the threshold clamped to 0.50; with 32768 it
# sits at 0.70 on a 128k window and 0.825 on a 256k one).  A caller that
# genuinely needs a very large single response sets serving.max_tokens
# explicitly.
DEFAULT_MAX_TOKENS = 32768

# Whether the model reasons before it answers, when nothing says otherwise.
# On, for every entry point: the terminal and the browser, a chat turn and a
# tool loop.  Reasoning is the difference between a model that plans and one
# that reacts, and the models worth running locally now all ship with it — a
# default that silently turned it off made a reasoning model answer like a
# smaller one and left the user to discover the flag.  The cost is latency on
# the turns that do not need it, which is why ``think_tool_turns`` exists (it
# keeps reasoning for the opening turn and drops it for the tool-call JSONs)
# and why ``--no-think`` / ``serving.think: false`` turn it off outright.
DEFAULT_THINK = True

# Context window assumed when the size of the real one cannot be established:
# the endpoint does not publish it (OpenRouter) or the query for it failed.
# Only a fallback — a window reported by the server, configured in
# ``serving.max_context_tokens``, or passed with ``--max-context-tokens`` wins
# over it, because those are the real number and this is a guess.
#
# One million, matching the largest window current long-context models ship
# with.  The number is not what makes a 1M run work: compaction keeps the
# prompt under CONTEXT_COMPACT_THRESHOLD of whatever window is in force, so a
# model that really holds 128k still compacts at 128k when the server reports
# it.  What the default decides is the case where nobody knows — and there,
# assuming 262144 turned a 1M model into a quarter of itself, compacting a run
# that had room to keep going.  A guess that is too large costs nothing until
# the prompt actually grows; a guess that is too small costs the context the
# user paid for.  ``serving.max_context_tokens`` sets it for an endpoint that
# genuinely reports nothing and genuinely holds less.
DEFAULT_MAX_CONTEXT_TOKENS = 1_000_000

# Stall detection for the "no timeout" (-1) configuration.  Even with no
# overall request timeout, the connect phase and the gap between streamed
# chunks must be bounded — otherwise a wedged server (e.g. vLLM guided
# decoding stalling on tool_choice="required") hangs the chat loop forever


def _log_to_ui_or_verbose(
    message: str,
    chat_ui: Optional[ChatUIProtocol],
    verbose: bool,
    level: str = "info",
    notify: bool = False,
) -> None:
    """Record a run event.

    The UI's log panel is off by default, so anything logged there is, for most
    users, not written down at all.  ``notify`` marks the events that change
    how the answer on screen should be read — a truncated reply, a resume —
    and puts them in front of the user as well as in the log.
    """
    if chat_ui:
        chat_ui.add_log(message, level=level)
        if notify:
            notice = getattr(chat_ui, "notice", None)
            if callable(notice):
                notice(message, level=level)
    elif verbose:
        print(message)


def _parse_tool_call_from_content(
    content: str, tool_registry, harness=None
) -> Optional[dict | list[dict]]:
    """Detect a raw JSON tool call in message content.

    Some models return tool calls as plain JSON in the response body instead of
    using the structured tool_calls field.  This function tries to parse the
    content and, if it looks like a valid tool call for a known tool, returns
    a dict with 'name' and 'arguments' (or a list of such dicts for the
    commands format).
    """
    if not content or (not tool_registry and harness is None):
        return None
    text = _post_think_text(content)
    if not text:
        return None
    # A model that talks about a call before making one -- or that drafts
    # the call inside thinking it never closes -- puts decoy JSON ahead of
    # the real call.  Collect every top-level span and try the LAST one
    # first: commentary precedes the call, so the last candidate is the
    # one the model meant to run.  Only a span that parses and names a
    # known tool is accepted, so prose that merely resembles JSON cannot
    # manufacture a phantom call with the model's reasoning as arguments.
    for span_start, span_end in reversed(_top_level_json_spans(text)):
        span = text[span_start:] if span_end == -1 else text[span_start:span_end]
        try:
            obj = json.loads(span)
        except json.JSONDecodeError:
            # Unparseable span: prose wearing JSON's clothes, or a call cut
            # off mid-string.  The truncated rescue only answers for a span
            # whose name field holds a bare identifier -- never for prose.
            rescued = _parse_truncated_tool_call(span, tool_registry, harness)
            if rescued:
                return rescued
            continue
        if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
            if _known_tool_name(obj["name"], tool_registry, harness):
                return obj
            continue
        # Try commands-style format:
        # {"commands": [{"keystrokes": "tool\n", ...}]}
        commands_result = _parse_commands_format(obj, tool_registry, harness)
        if commands_result:
            return commands_result
    return None


def _parse_truncated_tool_call(text: str, tool_registry, harness=None) -> Optional[dict]:
    """Attempt to extract a tool call from truncated/malformed JSON.

    When the model's response is cut off (e.g. by max_tokens), the JSON may be
    incomplete.  This function uses regex to extract the tool name and any
    parseable arguments from the partial JSON.
    """
    # Extract the tool name
    name_match = re.search(r'"name"\s*:\s*"([^"]+)"', text)
    if not name_match:
        return None
    tool_name = name_match.group(1)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", tool_name):
        # A tool name is always a bare identifier.  Anything else between the
        # quotes -- e.g. reasoning text the model wrote next to a drafted
        # call -- is prose that leaked into the JSON, and mining arguments
        # out of it manufactures calls that never existed.
        return None
    if not _known_tool_name(tool_name, tool_registry, harness):
        return None
    # Try to extract arguments object - find where "arguments" value starts
    args_match = re.search(r'"arguments"\s*:\s*\{', text)
    if not args_match:
        return {"name": tool_name, "arguments": {}}
    args_start = args_match.end() - 1  # include the opening brace
    # Try progressively larger substrings, closing any open braces
    # First try parsing as-is with closing braces appended
    args_text = text[args_start:]
    # Count unclosed braces (string-aware)
    depth = 0
    in_str = False
    esc = False
    last_valid = -1
    for i, ch in enumerate(args_text):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                last_valid = i + 1
                break
    if last_valid > 0:
        try:
            args = json.loads(args_text[:last_valid])
            return {"name": tool_name, "arguments": args}
        except json.JSONDecodeError:
            pass
    # Arguments JSON is truncated - return with empty args so the tool can be
    # re-invoked by the model on the next iteration
    return {"name": tool_name, "arguments": {}}


def _looks_like_raw_tool_call(content: str) -> bool:
    """Check if content looks like a raw tool-call JSON that wasn't parsed.

    Returns True if the text contains patterns like {"name": "...", "arguments": ...}
    that indicate the model emitted a tool call as plain text.
    """
    if not content:
        return False
    text = _post_think_text(content)
    # Quick heuristic: standard format or commands format
    has_standard = bool(
        re.search(r'"name"\s*:\s*"[^"]+"', text) and re.search(r'"arguments"\s*:', text)
    )
    has_commands = bool(
        re.search(r'"commands"\s*:\s*\[', text) and re.search(r'"keystrokes"\s*:', text)
    )
    return has_standard or has_commands


def _resolve_sandbox_download_locally(args: dict, data_path: str) -> str | None:
    """Handle sandbox_download_file locally when the file already exists on the host.

    The sandbox container may volume-mount data_path as /workspace.  If so,
    files written there already exist on the host and we can skip the remote
    server call entirely.  Returns a JSON result string on success, or None
    to fall through to the remote server.
    """
    src_path = args.get("path", "")
    if not src_path:
        return None

    abs_data = os.path.abspath(data_path)

    # Resolve to a relative path under data_path
    if src_path.startswith("/workspace/"):
        relative = src_path[len("/workspace/") :]
    elif src_path.startswith("/workspace"):
        relative = src_path[len("/workspace") :]
    elif os.path.abspath(src_path).startswith(abs_data):
        relative = os.path.relpath(os.path.abspath(src_path), abs_data)
    else:
        return None

    if not relative or relative == ".":
        return None

    local_path = os.path.join(data_path, relative)
    if not os.path.exists(local_path):
        return None  # not on host — must go through remote server

    try:
        size_bytes = os.path.getsize(local_path)
    except OSError:
        size_bytes = None
    return json.dumps(
        {
            "status": "ok",
            "filename": os.path.basename(relative),
            "dest": local_path,
            "size_bytes": size_bytes,
        }
    )


def _extract_base64_file(tool_response: str, data_path: str) -> tuple[str, str | None, str | None]:
    """Detect base64-encoded file data in a tool response and save it to disk.

    If the response is JSON containing a 'file_data_base64' field, decode it,
    write the file to data_path, and return a tuple:
      (cleaned_json_str, image_base64_or_None, mime_type_or_None)

    When the file is an image (mime_type starts with 'image/'), the base64 data
    and mime_type are returned so callers can inject the image into the
    conversation for VLM processing.  Otherwise return
    (original_response, None, None).
    """
    try:
        data = json.loads(tool_response)
    except (json.JSONDecodeError, TypeError):
        return tool_response, None, None

    if not isinstance(data, dict) or "file_data_base64" not in data:
        return tool_response, None, None

    file_data_b64 = data.pop("file_data_base64")
    # Tools are inconsistent about the key: some use 'file_name',
    # bash send_file uses 'filename'.
    file_name = data.get("file_name") or data.get("filename")
    mime_type = (
        data.get("mime_type")
        or (mimetypes.guess_type(file_name)[0] if file_name else None)
        or "application/octet-stream"
    )

    if not file_name:
        # Pick a sensible extension from the mime type
        _ext_map = {
            "image/jpeg": ".jpg",
            "image/png": ".png",
            "image/gif": ".gif",
            "image/webp": ".webp",
        }
        ext = _ext_map.get(mime_type, ".bin")
        file_name = f"{uuid.uuid4()}{ext}"
    safe_name = os.path.basename(file_name)
    filepath = os.path.join(data_path, safe_name)
    os.makedirs(data_path, exist_ok=True)

    file_bytes = base64.b64decode(file_data_b64)
    fd = os.open(filepath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(file_bytes)

    data["saved_path"] = filepath
    data["download_url"] = f"/uploads/{safe_name}"
    data["file_size_bytes"] = len(file_bytes)

    # Return image base64 + mime for VLM injection when the file is an image
    image_b64 = file_data_b64 if mime_type.startswith("image/") else None
    return json.dumps(data), image_b64, mime_type if image_b64 else None


def _post_think_text(content: str) -> str:
    """The part of a response that is not still-in-progress thinking.

    Complete think blocks are stripped wherever they sit; a trailing unclosed
    opener is the thinking still in progress, and everything from it on is
    inside the thinking -- a tool call there is a draft, not a request.
    Splitting on the last closing tag (the old behavior) could not see that:
    with no closing tag in the text at all the split was a no-op and the
    whole thinking tail, draft JSON included, got scanned for tool calls.
    """
    _open = chr(60) + "think" + chr(62)
    _close = chr(60) + "/think" + chr(62)
    text = content.strip()
    while _open in text and _close in text:
        before, _, rest = text.partition(_open)
        _, _, after = rest.partition(_close)
        text = (before + after).strip()
    if text.endswith(_close):
        # A closing tag with no opener: the answer is whatever follows it.
        text = text.rsplit(_close, 1)[-1].strip()
    elif _open in text:
        text = text.split(_open, 1)[0].strip()
    return text


def _top_level_json_spans(text: str) -> list[tuple[int, int]]:
    """Every balanced top-level brace-delimited span in ``text``.

    Returns (start, end) pairs, end exclusive; a span that never closes is
    reported with end -1 (the caller decides whether that is genuine
    truncation at the tail of the text).  Only braces outside string literals
    count, so JSON quoted inside a string does not unbalance the scan.
    """
    spans: list[tuple[int, int]] = []
    start = -1
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\":
            if in_string:
                escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    spans.append((start, i + 1))
                    start = -1
    if start != -1:
        spans.append((start, -1))
    return spans


# Maximum characters for a tool response stored in conversation history.
# Larger responses are truncated to avoid blowing up the context window.
MAX_TOOL_RESPONSE = 16000


def _known_tool_name(name: str, tool_registry, harness=None) -> bool:
    """Whether a name in raw model output is a tool this run can actually call.

    The harness tools are not in the registry — they are dispatched in process,
    ahead of it — so a model that writes ``{"name": "note_write", ...}`` as
    content rather than as a structured call would have it read as prose and
    handed back to the user as an answer.  Every parser below asks this instead
    of asking the registry directly.
    """
    if harness is not None and harness.handles(name):
        return True
    return bool(tool_registry) and name in tool_registry.tools


def _parse_commands_format(obj: dict, tool_registry, harness=None) -> Optional[list[dict]]:
    """Parse the commands-style response format used by some models.

    Expects a dict like:
        {"state_analysis": "...", "explanation": "...",
         "commands": [{"keystrokes": "tool_name arg1 arg2\n", ...}],
         "is_task_complete": false}

    Returns a list of {"name": ..., "arguments": ...} dicts, or None if
    the format doesn't match.
    """
    if not isinstance(obj, dict) or "commands" not in obj:
        return None
    commands = obj.get("commands", [])
    if not isinstance(commands, list) or not commands:
        return None
    results = []
    for cmd in commands:
        keystrokes = cmd.get("keystrokes", "").strip()
        if not keystrokes:
            continue
        # keystrokes is "tool_name [args...]\n" — split into name and the rest
        parts = keystrokes.split(None, 1)
        tool_name = parts[0]
        if not _known_tool_name(tool_name, tool_registry, harness):
            continue
        # If there's text after the tool name, treat it as a single positional
        # argument (the tool schema decides how to interpret it).
        arguments = {}
        if len(parts) > 1:
            arguments = {"input": parts[1]}
        results.append(
            {
                "name": tool_name,
                "arguments": arguments,
                "_timeout_sec": cmd.get("timeout_sec"),
                "_is_blocking": cmd.get("is_blocking", True),
            }
        )
    return results if results else None


def _load_images(
    images: List[str] | str | None, chat_ui: Optional[ChatUIProtocol], verbose: bool
) -> list[str]:
    """Read image files from disk and return their base64-encoded bytes."""
    images_bytes: list[str] = []
    if isinstance(images, list):
        for image_path in images:
            if os.path.exists(image_path):
                with open(image_path, "rb") as image_file:
                    images_bytes.append(base64.b64encode(image_file.read()).decode("utf-8"))
            else:
                _log_to_ui_or_verbose(
                    f"Image file {image_path} not found, proceeding without this image.",
                    chat_ui,
                    verbose,
                    level="warning",
                )
    elif isinstance(images, str):
        image_path = images
        if os.path.exists(image_path):
            with open(image_path, "rb") as image_file:
                images_bytes = [base64.b64encode(image_file.read()).decode("utf-8")]
        else:
            _log_to_ui_or_verbose(
                f"Image file {image_path} not found, proceeding without this image.",
                chat_ui,
                verbose,
                level="warning",
            )
    return images_bytes


_STEP_MAX_CHARS = 120


async def _process_streaming_response(
    chat_completion,
    chat_ui: Optional[ChatUIProtocol],
    think: bool,
    on_first_token=None,
) -> tuple[str, str, dict, bool, Any, str | None]:
    """Consume a streaming chat completion and return accumulated results.

    Returns (full_content, full_reasoning, full_tool_calls_dict, ui_was_streaming, usage, finish_reason).
    ``usage`` is the
    CompletionUsage object from the final chunk (requires stream_options
    include_usage=True), or None if not available.  ``finish_reason`` is the
    stop reason from the final chunk (e.g. "stop", "tool_calls", "length").

    ``on_first_token`` fires once, on the first chunk carrying generated text
    — reasoning, content, or a tool-call delta.  That instant separates the
    prefill from the decode, which is the split telemetry needs and which the
    chunk loop is the only place that can see.
    """
    full_content = ""
    full_reasoning = ""
    full_tool_calls: dict = {}  # index -> {id, name, arguments}
    ui_streaming = False
    folded = False  # this turn's narration was retracted by stream_fold
    usage = None
    finish_reason: str | None = None
    in_think = think  # True if we expect <think>...</think> in delta.content

    try:
        async for chunk in chat_completion:
            # Capture usage from the final chunk (stream_options include_usage=True).
            # This must be read before stream_end() so set_context_usage can fire first.
            if chunk.usage is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            # Capture finish_reason when it arrives (usually the final chunk)
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
            delta = choice.delta

            if on_first_token and (delta.tool_calls or delta.content or _reasoning_text(delta)):
                on_first_token()
                on_first_token = None

            # Accumulate structured tool-call deltas
            if delta.tool_calls:
                # The first tool-call delta marks everything streamed so far as
                # narration, not the answer -- fold it before it can read as one.
                if chat_ui and not folded:
                    folded = True
                    chat_ui.stream_fold(_step_summary(full_content))
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in full_tool_calls:
                        full_tool_calls[idx] = {"id": "", "name": "", "arguments": ""}
                    if tc.id:
                        full_tool_calls[idx]["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            full_tool_calls[idx]["name"] += tc.function.name
                        if tc.function.arguments:
                            full_tool_calls[idx]["arguments"] += tc.function.arguments

            # vLLM/OpenAI: thinking tokens in a dedicated field, named differently
            # from one host to the next -- see _REASONING_FIELDS.
            reasoning_tok = _reasoning_text(delta)
            if reasoning_tok and not full_tool_calls:
                full_reasoning += reasoning_tok
                if chat_ui:
                    if not ui_streaming:
                        chat_ui.stream_start()
                        ui_streaming = True
                    chat_ui.stream_think_token(reasoning_tok)

            # Stream content (answer) tokens to UI
            if delta.content:
                token = delta.content
                full_content += token
                if chat_ui and not full_tool_calls:
                    if in_think:
                        # Three cases:
                        # 1. vLLM sends thinking via reasoning_content -> no <think> in content
                        # 2. Model chose not to think -> no <think> in content
                        # 3. Model embeds <think>...</think> inside content
                        if "<think>" not in full_content:
                            # Cases 1 & 2 -- stream answer directly
                            in_think = False
                            if not ui_streaming:
                                chat_ui.stream_start()
                                ui_streaming = True
                            chat_ui.stream_token(token)
                        elif "</think>" in full_content:
                            # Case 3 end: think block closed, stream the answer part
                            in_think = False
                            post_think = full_content.split("</think>", 1)[1]
                            if post_think:
                                if not ui_streaming:
                                    chat_ui.stream_start()
                                    ui_streaming = True
                                chat_ui.stream_token(post_think)
                        else:
                            # Case 3 mid: inside inline <think> block
                            if not ui_streaming:
                                chat_ui.stream_start()
                                ui_streaming = True
                            chat_ui.stream_think_token(token.replace("<think>", ""))
                    else:
                        if not ui_streaming:
                            chat_ui.stream_start()
                            ui_streaming = True
                        chat_ui.stream_token(token)

    except (APITimeoutError, *_TRANSPORT_TIMEOUT_ERRORS):
        # A read timeout is the transport handler's case: it retries the
        # call whole, with older tool results decayed — a smarter retry
        # than continuing from a partial.  Re-raise so it gets there.
        raise
    except Exception as e:  # noqa: BLE001 — httpx.RemoteProtocolError or similar mid-stream disconnect
        # A stream that died mid-answer must not look like one that never
        # happened.  The partial already reached the screen, the retries
        # below would regenerate it from scratch (minutes, sometimes an
        # hour of decoding, on a run that had already finished its work),
        # and when every retry dies the same way the turn returns
        # api_error and the run throws the partial away.  Salvage instead:
        # hand back what arrived with finish_reason="error", which the
        # resume machinery treats like finish_reason=length — one
        # continuation ask, stitched onto what is already on screen.
        logging.getLogger(__name__).warning("Chat-completions stream interrupted: %s", e)
        finish_reason = "error"

    return full_content, full_reasoning, full_tool_calls, ui_streaming, usage, finish_reason


async def _process_responses_streaming_response(
    events,
    chat_ui: Optional[ChatUIProtocol],
    on_first_token=None,
) -> tuple[str, str, dict, bool, Any, str | None]:
    """Consume a Responses-API event stream and return accumulated results.

    Same return contract as _process_streaming_response — (full_content,
    full_reasoning, full_tool_calls dict, ui_was_streaming, usage,
    finish_reason) — so the caller's post-stream handling reads both paths
    the same way.  The events differ from chat-completions chunks: reasoning
    arrives on its own item (text deltas, plus summary deltas for the
    models that summarize rather than expose raw thinking), tool calls are
    keyed by output_index rather than a tool index, and the turn's usage and
    stop reason ride the final response.completed event.
    """
    full_content = ""
    full_reasoning = ""
    full_tool_calls: dict = {}  # output_index -> {id, name, arguments}
    ui_streaming = False
    folded = False
    usage = None
    finish_reason: str | None = None

    async for event in _responses_events(events):
        if event is _RESPONSES_STREAM_DEAD:
            # The stream died mid-flight: whatever accumulated is a partial,
            # not an answer.  "error" feeds the same resume machinery as
            # finish_reason=length — see _cut_short.
            finish_reason = "error"
            break
        etype = getattr(event, "type", "")
        if on_first_token and etype in (
            "response.output_text.delta",
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
            "response.function_call_arguments.delta",
        ):
            on_first_token()
            on_first_token = None
        if etype == "response.output_text.delta":
            full_content += event.delta
            if chat_ui:
                if not ui_streaming:
                    chat_ui.stream_start()
                    ui_streaming = True
                chat_ui.stream_token(event.delta)
        elif etype in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
            if not full_tool_calls:
                full_reasoning += event.delta
                if chat_ui:
                    if not ui_streaming:
                        chat_ui.stream_start()
                        ui_streaming = True
                    chat_ui.stream_think_token(event.delta)
        elif etype == "response.function_call_arguments.delta":
            idx = event.output_index
            if idx not in full_tool_calls:
                full_tool_calls[idx] = {"id": "", "name": "", "arguments": ""}
            full_tool_calls[idx]["arguments"] += event.delta
            if chat_ui and not folded:
                folded = True
                chat_ui.stream_fold(_step_summary(full_content))
        elif etype == "response.function_call_arguments.done":
            idx = event.output_index
            entry = full_tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if event.arguments:
                entry["arguments"] = event.arguments
            if getattr(event, "name", None):
                entry["name"] = event.name
            if getattr(event, "call_id", None):
                entry["id"] = event.call_id
        elif etype == "response.output_item.added":
            item = event.item
            if getattr(item, "type", "") == "function_call":
                entry = full_tool_calls.setdefault(
                    event.output_index, {"id": "", "name": "", "arguments": ""}
                )
                if getattr(item, "call_id", None):
                    entry["id"] = item.call_id
                if getattr(item, "name", None):
                    entry["name"] = item.name
        elif etype == "response.completed":
            response = event.response
            u = getattr(response, "usage", None)
            if u is not None:
                usage = types.SimpleNamespace(
                    prompt_tokens=int(getattr(u, "input_tokens", 0) or 0),
                    completion_tokens=int(getattr(u, "output_tokens", 0) or 0),
                )
            finish_reason = "tool_calls" if full_tool_calls else _responses_finish_reason(response)
        elif etype == "response.incomplete":
            response = event.response
            finish_reason = _responses_finish_reason(response)
            u = getattr(response, "usage", None)
            if u is not None:
                usage = types.SimpleNamespace(
                    prompt_tokens=int(getattr(u, "input_tokens", 0) or 0),
                    completion_tokens=int(getattr(u, "output_tokens", 0) or 0),
                )
        elif etype == "response.failed":
            response = event.response
            error = getattr(response, "error", None)
            detail = getattr(error, "message", "") if error else ""
            logger.error("Responses stream failed: %s", detail or response)
            finish_reason = "error"
    return full_content, full_reasoning, full_tool_calls, ui_streaming, usage, finish_reason


# Yielded by _responses_events after a mid-stream disconnect, in place of an
# event.  The consumer maps it to finish_reason="error" — the same verdict the
# Ollama processor sets when its stream dies — so a partial answer from a dead


# stream cannot pass every truncation guard as a clean finish.
_RESPONSES_STREAM_DEAD = object()


async def _responses_events(events):
    """Iterate a Responses-API event source.

    The SDK's own stream manager is an async iterator already — this only
    adds the mid-stream disconnect handling, which the raw event iterator
    has no hook for.
    """
    try:
        async for event in events:
            yield event
    except (APITimeoutError, *_TRANSPORT_TIMEOUT_ERRORS):
        raise  # the transport handler retries this whole, with decay
    except Exception as e:  # noqa: BLE001 — a mid-stream disconnect ends the turn
        logging.getLogger(__name__).warning("Responses stream interrupted: %s", e)
        # Mark the stream dead so the consumer cannot read the partial as a
        # clean finish: with no response.completed event there is no
        # finish_reason, and None means "no evidence" to every guard
        # downstream.  See the matching "error" in the Ollama processor.
        yield _RESPONSES_STREAM_DEAD


def _responses_finish_reason(response) -> str:
    """The chat-completions stop reason a Response status maps to."""
    status = getattr(response, "status", None)
    if status == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        return "length" if reason == "max_output_tokens" else "stop"
    return "stop"


def _step_summary(full_content: str) -> str:
    """One-line summary of a folded turn's narration, for the step marker.

    The first sentence carries what the model was doing ("The ninja PATH
    issue again -- adding the venv to PATH:"); the rest is detail the tool
    calls and the final answer tell better.  Kept short because a marker
    that runs to several lines is the intermediate block again by other
    means.
    """
    text = _prose_alongside_tool_calls(full_content)
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    # First sentence, or the whole text when it is already short.
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    summary = m.group(1) if m else text
    if len(summary) > _STEP_MAX_CHARS:
        summary = summary[:_STEP_MAX_CHARS].rstrip() + "…"
    return summary


async def _ollama_process_streaming_response(
    chat_completion,
    chat_ui: Optional[ChatUIProtocol],
    think: bool,
    on_first_token=None,
) -> tuple[str, str, list | None, bool, int, str | None]:
    """Consume an Ollama streaming chat completion and return accumulated results.

    Returns (full_content, full_thinking, tool_calls_or_None, ui_was_streaming,
    prompt_eval_count, done_reason, eval_count).
    ``done_reason`` is Ollama's stop reason from the final chunk (e.g. "stop",
    "length"); it lets the caller detect token-budget truncation and resume.

    Ollama streaming differences from OpenAI:
    - Chunks have .message.content (str|None), no .choices
    - Tool calls arrive complete in the final chunk, not as deltas
    - No .usage field in streaming chunks
    """
    full_content = ""
    full_thinking = ""
    tool_calls = None
    ui_streaming = False
    folded = False  # this turn's narration was retracted by stream_fold
    prompt_eval_count = 0
    eval_count = 0
    done_reason = None

    try:
        async for chunk in chat_completion:
            # Capture the stop reason from the final chunk (done=True).
            dr = getattr(chunk, "done_reason", None)
            if dr:
                done_reason = dr

            if on_first_token and (
                chunk.message.tool_calls
                or chunk.message.content
                or getattr(chunk.message, "thinking", None)
            ):
                on_first_token()
                on_first_token = None

            # Tool calls arrive as whole objects, not deltas.  They used to
            # come only in the final chunk, and this code assumed that; the
            # server now streams one call per chunk, so overwriting per chunk
            # kept only the LAST call and serialized every parallel
            # spawn_subagent batch into three turns.  Accumulate instead.
            if chunk.message.tool_calls:
                # The fold happens on the first chunk carrying a call rather
                # than per-delta -- same decision, only later.
                if chat_ui and not folded:
                    folded = True
                    chat_ui.stream_fold(_step_summary(full_content))
                if tool_calls is None:
                    tool_calls = list(chunk.message.tool_calls)
                else:
                    tool_calls.extend(chunk.message.tool_calls)

            # Capture token counts from final chunk. prompt_eval_count drives
            # context tracking; eval_count is what the turn actually generated,
            # and without it every streamed Ollama run reports zero output
            # tokens — the non-streaming path below has always read it.
            pec = getattr(chunk, "prompt_eval_count", None)
            if pec:
                prompt_eval_count = pec
            ec = getattr(chunk, "eval_count", None)
            if ec:
                eval_count = ec

            # Thinking tokens (Ollama native think support)
            thinking_tok = getattr(chunk.message, "thinking", None)
            if thinking_tok and not tool_calls:
                full_thinking += thinking_tok
                if chat_ui:
                    if not ui_streaming:
                        chat_ui.stream_start()
                        ui_streaming = True
                    chat_ui.stream_think_token(thinking_tok)

            # Content tokens
            content_tok = chunk.message.content
            if content_tok and not tool_calls:
                full_content += content_tok
                if chat_ui:
                    if not ui_streaming:
                        chat_ui.stream_start()
                        ui_streaming = True
                    chat_ui.stream_token(content_tok)
    except (APITimeoutError, *_TRANSPORT_TIMEOUT_ERRORS):
        raise  # the transport handler retries this whole, with decay
    except Exception as e:  # noqa: BLE001 — httpx.RemoteProtocolError or similar mid-stream disconnect
        logging.getLogger(__name__).warning("Ollama stream interrupted: %s", e)
        # The disconnect must not read as a clean finish.  With no final
        # chunk there is no done_reason, and None downstream means "no
        # evidence" — every truncated-answer guard then falls through and
        # the partial is handed back as a complete reply.  "error" is the
        # caller's sign the turn ended without the host's verdict; the
        # resume machinery treats it like finish_reason=length.
        done_reason = "error"

    return (
        full_content,
        full_thinking,
        tool_calls,
        ui_streaming,
        prompt_eval_count,
        done_reason,
        eval_count,
    )


def _prose_alongside_tool_calls(full_content: str) -> str:
    """Return the answer text a model wrote before emitting tool calls.

    Streaming shows this text to the user (it arrives before the tool-call
    deltas), so it must survive into the conversation history — otherwise the
    model has no record of what it already said and follows the tool result
    with a bare "Done.", which is all the caller gets back.
    """
    if not full_content:
        return ""
    text = full_content.split("</think>", 1)[1] if "</think>" in full_content else full_content
    if "<think>" in text:  # unterminated think block — nothing was said out loud
        text = text.split("<think>", 1)[0]
    return text.strip()


# APITimeoutError.  An ``except (APITimeoutError, httpx.ReadTimeout)`` handler
# therefore misses the most common streaming failure — the stream stalls, the
# fork's read timeout fires, and the error falls through to the generic
# ``except Exception`` where it is logged with a full traceback instead of
# getting the timeout-specific retry.  Sweep every installed httpx variant
# for its ReadTimeout so the handler catches the real class whatever the
# SDK version bundles.
def _collect_read_timeout_errors() -> tuple:
    """Gather ReadTimeout classes from every installed httpx variant.

    Checks ``httpx`` and, when present, the OpenAI SDK's vendored ``httpx2``
    fork.  Returns a tuple for use in an ``except`` clause; always
    non-empty (httpx is a hard dependency), so the handler below never
    catches with an empty tuple.
    """
    classes = []
    for module_name in ("httpx", "httpx2"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, "ReadTimeout", None)
        if cls is not None and cls not in classes:
            classes.append(cls)
    return tuple(classes)


_TRANSPORT_TIMEOUT_ERRORS = _collect_read_timeout_errors()
