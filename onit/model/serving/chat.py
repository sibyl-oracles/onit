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

Chat function supporting private vLLM, OpenRouter.ai, and Ollama cloud models.
Provider is auto-detected from the host URL.
"""

import asyncio
import base64
import contextlib
import dataclasses
import importlib
import logging
import mimetypes
import os
import json
import re
import time
import types
import uuid
from datetime import datetime, timezone
import httpx
from pathlib import Path
from openai import AsyncOpenAI, OpenAIError, APITimeoutError, NotFoundError
from typing import List, Optional, Any

from ...contract.protocol import ChatUIProtocol
from .verify import (
    DEFAULT_TRUSTED_DOMAINS,
    REVISION_MAX_TOKENS,
    THINKING_VERDICT_MAX_TOKENS,
    VERDICT_MAX_TOKENS,
    has_tool_evidence,
    needs_verification,
    verify_answer,
)

from .harness import COMPACTION_NOTICE, HarnessTools
from .balancer import is_ollama_host as _balancer_is_ollama_host
from .balancer import is_local_ollama_port
from .results import CONTINUATION_PREFIX, handle_of, is_continued, is_decayed
from .interpreter import DEFAULT_CODE_TIMEOUT, DEFAULT_TOOL_TIMEOUT
from .state import (
    RunState,
    STOP_ANSWERED,
    STOP_PLANNING_EXHAUSTED,
    STOP_REPEATED_TOOL_CALL,
    STOP_REPETITION_LOOP,
    STOP_TRUNCATED,
    STOP_TURN_LIMIT,
)

from ...lib.text import split_instruction
from ...lib.schema import coerce_arguments, validate_arguments
from ...learn import describe_tool_call, redact_tool_args

# Ollama's own error type, aliased so a refusal can be told apart from a
# transient failure on that path.  It is not an OpenAIError: without this
# import every Ollama error fell into the generic ``except Exception`` in
# _ModelCaller.call_turn, and the retry re-sent the identical payload.
try:
    from ollama import AsyncClient as OllamaAsyncClient
    from ollama import ResponseError as OllamaResponseError

    OLLAMA_SDK_AVAILABLE = True
except ImportError:
    OllamaAsyncClient = None
    OLLAMA_SDK_AVAILABLE = False
    OllamaResponseError = None

logger = logging.getLogger(__name__)


# The OpenAI SDK vendors a forked HTTP stack: recent releases ship ``httpx2``
# and ``httpcore2`` instead of depending on ``httpx`` directly, and the fork's
# exception classes are distinct types — ``httpx2.ReadTimeout`` is not
# ``httpx.ReadTimeout`` (different MRO, ``is`` comparison False).  The SDK's
# streaming iterator also lets transport errors escape *unwrapped*: a read
# timeout mid-stream surfaces as the raw fork exception, never as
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

# Maximum characters for a tool response stored in conversation history.
# Larger responses are truncated to avoid blowing up the context window.
MAX_TOOL_RESPONSE = 16000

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
# with no way to recover.
CONNECT_TIMEOUT = 30.0
STREAM_STALL_TIMEOUT = 300.0


def _cached_tokens_of(usage) -> int | None:
    """Prefix-cache hit tokens from an OpenAI-shaped usage object, or None.

    vLLM (and OpenAI) report it at ``usage.prompt_tokens_details.cached_tokens``;
    a plain namespace built by the Responses path or an Ollama stream has no
    such field, and None means "unknown" — never 0, which would read as a
    cold cache and drag the run's hit rate down.
    """
    if usage is None:
        return None
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None:
        return None
    cached = getattr(details, "cached_tokens", None)
    return int(cached) if cached is not None else None


def _httpx_module():
    """Return the httpx variant the installed OpenAI SDK actually validates.

    OpenAI >= 3.x vendors ``httpx2`` and its client accepts only that fork's
    ``Timeout`` — passing ``httpx.Timeout`` raises "Invalid timeout: ...
    got <class 'httpx.Timeout'>".  Older SDKs import plain ``httpx``.
    Detecting on the SDK's own import beats version sniffing.
    """
    try:
        openai_module = importlib.import_module("openai")
    except ImportError:
        openai_module = None
    for attr in ("httpx2", "httpx"):
        module = getattr(openai_module, attr, None) if openai_module else None
        if module is None:
            try:
                module = importlib.import_module(attr)
            except ImportError:
                continue
        if module is not None and hasattr(module, "Timeout"):
            return module
    return httpx


_HTTPX_FOR_TIMEOUT = _httpx_module()


def _build_client_timeout(timeout, stream: bool, prompt_tokens: int = 0, httpx_module=None):
    """Return the timeout configuration for the API client.

    A positive ``timeout`` is used as-is (total request timeout).  ``None`` or
    a negative value means "no overall limit": connect time is still bounded,
    and when streaming, the gap between chunks is bounded by
    STREAM_STALL_TIMEOUT.  Streaming read timeouts apply per-chunk, so long
    generations are unaffected — only a genuine stall raises.

    ``prompt_tokens`` scales the *first* read, which for a streaming request
    is not a chunk gap at all: no bytes arrive until the server has queued the
    request and prefilled the whole prompt, so the stall budget has to cover
    queue + prefill.  At the 0.89 compaction threshold a 256k-window run
    regularly ships ~200k-token prompts, and a loaded endpoint can spend
    longer than the flat stall budget on prefill alone — the request then dies
    as a "stall" that was really a slow prefill.  The first read gets
    max(STREAM_STALL_TIMEOUT, ~1s per 300 prompt tokens, 600s); once tokens
    are flowing, per-chunk gaps stay at the flat stall budget.

    The ``Timeout`` object is built from the httpx variant the installed
    OpenAI SDK imports (``httpx2`` on OpenAI >= 3.x, ``httpx`` otherwise);
    the SDK's client rejects the other fork's class outright.

    An ``httpx_module`` may be passed to build the ``Timeout`` from a
    *specific* httpx variant instead.  This matters for the Ollama client:
    the ``ollama`` package is its own httpx consumer (it may sit on plain
    ``httpx`` while the OpenAI SDK sits on ``httpx2``), and an httpx that
    does not recognise a ``Timeout`` object stores the whole object into
    each of its fields — the connection pool then computes
    ``deadline = now + timeout`` on a ``Timeout`` and dies with
    ``unsupported operand type(s) for +: 'float' and 'Timeout'`` before a
    byte moves.  Cross-fork ``Timeout`` is rejected on one side and silently
    mangled on the other; either way the request never happens.
    """
    if timeout is not None and timeout >= 0:
        return timeout
    mod = httpx_module if httpx_module is not None else _HTTPX_FOR_TIMEOUT
    if not stream:
        return mod.Timeout(connect=CONNECT_TIMEOUT, read=None, write=30.0, pool=30.0)
    first_read = max(STREAM_STALL_TIMEOUT, min(600.0, prompt_tokens / 300.0))
    return mod.Timeout(connect=CONNECT_TIMEOUT, read=first_read, write=30.0, pool=30.0)


def _api_tool_payload(tool_items: list) -> list:
    """Project internal tool records onto what the chat-completions API defines.

    ``function`` carries exactly name/description/parameters there.  The
    registry also records ``returns``, captured from each MCP tool's
    outputSchema by ``_build_returns``, which is ours alone: no provider reads
    it, and one that validates the tool schema strictly rejects the request for
    carrying it.  Until then it is dead bytes in the payload of every request
    of every turn, on every tool.

    A projection rather than a deletion, so a field added to the internal
    record later does not reach the wire just because nobody thought about it.
    Anything that is not a recognizable tool record is passed through
    untouched — test doubles hand this whatever they please, and a payload
    builder is the wrong place to start rejecting things.
    """
    payload = []
    for item in tool_items:
        if not isinstance(item, dict) or not isinstance(item.get("function"), dict):
            payload.append(item)
            continue
        fn = item["function"]
        projected = {k: fn[k] for k in ("name", "description", "parameters") if k in fn}
        payload.append(
            {**{k: v for k, v in item.items() if k != "function"}, "function": projected}
        )
    return payload


# ── per-turn telemetry ──────────────────────────────────────────────────────


def _as_int(value) -> int:
    """Token counts as an int, whatever the provider actually returned.

    ``usage`` fields are absent on some providers, None on others, and a mock
    in tests; none of those should poison an accumulator.
    """
    return value if isinstance(value, int) else 0


def _as_float(value, default: float = 0.0) -> float:
    """A duration from config, which YAML may hand over as a string or None."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_positive_or_disabled(value, default: int = 50) -> int:
    """A loop ceiling from config: a positive count, or -1 for "no ceiling".

    YAML hands back whatever was typed, so a ceiling can arrive as a string, a
    float, or None.  Anything that is not a usable count falls back to
    ``default`` rather than to the opt-out, because the failure this guards
    against is a typo quietly turning a bound into an unbounded loop.  Values
    below 1 are the explicit opt-out and normalize to -1.
    """
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return n if n >= 1 else -1


class TurnMetrics:
    """Timing and token accounting for one ``chat()`` run, turn by turn.

    Wall time for an answer is the sum over turns of prefill + decode + tool
    execution, but the only figure reported was the decode rate of the final
    stream — blind to how many turns ran, to a prompt that grows with every
    tool result, and to the tools themselves.  A run can double in length with
    that number unchanged, which is exactly the case this exists to diagnose.
    It is also what the UIs now show as tok/s: see ``decode_rate``.

    The caller owns the dict; it is filled in as the loop runs rather than at
    the end, because the loop returns from a dozen places and a summary built
    on the way out would be missing from most of them.
    """

    def __init__(self, sink: dict):
        self.sink = sink
        self.turns: list = []
        sink.clear()
        sink.update(
            turns=self.turns,
            turn_count=0,
            tool_calls=0,
            model_s=0.0,
            tool_s=0.0,
            prefill_s=0.0,
            decode_s=0.0,
            compaction_s=0.0,
            compactions=0,
            api_retries=0,
            prompt_tokens_max=0,
            prompt_tokens_total=0,
            completion_tokens=0,
        )
        self._api_start = 0.0
        self._ttft = None

    # -- model call --------------------------------------------------------
    def start_api(self) -> None:
        """Mark the start of an API call.  Called again on each retry, so a
        retried turn is timed from the attempt that actually answered."""
        self._api_start = time.monotonic()
        self._ttft = None

    def first_token(self) -> None:
        """First chunk carrying generated text: the prefill is over."""
        if self._ttft is None and self._api_start:
            self._ttft = time.monotonic() - self._api_start

    def end_api(
        self, prompt_tokens=0, completion_tokens=0, finish_reason=None, cached_tokens=None
    ) -> None:
        # The streaming paths close the turn early, so the UI's footer can read
        # a sink that already includes the stream it is reporting on.  The
        # shared call further down then arrives second, and recording the turn
        # twice would halve the rate it just printed.
        if not self._api_start:
            return
        elapsed = time.monotonic() - self._api_start
        prompt_tokens = _as_int(prompt_tokens)
        completion_tokens = _as_int(completion_tokens)
        cached_tokens = _as_int(cached_tokens) if cached_tokens is not None else None
        self.turns.append(
            {
                "n": len(self.turns) + 1,
                "ttft_s": round(self._ttft, 3) if self._ttft is not None else None,
                "model_s": round(elapsed, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "finish_reason": finish_reason,
                "tools": [],
                "tool_s": 0.0,
            }
        )
        s = self.sink
        s["turn_count"] = len(self.turns)
        s["model_s"] = round(s["model_s"] + elapsed, 3)
        s["completion_tokens"] += completion_tokens
        s["prompt_tokens_max"] = max(s["prompt_tokens_max"], prompt_tokens)
        # Every turn's prompt, summed, because a run's cost is the sum and not
        # the peak: a 40-turn loop re-prefills a prompt that grows with each
        # tool result, and the peak alone would understate it ~20x.  The
        # provider bills all of them.
        s["prompt_tokens_total"] += prompt_tokens
        if cached_tokens is not None:
            # Prefix-cache hit rate is the health signal of the whole
            # instruction-split design: a warm cache turns most of the
            # standing payload's prefill into a no-op.  Summed so the run's
            # hit rate is a token-weighted average, not a mean of turns.
            s["cached_tokens"] = s.get("cached_tokens", 0) + cached_tokens
            s["prompt_tokens_sum"] = s.get("prompt_tokens_sum", 0) + prompt_tokens
        if self._ttft is not None:
            # Only streamed turns can separate the two: without a first-token
            # timestamp there is no line between waiting and generating.
            s["prefill_s"] = round(s["prefill_s"] + self._ttft, 3)
            s["decode_s"] = round(s["decode_s"] + max(elapsed - self._ttft, 0.0), 3)
        self._api_start = 0.0

    # -- tools and compaction ----------------------------------------------
    def add_tools(self, names: list, seconds: float, runs: list | None = None) -> None:
        """Record the tools a turn ran.

        ``runs`` carries how each call went — ok, duration, result size — which
        is what makes a trajectory diagnosable after the fact.  It is optional
        because the aggregate is what the status line needs, and a caller that
        only has the names still gets correct timing and counts.
        """
        if self.turns:
            self.turns[-1]["tools"] = list(names)
            self.turns[-1]["tool_s"] = round(seconds, 3)
            if runs:
                self.turns[-1]["tool_runs"] = list(runs)
        self.sink["tool_calls"] += len(names)
        self.sink["tool_s"] = round(self.sink["tool_s"] + seconds, 3)

    def add_retry(self) -> None:
        """An API call that had to be made again.  A run that retried twice and
        answered is not the same run as one that answered first time, and the
        turn timings alone cannot tell them apart."""
        self.sink["api_retries"] += 1

    def add_compaction(self, seconds: float) -> None:
        """Compaction is an extra LLM call the user never asked for — counted
        separately so its cost isn't read as the model being slow."""
        self.sink["compactions"] += 1
        self.sink["compaction_s"] = round(self.sink["compaction_s"] + seconds, 3)

    def add_verification(self, seconds: float, issues: int = 0, revised: bool = False) -> None:
        """The fact-check that runs after the answer is written.

        It lands after the last token the user saw, so it is time they wait
        with a finished answer already on screen — a different kind of second
        from the ones before it, and worth telling apart when the total looks
        too high.
        """
        s = self.sink
        s["verify_s"] = round(s.get("verify_s", 0.0) + seconds, 3)
        s["verify_issues"] = s.get("verify_issues", 0) + issues
        s["verify_revisions"] = s.get("verify_revisions", 0) + (1 if revised else 0)


def decode_rate(m: dict) -> float:
    """Generation rate in tokens/sec across every turn of a run.

    Counts what the model actually produced -- reasoning, answer, and the
    tool-call arguments no UI ever displays -- as the provider's own usage
    reports it, over the time spent decoding it.  The alternative the UIs used
    to compute, answer tokens streamed to the screen divided by a clock that
    started at the first *thinking* token, understates a reasoning model by
    however much of its output it spent thinking.

    Zero when the run was not streamed: ``decode_s`` can only be separated from
    prefill on a stream, and a rate that silently included the prefill wait
    would be a different measurement wearing the same label.
    """
    if not m:
        return 0.0
    tokens = m.get("completion_tokens") or 0
    seconds = m.get("decode_s") or 0.0
    if tokens <= 0 or seconds <= 0:
        return 0.0
    return tokens / seconds


def provider_label(host: str) -> str:
    """Short human label for an endpoint, the way the status line names it.

    The host is what the config holds and what an error quotes, which makes it
    too long to sit in a one-line footer.  This collapses the endpoints people
    actually run to a word, and leaves anything unrecognized as its own
    hostname so an unfamiliar endpoint is still identifiable rather than
    mislabelled as something it is not.
    """
    h = (host or "").lower()
    if not h:
        return "?"
    if "api.ollama.com" in h or "ollama.com" in h or "ollama.ai" in h:
        return "ollama-cloud"
    if "api.anthropic.com" in h:
        return "claude"
    if "localhost" in h or "127.0.0.1" in h or "0.0.0.0" in h:
        # Ollama's port is its own answer: the OpenAI-compatible path sits
        # under /v1, so the path cannot decide this one, and the preset OnIt
        # writes is the /v1 form.  Any other local server is OpenAI-shaped
        # when served under /v1 (vLLM, SGLang, LM Studio).
        if ":11434" in h:
            return "ollama"
        return "openai-compat" if "/v1" in h else "ollama"
    if "openrouter" in h:
        return "openrouter"
    if "api.openai.com" in h:
        return "openai"
    if "vercel" in h:
        return "vercel"
    if "/v1" in h:
        return "openai-compat"
    # Whatever it is, minus the scheme and any path -- the host part is what
    # identifies an unfamiliar endpoint, and the scheme is not it.
    rest = h.split("://", 1)[-1]
    return rest.split("/")[0] or "?"


def format_token_footer(
    m: dict,
    *,
    session: str = "",
    model: str = "",
    provider: str = "",
    data_path: str = "",
    version: str = "",
    elapsed: float = 0.0,
    tok_s: float = 0.0,
) -> str:
    """One stats line for a finished run: session, model, endpoint, tokens, time.

    ``session thesis-ch3 · model qwen3-coder · provider ollama · 4,698,819 tok
    (4,665,239 in / 33,580 out, 1,234 cached) · 316.6s`` — the in/out split is
    the point of it.  A single total cannot distinguish a run that thought
    hard from one that re-read the same tool results forty times: the first is
    expensive in generation, the second in prefill, and only the split says
    which.  Cached rides inside the split when the provider reports it: the
    prompt total already counts cached tokens as read, so without the third
    number a cache-heavy run looks like it re-read everything.
    Everything is optional and drops out when unknown, so a caller with
    nothing but a sink still gets a useful line.

    ``session`` comes first because it is the one field that answers a
    question about *this* run rather than about the machine: a bare ``onit``
    continues the last session, and without this the line said which model
    answered without ever saying which conversation it was answering in.
    ``version`` sits after the directory: which build produced the run is part
    of what the run was, and it is the one field that is constant for a given
    install, so it anchors the line without crowding the per-run numbers.
    """
    prompt_tokens = _as_int((m or {}).get("prompt_tokens_total"))
    completion_tokens = _as_int((m or {}).get("completion_tokens"))
    total = prompt_tokens + completion_tokens
    parts = []
    if session:
        parts.append(f"session {session}")
    if model:
        parts.append(f"model {model}")
    if provider:
        parts.append(f"provider {provider}")
    if data_path:
        parts.append(f"dir {data_path}")
    if version:
        parts.append(f"v{version}")
    cached_tokens = _as_int((m or {}).get("cached_tokens"))
    if total > 0:
        split = f"{prompt_tokens:,} in / {completion_tokens:,} out"
        # Only when the provider reports it: a bare split must not read as
        # "none of it was cached".
        if cached_tokens and cached_tokens > 0:
            split += f", {cached_tokens:,} cached"
        parts.append(f"{total:,} tok ({split})")
    elif total == 0 and m and m.get("turn_count"):
        # A run that recorded turns but no usage: the provider does not report
        # it.  Saying so beats printing "0 tok", which reads as a free run.
        parts.append("tok not reported")
    if tok_s and tok_s > 0:
        parts.append(f"{tok_s:.1f} tok/s")
    if elapsed and elapsed > 0:
        parts.append(f"{elapsed:.1f}s")
    return " · ".join(parts)


def summarize_metrics(m: dict) -> str:
    """One-line rendering of a TurnMetrics sink, for logs and status lines."""
    if not m or not m.get("turn_count"):
        return "no turns recorded"
    parts = [
        f"{m['turn_count']} turn(s)",
        f"{m['tool_calls']} tool call(s)",
        f"model {m['model_s']:.1f}s (prefill {m['prefill_s']:.1f}s, decode {m['decode_s']:.1f}s)",
        f"tools {m['tool_s']:.1f}s",
    ]
    _pt, _ct = m.get("prompt_tokens_total", 0), m.get("completion_tokens", 0)
    if _pt or _ct:
        # The in/out split first, the peak after it: the split is what the run
        # cost, the peak is what the largest single turn had to carry.
        parts.append(f"{_pt + _ct:,} tok ({_pt:,} in / {_ct:,} out)")
    if m.get("prompt_tokens_max"):
        parts.append(f"peak prompt {m['prompt_tokens_max']:,} tok")
    if m.get("compactions"):
        parts.append(f"{m['compactions']} compaction(s) {m['compaction_s']:.1f}s")
    _pt_sum, _ct_sum = m.get("prompt_tokens_sum", 0), m.get("cached_tokens", 0)
    if _pt_sum > 0 and _ct_sum > 0:
        parts.append(f"cache {_ct_sum / _pt_sum:.0%} hit")
    if m.get("verify_s"):
        _verdict = (
            f"{m['verify_issues']} claim(s) corrected" if m.get("verify_revisions") else "clean"
        )
        parts.append(f"fact-check {m['verify_s']:.1f}s ({_verdict})")
    return " | ".join(parts)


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


def _is_ollama_host(host: str) -> bool:
    """Return True when host points to an Ollama endpoint, cloud or local.

    Delegates to ``balancer.is_ollama_host``, the one copy of the rule.  This
    module had its own, matching only ``ollama.com`` and ``ollama.ai``, while
    the balancer and the setup wizard both counted local Ollama -- so a server
    at ``localhost:11434`` was held back from rotation *as* Ollama and then
    driven down the OpenAI-compatible path as if it were vLLM.
    """
    return _balancer_is_ollama_host(host)


def _is_openai_host(host: str) -> bool:
    """True when host is OpenAI's first-party chat completions endpoint.

    OpenAI validates its request body strictly and rejects unknown
    parameters with a 400, so the vLLM extensions OnIt sends by default
    (``top_k``, ``min_p``, ``repetition_penalty``,
    ``chat_template_kwargs``) must not go out to it.  Output budget is
    spelled ``max_completion_tokens`` there — ``max_tokens`` is deprecated
    and the reasoning models refuse it outright.
    """
    return "api.openai.com" in host


def _normalize_openai_base_url(host: str) -> str:
    """Collapse a full chat-completions URL to the SDK base URL.

    The SDK appends ``/chat/completions`` to ``base_url`` itself, so a host
    configured as ``.../v1/chat/completions`` would otherwise double the path
    (``POST /v1/chat/completions/chat/completions``) and 404 on every call.
    """
    if not host or "api.openai.com" not in host:
        return host
    base = host.rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if base.lower().endswith(suffix):
            base = base[: -len(suffix)]
            logger.warning("Host %s looks like a full endpoint URL; using base URL %s.", host, base)
            break
    return base


def _is_openai_reasoning_model(model: str) -> bool:
    """Whether a model id names one of OpenAI's reasoning families.

    The o-series, gpt-5.x and gpt-6.x reason by default, and on
    /v1/chat/completions a reasoning model either refuses function tools
    under any non-none effort or refuses "none" itself — so no effort is
    sent to one until its own 400 asks for a value.  Everything else
    (gpt-4o and friends) takes "none" without complaint, and sending it
    keeps a chatty default from burning the output budget on thinking
    the request never asked for.
    """
    name = (model or "").lower()
    if re.match(r"^o[134](-|$)", name) or name.startswith("o4"):
        return True
    return bool(re.match(r"^gpt-[56](\b|[.\-])", name))


def _is_openai_responses_model(model: str) -> bool:
    """Whether a model id must be served over /v1/responses.

    The gpt-6 family reasons by default, and /v1/chat/completions has no
    request it will accept from one that carries function tools: any non-none
    effort is refused ("Function tools with reasoning_effort are not
    supported"), and the "none" that error suggests is refused in its turn
    ("does not support 'none' with this model" — low/medium/high/xhigh only).
    The Responses API is the endpoint that serves this family at all, which
    is the advice the 400 itself gives, and it is also where the reasoning
    arrives in a field OnIt can stream.
    """
    name = (model or "").lower()
    return bool(re.match(r"^gpt-6(\b|[.\-])", name))


def _responses_text_of(content) -> str:
    """The plain text of a message content, string or part list alike."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content)


def _openai_responses_input(messages: list) -> list:
    """Project chat-completions messages onto Responses-API input items.

    The loop's history stays in chat-completions shape — every other provider
    reads it as-is — so this conversion runs per request, the same bargain
    _adapt_messages_for_ollama strikes for Ollama.  Three shapes matter:

    - plain messages become EasyInputMessage items (role + content), which
      accept every role including assistant and take a bare string;
    - an assistant message carrying tool_calls becomes one function_call item
      per call (arguments as the JSON string the API wants, whether the
      history kept it as a string or already parsed it to a dict), with any
      prose written alongside it kept as its own message item — the model
      needs its own narration to know what it already said;
    - a tool message becomes the function_call_output its call_id asks for.

    Reasoning items are deliberately not replayed: with store=False the calls
    are self-contained (arguments + call_id + name), and the model re-reasons
    from the transcript rather than from a summary it cannot see.
    """
    items: list = []
    for msg in messages:
        if not isinstance(msg, dict):
            # An SDK ChatCompletionMessage kept as history by the non-streaming
            # path: read the same fields the dicts carry.
            msg = {
                "role": getattr(msg, "role", "assistant"),
                "content": getattr(msg, "content", None),
                "tool_calls": [
                    {
                        "id": tc.id,
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in (getattr(msg, "tool_calls", None) or [])
                ],
            }
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "tool":
            output: Any = _responses_text_of(content)
            if isinstance(content, list):
                # A vision tool result: text plus image parts, both of which
                # the output field accepts as content items.
                parts = [{"type": "input_text", "text": _responses_text_of(content)}]
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        url = (part.get("image_url") or {}).get("url", "")
                        if url:
                            parts.append({"type": "input_image", "image_url": url})
                output = parts
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.get("tool_call_id", ""),
                    "output": output,
                }
            )
            continue
        tool_calls = msg.get("tool_calls")
        if role == "assistant" and tool_calls:
            prose = _responses_text_of(content)
            if prose.strip():
                items.append({"type": "message", "role": "assistant", "content": prose})
            for tc in tool_calls:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                args = fn.get("arguments", "{}")
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.get("id", "") if isinstance(tc, dict) else "",
                        "name": fn.get("name", "") if isinstance(tc, dict) else "",
                        "arguments": args if isinstance(args, str) else json.dumps(args),
                    }
                )
            continue
        if isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    parts.append({"type": "input_text", "text": part.get("text", "")})
                elif part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    if url:
                        parts.append({"type": "input_image", "image_url": url})
            if parts:
                items.append({"type": "message", "role": role, "content": parts})
            continue
        text = _responses_text_of(content)
        if text.strip():
            items.append({"type": "message", "role": role, "content": text})
    return items


def _strip_internal_keys(messages: list) -> list:
    """Drop bookkeeping keys no provider should ever see.

    ``_compaction`` rides on the compacted user message so the caller can
    advance the incremental-summary cursor; it is popped here, at the last
    point before any request is built, so the marker can never leak into a
    payload regardless of which provider path runs.  Returns the same list —
    the keys are popped in place.
    """
    for msg in messages:
        if isinstance(msg, dict):
            msg.pop("_compaction", None)
    return messages


def _openai_responses_tools(tools: list) -> list:
    """Flatten chat-completions tool records into Responses-API function tools.

    The Responses API carries name/description/parameters at the top level
    rather than under ``function``, and its ``strict`` flag asks for a
    schema-perfect definition OnIt's registry does not promise — every tool
    goes out with strict False rather than have one loose schema refuse the
    whole request.  Anything not in chat-completions shape passes through
    untouched: test doubles hand this whatever they please, and a payload
    builder is the wrong place to start rejecting things.
    """
    out = []
    for t in tools or []:
        if isinstance(t, dict) and isinstance(t.get("function"), dict):
            fn = t["function"]
            out.append(
                {
                    "type": "function",
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                    "strict": False,
                }
            )
        else:
            out.append(t)
    return out


def _openai_responses_reasoning_effort(think: bool) -> str:
    """The reasoning effort a turn asks for, on the Responses API.

    Thinking on is a medium pass — enough to plan a multi-step task.  Off is
    still "low" rather than "none": the turn is choosing which tool to call
    next, and zero reasoning turns that choice into a guess.
    """
    return "medium" if think else "low"


def _openai_responses_result(response) -> tuple:
    """Flatten a completed Response into the variables the loop already reads.

    Returns (content, reasoning, tool_calls, finish_reason, usage), with
    tool_calls as chat-completions-shaped SimpleNamespace objects (id +
    function.name + function.arguments) and usage carrying
    prompt_tokens/completion_tokens — the two shapes every consumer after the
    retry loop already reads, so the loop's tool dispatch, continuation
    accounting and context tracking need no second path.
    """
    content = ""
    reasoning = ""
    tool_calls = []
    for item in getattr(response, "output", None) or []:
        kind = getattr(item, "type", None)
        if kind == "message":
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", "") in ("output_text", "refusal"):
                    content += getattr(part, "text", "") or ""
        elif kind == "reasoning":
            for part in getattr(item, "summary", None) or []:
                reasoning += getattr(part, "text", "") or ""
            for part in getattr(item, "content", None) or []:
                reasoning += getattr(part, "text", "") or ""
        elif kind == "function_call":
            tool_calls.append(
                types.SimpleNamespace(
                    id=getattr(item, "call_id", "") or f"call_{uuid.uuid4().hex[:24]}",
                    function=types.SimpleNamespace(
                        name=getattr(item, "name", ""),
                        arguments=getattr(item, "arguments", "") or "{}",
                    ),
                )
            )
    status = getattr(response, "status", None)
    if status == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        finish_reason = "length" if reason == "max_output_tokens" else "stop"
    else:
        finish_reason = "tool_calls" if tool_calls else "stop"
    usage = None
    u = getattr(response, "usage", None)
    if u is not None:
        usage = types.SimpleNamespace(
            prompt_tokens=int(getattr(u, "input_tokens", 0) or 0),
            completion_tokens=int(getattr(u, "output_tokens", 0) or 0),
        )
    return content, reasoning, (tool_calls or None), finish_reason, usage


def _resolve_api_key(host: str, host_key: str = "EMPTY", endpoint_name: str | None = None) -> str:
    """The API key an endpoint is authenticated with.

    In order: the key the caller was given (an endpoint's ``api_key`` from the
    config, or a --host-key on the command line), then the key stored for this
    endpoint's URL -- under its account label first, when one is set -- then
    the key stored for the URL unlabeled, then the provider-named secret its
    URL selects.

    That last step is the pre-endpoint-key arrangement, kept so an install that
    predates it keeps working; ``onit.setup.LEGACY_ENDPOINT_KEYS`` holds the
    URL-to-secret rule, which the setup wizard reads from the same place.

    "EMPTY" is the no-key default: vLLM started without --api-key accepts any
    bearer token, so an unauthenticated endpoint needs no configuration at all.
    A provider that cannot answer without a key raises instead, because the
    alternative is a 401 several seconds into the first task.
    """
    if host_key and host_key != "EMPTY":
        return host_key
    try:
        from onit.setup import get_endpoint_key, get_secret, legacy_key_for
    except Exception:
        return host_key

    key = get_endpoint_key(host, endpoint_name)
    if key:
        return key

    keyring_key, env_var, label, required = legacy_key_for(host)
    key = os.environ.get(env_var, "")
    if not key:
        try:
            key = get_secret(keyring_key) or ""
        except Exception:
            pass
    if key:
        return key
    if required:
        raise ValueError(
            f"{label} requires an API key. Set it via:\n"
            "  - onit setup (recommended)\n"
            "  - the endpoint's 'api_key' in the config YAML\n"
            f"  - {env_var} environment variable"
        )
    return host_key


#: Hosts _normalize_ollama_base_url has already trimmed a suffix from.  The
#: trim runs per request, so the warning keys on the host as configured --
#: the same host keeps its one warning, a different spelling warns again.
_OLLAMA_TRIM_WARNED: set[str] = set()


def _normalize_ollama_base_url(host: str) -> str:
    """Drop an OpenAI-style path suffix from an Ollama host.

    The native SDK appends ``/api/...`` to whatever host it is given, so a
    host carrying ``/v1`` or ``/api`` asks the server for ``/v1/api/chat``
    and 404s on every call.  Only the scheme and authority are meaningful
    here; the catalogue lives at the root.

    The suffix is not user error, though: ``http://localhost:11434/v1`` is
    the spelling every preset, README and serving doc hands out for a local
    Ollama, because the native root 404s the OpenAI-style path a request
    actually takes.  So for a host on the Ollama port the trim is protocol
    selection and logs at debug; a suffix on any other host is still worth
    a look, and warns -- once per host, because this runs per request.
    """
    if not host:
        return host
    base = host.rstrip("/")
    for suffix in ("/v1", "/api"):
        if base.lower().endswith(suffix):
            trimmed = base[: -len(suffix)]
            if is_local_ollama_port(host):
                logger.debug("Local Ollama host %s: using the native root %s.", host, trimmed)
            else:
                if host not in _OLLAMA_TRIM_WARNED:
                    _OLLAMA_TRIM_WARNED.add(host)
                    logger.warning(
                        "Ollama host %s carries an OpenAI-style path; using %s.", host, trimmed
                    )
            return trimmed
    return base


def _ollama_httpx_module():
    """The httpx variant the installed ``ollama`` package builds on.

    ``ollama`` is an independent httpx consumer: it may sit on plain
    ``httpx`` while the OpenAI SDK sits on ``httpx2``, and a ``Timeout``
    from the other fork is silently mangled into every timeout field —
    the pool then dies on ``now + timeout`` before a byte moves.  Resolve
    the module ollama's own client module imported, so the timeout handed
    to ``OllamaAsyncClient`` is a type that httpx actually recognises.
    """
    try:
        import ollama._client as _ollama_client_module

        for name in ("httpx2", "httpx"):
            module = getattr(_ollama_client_module, name, None)
            if module is not None and hasattr(module, "Timeout"):
                return module
    except Exception:  # pragma: no cover — ollama layout changed
        logger.debug("cannot locate ollama's httpx", exc_info=True)
    import httpx

    return httpx


_OLLAMA_HTTPX = _ollama_httpx_module()


def _create_ollama_client(
    host: str, api_key: str, timeout, stream: bool = True, prompt_tokens: int = 0
):
    """Create an OllamaAsyncClient configured for the given host and API key."""
    if not OLLAMA_SDK_AVAILABLE:
        raise ImportError("The 'ollama' package is required for Ollama cloud support.")
    return OllamaAsyncClient(
        host=_normalize_ollama_base_url(host),
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=_build_client_timeout(
            timeout,
            stream,
            prompt_tokens=prompt_tokens,
            httpx_module=_OLLAMA_HTTPX,
        ),
    )


# ── endpoint metadata caches ────────────────────────────────────────────────
# The model a host serves and the size of its context window are properties of
# a running server, not of a request, but both were re-queried on every chat()
# call — two HTTP round trips sitting in front of the first token of every
# task.  They are cached here.
#
# The caches live inside the helpers rather than at the call site in chat() so
# that a test patching a helper patches the caching away with it, and so the
# fallback path below can invalidate a stale answer in one place.
#
# A successful answer is kept for the life of the process.  A failure is kept
# only briefly: a host that was down or slow during one call is asked again on
# the next, instead of a single bad moment costing context accounting until
# the process restarts.
_MODEL_ID_CACHE: dict = {}  # host -> model id
_MAX_CONTEXT_CACHE: dict = {}  # (host, model) -> (value, expires_at)
_OLLAMA_CONTEXT_CACHE: dict = {}  # model -> (value, expires_at)
_NEGATIVE_CACHE_TTL = 300.0  # seconds a "could not determine" answer sticks

# Ollama models that turned out not to take the thinking switch, and the
# models whose /api/show capabilities say so up front.  Both keyed by model
# name, both consulted by ``_ollama_think_unsupported``.
#
# Ollama rejects ``think: true`` with a 400 ("<model> does not support
# thinking") for a model built without the capability, and the generic retry
# then re-sends the identical payload -- three times, then a dead turn.  The
# switch has to be *dropped* on the retry, and remembered so later turns do
# not pay for the same rejection.
_NO_OLLAMA_THINK: dict = {}  # model -> expires_at (a rejection was seen)
_OLLAMA_THINKING_CAPS: dict = {}  # model -> bool (from /api/show capabilities)

# Hosts that rejected chat_template_kwargs (see _verify_ask).  Remembered so
# that a server whose chat template has no thinking switch costs one failed
# call rather than one per answer.
#
# Held with an expiry rather than for the life of the process, and set only
# when the server actually refused the parameter.  What it costs to get this
# wrong is not small: with the switch, a verdict measured 0.19s; without it,
# the same verdict arrives behind 1,100–1,500 tokens of reasoning at 15–21s.
# Blacklisting a host on any error at all — a timeout, a 502, a dropped
# connection — would trade every later fact-check on that host for that, which
# is exactly what used to happen.
_NO_TEMPLATE_KWARGS: dict = {}  # host -> expires_at
_NO_TEMPLATE_KWARGS_TTL = 1800.0  # seconds; a re-deploy gets a fresh hearing

# What a server says when it means "I do not accept that parameter", as
# opposed to "I am busy" or "I fell over".
_TEMPLATE_KWARGS_REJECTED = (
    "chat_template_kwargs",
    "enable_thinking",
    "extra_body",
    "unexpected keyword",
    "unrecognized",
    "not permitted",
    "unknown field",
    "unknown parameter",
    "unsupported value",
    "unsupported parameter",
    "invalid parameter",
    "does not support",
    "not supported",
)


def _template_kwargs_unsupported(host: str) -> bool:
    """Whether this host is currently known to refuse chat_template_kwargs."""
    expires = _NO_TEMPLATE_KWARGS.get(host)
    if expires is None:
        return False
    if time.monotonic() >= expires:
        del _NO_TEMPLATE_KWARGS[host]
        return False
    return True


def _is_parameter_rejection(error: Exception) -> bool:
    """Whether the server refused the parameter, rather than the request.

    A 400 naming the parameter is the server telling us it does not take it.
    Everything else — a timeout, a rate limit, a 5xx, a connection reset — is
    the request failing for reasons that will be different next time, and must
    not be remembered as a property of the host.
    """
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    text = str(error).lower()
    if isinstance(status, int) and not (400 <= status < 500):
        return False
    if isinstance(status, int) and status in (408, 409, 425, 429):
        return False
    return any(marker in text for marker in _TEMPLATE_KWARGS_REJECTED)


def reset_endpoint_caches() -> None:
    """Forget every cached model id and context window.

    For tests, and for callers that reconfigure an endpoint in-process.
    """
    _MODEL_ID_CACHE.clear()
    _MAX_CONTEXT_CACHE.clear()
    _OLLAMA_CONTEXT_CACHE.clear()
    _NO_TEMPLATE_KWARGS.clear()
    _NO_OLLAMA_THINK.clear()
    _OLLAMA_THINKING_CAPS.clear()


def _cache_get(cache: dict, key) -> tuple:
    """Look up a (value, expires_at) entry. Returns (hit, value).

    A cached success never expires; a cached failure does.
    """
    entry = cache.get(key)
    if entry is None:
        return False, None
    value, expires_at = entry
    if value is not None or expires_at > time.monotonic():
        return True, value
    return False, None


def _cache_put(cache: dict, key, value):
    cache[key] = (value, time.monotonic() + _NEGATIVE_CACHE_TTL)
    return value


async def _ollama_resolve_model_id(client, host: str) -> str:
    """Fetch the first available model from an Ollama endpoint via client.list()."""
    cached = _MODEL_ID_CACHE.get(host)
    if cached:
        return cached
    response = await client.list()
    if not response.models:
        raise ValueError(f"No models available at {host}")
    model_id = response.models[0].model
    logger.info("Auto-detected Ollama model: %s from %s", model_id, host)
    _MODEL_ID_CACHE[host] = model_id
    return model_id


async def _resolve_model_id(client: AsyncOpenAI, host: str) -> str:
    """Fetch the first available model ID from the endpoint.

    vLLM typically serves a single model, so models.data[0].id is used.
    For OpenRouter, the caller should always supply the model name explicitly.
    """
    cached = _MODEL_ID_CACHE.get(host)
    if cached:
        return cached
    models = await client.models.list()
    if not models.data:
        raise ValueError(f"No models available at {host}")
    model_id = models.data[0].id
    logger.info("Auto-detected model: %s from %s", model_id, host)
    _MODEL_ID_CACHE[host] = model_id
    return model_id


async def list_models(
    host: str, host_key: str = "EMPTY", endpoint_name: str | None = None, timeout: float = 15.0
) -> list[str]:
    """Every model id the endpoint at ``host`` will answer for, sorted.

    The auto-detection path above only ever wants the first entry, so it never
    had a reason to keep the rest.  The interactive ``\\model`` command does:
    it offers the list to choose from, and a name the endpoint does not serve
    is a 404 on the next task rather than an error at the moment of typing.

    Raises whatever the client raises — the caller reports it to the user.
    """
    api_key = _resolve_api_key(host, host_key, endpoint_name)
    host = _normalize_openai_base_url(host)
    if _is_ollama_host(host):
        client = _create_ollama_client(host, api_key, timeout, stream=False)
        resp = await client.list()
        return sorted(m.model for m in (resp.models or []) if m.model)
    client = AsyncOpenAI(
        base_url=host, api_key=api_key, timeout=_build_client_timeout(timeout, stream=False)
    )
    models = await client.models.list()
    return sorted(m.id for m in (models.data or []) if m.id)


async def _autodetect_fallback_model(
    client, ollama_client, is_ollama: bool, host: str, current_model: str
) -> Optional[str]:
    """After a 404 for the configured model, auto-detect what the host serves.

    A stale ``serving.model`` (e.g. after the server was redeployed with a
    different model) 404s on every request even though the host is up.
    Returns the detected model name, or None if detection failed or it matches
    the name that already 404'd.
    """
    # The cached id is what just 404'd if it came from an earlier auto-detect,
    # and a cache hit here would re-detect the dead name, compare it equal to
    # the current model, and report "no fallback" forever.  Ask the host again.
    _MODEL_ID_CACHE.pop(host, None)
    try:
        detected = (
            await _ollama_resolve_model_id(ollama_client, host)
            if is_ollama
            else await _resolve_model_id(client, host)
        )
    except Exception as e:
        logger.error("Model fallback auto-detection failed for %s: %s", host, e)
        return None
    if detected and _is_openai_host(host) and not detected.startswith("gpt-"):
        # OpenAI's /v1/models is a huge arbitrary-ordered list that includes
        # non-chat endpoints (whisper-1, tts-1, ...); data[0] may be anything.
        # A silent fallback onto a non-chat model would fail differently and
        # more confusingly than the 404 that triggered detection.
        logger.error(
            "OpenAI auto-detection picked non-chat model %s; set an explicit chat model instead.",
            detected,
        )
        return None
    return detected if detected != current_model else None


async def _get_model_max_context(host: str, api_key: str, model: str) -> Optional[int]:
    """Query vLLM for the model's maximum context length.

    vLLM exposes ``max_model_len`` in the ``/v1/models`` response as an extra
    field.  Returns None for OpenRouter or any host that doesn't provide it.
    """
    hit, cached = _cache_get(_MAX_CONTEXT_CACHE, (host, model))
    if hit:
        return cached
    try:
        async with httpx.AsyncClient(timeout=10.0) as http_client:
            resp = await http_client.get(
                f"{host.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if resp.status_code == 200:
                for m in resp.json().get("data", []):
                    if m.get("id") == model:
                        val = m.get("max_model_len")
                        if val:
                            return _cache_put(_MAX_CONTEXT_CACHE, (host, model), int(val))
    except Exception as e:
        logger.debug("Could not query max_model_len from vLLM: %s", e)
    return _cache_put(_MAX_CONTEXT_CACHE, (host, model), None)


async def _get_ollama_max_context(client, model: str) -> Optional[int]:
    """Query Ollama for the model's native maximum context length.

    Ollama exposes per-architecture metadata via ``client.show(model)``; the
    context window lives in ``modelinfo`` under the key ``<arch>.context_length``
    (e.g. ``qwen3.context_length``).  Returns None if it can't be determined.

    This matters because Ollama defaults ``num_ctx`` to 2048 unless told
    otherwise — far smaller than ``max_tokens`` — which silently truncates long
    responses mid-stream.  Knowing the native window lets us size ``num_ctx`` and
    drive the same context-compaction accounting used for vLLM.

    Cached by model name alone: the context window is a property of the model,
    so two hosts serving the same model agree on it.
    """
    hit, cached = _cache_get(_OLLAMA_CONTEXT_CACHE, model)
    if hit:
        return cached
    try:
        resp = await client.show(model)
        # Same response, same free lookup: the thinking capability rides in
        # /api/show too, so record it rather than asking again later.
        _record_ollama_thinking_capability(model, resp)
        modelinfo = getattr(resp, "modelinfo", None) or {}
        for key, val in modelinfo.items():
            if key.endswith(".context_length") and val:
                return _cache_put(_OLLAMA_CONTEXT_CACHE, model, int(val))
    except Exception as e:
        logger.debug("Could not query context_length from Ollama: %s", e)
    return _cache_put(_OLLAMA_CONTEXT_CACHE, model, None)


def _record_ollama_thinking_capability(model: str, show_response) -> Optional[bool]:
    """Record whether ``/api/show`` says this model can think.

    Two shapes are read, because the field moved: recent servers list
    ``capabilities`` (``["completion", "tools", "thinking", ...]``), and a
    server that carries the newer ``thinking`` block (``{"values": [...]}``)
    may omit ``"thinking"`` from ``capabilities``.  An empty ``values`` list is
    the explicit "this model does not think" — the same thing the 400 says.
    Returns None when the response says nothing either way, and records
    nothing in that case so the next probe can still find out.
    """
    caps = getattr(show_response, "capabilities", None)
    # Only a real list of names is an answer.  Anything else — an older server
    # with no field, a shape this code does not know — is silence, and silence
    # must not be read as "cannot think": that would quietly turn thinking off
    # for every model on a server that words its answer differently.
    if isinstance(caps, (list, tuple)) and all(isinstance(c, str) for c in caps):
        supported = "thinking" in caps
        _OLLAMA_THINKING_CAPS[model] = supported
        return supported
    # The newer ``thinking`` block states the same thing more explicitly: the
    # levels the model accepts.  An empty list is the server saying it takes
    # none of them.
    block = getattr(show_response, "thinking", None)
    if isinstance(block, dict) and isinstance(block.get("values"), list):
        supported = bool(block["values"])
        _OLLAMA_THINKING_CAPS[model] = supported
        return supported
    return None


async def _get_ollama_thinking_capability(client, model: str) -> Optional[bool]:
    """Whether Ollama says this model supports thinking: True/False/None.

    Asked once per model per process, only when a turn actually wants to
    think.  None means the server did not say — an old server with no
    ``capabilities`` field — and the caller should send the switch and learn
    from the answer instead.
    """
    if model in _OLLAMA_THINKING_CAPS:
        return _OLLAMA_THINKING_CAPS[model]
    try:
        resp = await client.show(model)
    except Exception as e:
        logger.debug("Could not query capabilities from Ollama: %s", e)
        return None
    return _record_ollama_thinking_capability(model, resp)


def _ollama_model_matches(a: str, b: str) -> bool:
    """Whether two Ollama model names refer to the same model.

    Ollama normalises a bare name to ``name:latest``, so ``qwen3`` and
    ``qwen3:latest`` are one model and a strict comparison would miss it.
    """
    if a == b:
        return True
    return a.split(":")[0] == b.split(":")[0] and (
        "latest" in (a, b) or ":" not in a or ":" not in b
    )


async def _get_ollama_allocated_context(client, model: str) -> Optional[int]:
    """The context window Ollama actually allocated for a resident model.

    ``/api/ps`` reports ``context_length`` per loaded model: the window the
    server really gave it, which is not always the ``num_ctx`` it was asked
    for.  Ollama clamps a request to the model's trained window (and to what
    memory allows) and does not say so.  Measured on Ollama 0.34.4 with a
    262144-token model: asking for 1000000 allocates 262144, and the request
    comes back successful.

    Returns None when the model is not resident or the server does not report
    the field — an SDK or server too old to have it — and the caller then
    keeps the window it asked for.
    """
    try:
        running = await client.ps()
    except Exception as e:
        logger.debug("Could not query /api/ps from Ollama: %s", e)
        return None
    for entry in getattr(running, "models", None) or []:
        name = getattr(entry, "model", None) or getattr(entry, "name", None)
        if name and _ollama_model_matches(name, model):
            val = getattr(entry, "context_length", None)
            if val:
                return int(val)
    return None


def _ollama_error_types() -> tuple:
    """The exception types an Ollama call raises, for one ``except`` clause.

    ``ollama.ResponseError`` is a plain ``Exception`` subclass — it is not an
    ``OpenAIError`` — so an Ollama refusal reached only the catch-all handler
    in ``_ModelCaller.call_turn``, which re-sent the identical payload.  Caught
    by name, a refusal can change the next request instead.

    Returned as a tuple so the handler still works when the SDK is absent:
    ``except (ValueError,)`` never matches, and the generic handler below
    catches whatever the call raised.
    """
    if OllamaResponseError is None:
        return (ValueError,)
    return (OllamaResponseError,)


# Alternate Ollama keys, resolved once per process. Two or more accounts are
# legitimate — separate quotas on the same cloud endpoint — and a key that
# hits its rate limit or is refused should not cost the whole turn when
# another account's key would answer. Order is stable: primary first.
_OLLAMA_ALT_KEYS: list[str] | None = None
# Index of the key the current Ollama client is authenticated with, so the
# rotation advances rather than re-trying the same refused key.
_OLLAMA_KEY_INDEX: int = 0


def _ollama_keys() -> list[str]:
    """The Ollama keys available, primary first.

    Sources merge in order: the key the config/env resolved at startup (the
    web-search key, which model serving also reads via the legacy fallback),
    then any extra numbered keys (OLLAMA_API_KEY_2, ...). Duplicates removed;
    an empty list means only the fallback "EMPTY" key exists. The numbered
    extras are re-read on every call so a reseed cannot leave a stale seed
    in the list — only the seed itself is cached.
    """
    global _OLLAMA_ALT_KEYS
    if _OLLAMA_ALT_KEYS is None:
        primary = os.environ.get("OLLAMA_API_KEY", "").strip()
        keys = [primary] if primary else []
        n = 2
        while True:
            value = os.environ.get(f"OLLAMA_API_KEY_{n}", "").strip()
            if not value:
                break
            if value not in keys:
                keys.append(value)
            n += 1
        _OLLAMA_ALT_KEYS = keys
        return list(keys)
    # Cached: the caller seeded the primary. The env keys (shared and
    # numbered) follow as alternates, re-read so a changed environment is
    # honored; the seeded head stays verbatim at the front.
    head = [k for k in _OLLAMA_ALT_KEYS[:1] if k]
    env_keys = []
    primary = os.environ.get("OLLAMA_API_KEY", "").strip()
    if primary:
        env_keys.append(primary)
    n = 2
    while True:
        value = os.environ.get(f"OLLAMA_API_KEY_{n}", "").strip()
        if not value:
            break
        env_keys.append(value)
        n += 1
    merged = list(head)
    for k in env_keys:
        if k and k not in merged:
            merged.append(k)
    return merged


def reset_ollama_keys() -> None:
    """Forget the resolved key list (tests, and reconfiguration in-process)."""
    global _OLLAMA_ALT_KEYS, _OLLAMA_KEY_INDEX
    _OLLAMA_ALT_KEYS = None
    _OLLAMA_KEY_INDEX = 0


def _set_ollama_primary_key(api_key: str) -> None:
    """Seed the key list with the key the caller resolved for this run.

    The config/env path (an endpoint's own key, a --host-key) wins over the
    shared OLLAMA_API_KEY when they differ — it is the more specific choice —
    and the numbered extras follow it in rotation order. Reseeding replaces
    the previous seed rather than accumulating one: a run that resolves a
    different endpoint's key must not keep the last run's key first in line.
    """
    global _OLLAMA_ALT_KEYS, _OLLAMA_KEY_INDEX
    keys = [k for k in _ollama_keys() if k]  # forces resolution of the extras
    if api_key and api_key != "EMPTY":
        keys = [k for k in keys if k != api_key]
        keys.insert(0, api_key)
    _OLLAMA_ALT_KEYS = keys
    _OLLAMA_KEY_INDEX = 0
    return


def _rotate_ollama_key() -> bool:
    """Move to the next Ollama key, when one exists.

    Returns True when a different key is now current and the caller should
    rebuild its client; False means no alternative was available and the
    failure stands — the ordinary retry arithmetic takes it from there.
    The client itself is rebuilt by the caller via
    ``_ollama_client_for_current_key``, which keeps construction in one place.
    """
    global _OLLAMA_KEY_INDEX
    if _OLLAMA_KEY_INDEX + 1 >= len(_ollama_keys()):
        return False
    _OLLAMA_KEY_INDEX += 1
    return True


def _ollama_client_for_current_key(host: str, timeout, stream: bool, prompt_tokens: int = 0):
    """The Ollama client authenticated with the key at the rotation index.

    One place builds the client so rotation and the ordinary construction
    path can never disagree about which key is live.
    """
    keys = _ollama_keys()
    api_key = keys[_OLLAMA_KEY_INDEX] if _OLLAMA_KEY_INDEX < len(keys) else "EMPTY"
    return _create_ollama_client(host, api_key, timeout, stream, prompt_tokens=prompt_tokens)


def _ollama_think_unsupported(model: str) -> bool:
    """Whether this model is known not to take ``think``.

    Two sources, one question: the capabilities probe said so, or a request
    was refused over it.  The second is remembered with a TTL like every other
    rejection here — a model re-pulled with a thinking template gets a fresh
    hearing rather than staying silent until the process restarts.
    """
    if _OLLAMA_THINKING_CAPS.get(model) is False:
        return True
    expires = _NO_OLLAMA_THINK.get(model)
    if expires is None:
        return False
    if time.monotonic() >= expires:
        del _NO_OLLAMA_THINK[model]
        return False
    return True


def _remember_ollama_think_unsupported(model: str, error: Exception) -> bool:
    """Record an Ollama refusal of the thinking switch.  True if it was one.

    Ollama answers 400 with "``<model>`` does not support thinking"; some
    builds phrase it as "thinking is not supported by this model".  Both are
    parameter rejections, not transient failures, so the retry has to change
    the payload — dropping ``think`` — rather than repeat it.
    """
    text = str(error).lower()
    if "thinking" not in text:
        return False
    if "does not support" not in text and "not supported" not in text:
        return False
    _NO_OLLAMA_THINK[model] = time.monotonic() + _NO_TEMPLATE_KWARGS_TTL
    logger.info(
        "Ollama model %s does not support thinking (%s); retrying without the switch.",
        model,
        error,
    )
    return True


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


def _ollama_image(payload: str):
    """Wrap a base64 payload in the image type this client expects."""
    if _ollama_Image is not None:
        return _ollama_Image(value=payload)
    return payload


try:
    from ollama import Image as _ollama_Image
except ImportError:  # pragma: no cover - ollama optional at import time
    _ollama_Image = None


def _adapt_messages_for_ollama(messages: list) -> list:
    """Convert OpenAI-style messages to the shape Ollama's client accepts.

    Ollama's pydantic Message requires ``content`` to be a plain string and
    carries images in a separate ``images`` list of base64 payloads.  This
    harness builds OpenAI-style part lists in two places - image-bearing tool
    results and sub-agent instructions - and both crash the Ollama path with
    ``ValidationError: content - Input should be a valid string``.

    Also strips the literal ``[/]`` sequence from text content.  Ollama
    treats ``[/]`` as a stop token, so leaving it in the prompt causes the
    model to echo it and terminate the response early.  Only that exact
    sequence is removed: a general Rich-markup regex also matches code
    subscripts (``arr[i]``, ``row[i][j]``, ``GENERATORS[family]`` all fit
    Rich's tag grammar), and deleting them from tool output sent the model
    chasing corrupted code it could not reproduce.

    Returns a new list; the caller's history is left untouched.  A data-URL
    part (``data:<mime>;base64,<payload>``) is unwrapped to the bare base64
    the Ollama API expects; a bare base64 string passes through as-is.
    Images are wrapped in ``ollama.Image`` when the installed client provides
    it (newer clients type ``images`` as a sequence of Image models); older
    clients that take raw base64 strings get strings.
    """
    # Ollama's default stop tokens include "[/]"; strip just that sequence
    # so a prompt quoting it cannot end the stream early.  (The chat calls
    # below also pass stop: [] - this covers paths that do not.)
    _ollama_stop_token = re.compile(re.escape("[/]"))

    def _strip_rich_markup(text: str) -> str:
        """Remove the Ollama stop-token sequence, keeping everything else."""
        return _ollama_stop_token.sub("", text)

    adapted = []
    for msg in messages:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            # Strip Rich markup from string content
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                msg = {**msg, "content": _strip_rich_markup(msg["content"])}
            adapted.append(msg)
            continue
        text_parts, images = [], []
        for part in msg["content"]:
            if not isinstance(part, dict):
                text_parts.append(_strip_rich_markup(str(part)))
                continue
            if part.get("type") == "text":
                text_parts.append(_strip_rich_markup(part.get("text", "")))
            elif part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                payload = url.split("base64,", 1)[1] if "base64," in url else url
                if payload:
                    images.append(payload)
        new_msg = {**msg, "content": "\n".join(text_parts)}
        if images:
            new_msg["images"] = [_ollama_image(p) for p in images]
        adapted.append(new_msg)
    return adapted


# ── Human-in-the-loop approvals ──────────────────────────────────────────
#
# A tool that will not decide alone answers with a needs_approval payload
# instead of a result: the call did not run, and someone has to say yes. That
# exchange happens entirely between this module and the UI. The model asked
# for a command and gets back either the command's output or a refusal — it
# never sees the ticket, never learns it could ask again, and cannot approve
# anything on its own behalf.
#
# With no UI able to ask, the answer is no. Every deployment without a person
# attached — a cron run, an A2A server, a gateway bot — therefore behaves
# exactly as it did before approvals existed.

# How long the prompt may stand before silence is taken for a no. Deliberately
# shorter than the server's ticket lifetime (approvals.PENDING_TTL), so an
# answer given at the very end of this window still meets a ticket that exists.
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


# Replayed history: exchanges kept verbatim, and the size an older answer is
# cut down to.  A research answer runs well past a thousand tokens, and every
# prior one is re-sent on every turn of every later task — ten of them is a
# five-figure token bill paid before the model reads the current question.
# What an older exchange is actually for is the thread of the conversation:
# what was asked, and roughly what came back.  Its opening carries that; the
# body and the references list do not, and they are the bulk of it.
HISTORY_KEEP_FULL = 3
# 800 rather than 1200: the opening plus the first lines of the body carry
# the thread; the extra 400 chars were mid-answer prose.
HISTORY_DECAY_CHARS = 800


def _trim_history(
    session_history: list, keep_full: int = HISTORY_KEEP_FULL, head_chars: int = HISTORY_DECAY_CHARS
) -> list:
    """Replayed history with older answers cut to their opening.

    Questions are left whole — they are one line each, and they are what makes
    a follow-up intelligible.  Only answers are trimmed, and only those older
    than the last ``keep_full`` exchanges.
    """
    if len(session_history) <= keep_full:
        return session_history
    trimmed = []
    for entry in session_history[:-keep_full] if keep_full else session_history:
        response = entry.get("response") or ""
        if len(response) > head_chars:
            response = (
                response[:head_chars]
                + f"\n... [earlier answer, {len(response) - head_chars} chars trimmed] ..."
            )
        trimmed.append({**entry, "response": response})
    return trimmed + (session_history[-keep_full:] if keep_full else [])


def _build_messages(
    instruction: str,
    images_bytes: list[str],
    prompt_intro: str,
    session_history: list | None,
    system_rules: str = "",
    learned_context: str = "",
) -> list:
    """Assemble the initial message list for the API call.

    Includes the system message, session history, the current user instruction,
    and the empty tool sentinel when appropriate.

    ``system_rules`` is the half of the instruction that does not vary between
    requests (see ``split_instruction``).  It belongs in the system message and
    nowhere else: the system message is the only one that sits ahead of the
    session history, so it is the only place where the same bytes appear at the
    same offset on every request and a prefix-caching server can skip
    prefilling them.  Carried in the trailing user message instead — where it
    used to live — it shifted by a turn's worth of history each time and was
    re-prefilled on every request of every session.

    **Prefix-cache contract (do not break):** everything this function places
    before the session history — the system message, and the tool payload the
    caller sends alongside it — must be byte-identical across the turns of a
    run.  A prefix-caching server (vLLM ``--enable-prefix-caching``) skips
    prefilling exactly the shared prefix; reordering keys, reformatting a
    block, or letting any volatile content (timestamps, counts, live token
    numbers) drift into the static half invalidates the cache and re-pays the
    standing payload on every turn of every task.  `test_request_prefix_is_byte_stable`
    in test_chat.py holds this contract; S3's `cache_hit_pct` measures it live.

    ``learned_context`` is the recalled-episodes block (Loop A) and the
    playbook block (Loop B).  It is injected into the **volatile** half,
    immediately before the task, and never into the system message: the
    episodes are per-task, so putting them in the prefix would change the
    cached bytes on every task of every session and give back the whole
    benefit of the cache.  It is empty at autonomy levels 0 and 1, where a
    run must be byte-for-byte identical to one with no memory at all.
    """
    if images_bytes:
        system_content = (
            f"{prompt_intro} "
            "You are an expert vision-language assistant. Your task is to analyze images with high precision, "
            "reasoning step-by-step about visual elements and their spatial relationships (e.g., coordinates, "
            "relative positions like left/right/center). Always verify visual evidence before concluding. "
            "If a task requires external data, calculation, or specific actions beyond visual description, "
            "use the provided tools. Be concise, objective, and format your tool calls strictly according to schema."
        )
    else:
        system_content = prompt_intro
    if system_rules:
        system_content = f"{system_content}\n{system_rules}"
    messages: list[dict] = [{"role": "system", "content": system_content}]

    # Inject session history BEFORE the current instruction so the model
    # sees prior context first and treats the latest user message as the
    # one to respond to.
    if session_history:
        for entry in _trim_history(session_history):
            messages.append({"role": "user", "content": entry["task"]})
            messages.append({"role": "assistant", "content": entry["response"]})

    # The learned context rides immediately ahead of the task, in the
    # volatile half.  It is reference material: the model must read it
    # and not answer it, or a weak model replies about prior runs
    # instead of doing the task.
    if learned_context:
        instruction = learned_context + "\n" + "## Current task\n" + instruction

    # Current instruction goes last so the model responds to it
    if images_bytes:
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{images_bytes[0]}"},
                    },
                ],
            }
        )
    else:
        messages.append({"role": "user", "content": instruction})

    # Note: previously an empty tool sentinel message was appended here when
    # there was no session history or memories.  This violated the OpenAI API
    # spec (tool messages must follow an assistant message with tool_calls) and
    # caused some vLLM versions to reject the request outright.

    return messages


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


# Where a server puts the model's thinking.  vLLM 0.27 streams it as
# ``reasoning`` on the delta, older builds and other OpenAI-compatible hosts
# use ``reasoning_content``, and Ollama calls it ``thinking``.  Reading only
# one of the three loses the entire channel on a host that picked another: the
# UI shows a blank pause for as long as the model thinks, and the empty-content
# fallback in _extract_final_response has nothing left to fall back to.
_REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")


def _reasoning_text(obj) -> str:
    """The thinking text on a delta or message, whatever field it arrived in."""
    for field in _REASONING_FIELDS:
        value = getattr(obj, field, None)
        if isinstance(value, str) and value:
            return value
    return ""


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


_STEP_MAX_CHARS = 120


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

            # Tool calls arrive complete in the final chunk
            if chunk.message.tool_calls:
                # Ollama delivers tool calls whole in the final chunk, so the
                # fold happens here rather than per-delta -- same decision,
                # only later, because that is all the earlier this path knows.
                if chat_ui and not folded:
                    folded = True
                    chat_ui.stream_fold(_step_summary(full_content))
                tool_calls = chunk.message.tool_calls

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


def _unify_streaming_result(
    full_content: str,
    full_tool_calls: dict,
) -> tuple[str | None, list | None, dict]:
    """Convert accumulated streaming data into unified content/tool_calls/history variables."""
    if full_tool_calls:
        tool_call_objs = [
            types.SimpleNamespace(
                id=v["id"], function=types.SimpleNamespace(name=v["name"], arguments=v["arguments"])
            )
            for v in full_tool_calls.values()
        ]
        message_for_history = {
            "role": "assistant",
            "content": _prose_alongside_tool_calls(full_content) or None,
            "tool_calls": [
                {
                    "id": v["id"],
                    "type": "function",
                    "function": {"name": v["name"], "arguments": v["arguments"]},
                }
                for v in full_tool_calls.values()
            ],
        }
        return None, tool_call_objs, message_for_history
    return full_content, None, {"role": "assistant", "content": full_content}


# Evidence a reply is mid-task rather than announcing work: the reconstruction
# openers after a compaction ("Let me reconstruct where I was") are planning
# prefixes, but the body that follows them quotes probe output and arithmetic
# already done.  Any of these phrases in the lead window marks the reply as a
# state rebuild, and _is_planning_response declines to fire on it.
_RECONSTRUCTION_PHRASES = (
    "findings from the probe",
    "the probe showed",
    "the probe output",
    "full render tail",
    "pre tail",
    "i was mid-analysis",
    "i was analyzing",
    "i was working on",
    "i was in the middle of",
    "let me reconstruct",
    "where i stopped",
    "where i left off",
    "reconstruct what i know",
    "reconstruct exactly where",
    "reconstruct the state",
    "rebuild the state",
    "recap of the situation",
    "the situation:",
    "working directory:",
    "the task: continue",
    "next step (item",
    "blocked on the",
)

_PLANNING_PREFIXES = (
    "let me ",
    "let's ",
    "lets ",
    "i will ",
    "i'll ",
    "i'm going to ",
    "i am going to ",
    "i need to ",
    "i should ",
    "the user wants me to ",
)

# Connectives a model parks in front of the plan: "Now let me ...", "Next, I'll
# ...", "Alright, let's ...".  They carry nothing, but they used to defeat the
# match — the prefix list spelled out "now i'll" and "next i will" and missed
# "now let me", which is the single most common way a mid-task step opens.  A
# response that opened that way fell through to the final-answer return and
# ended the session on a sentence announcing work that never ran.  Strip the
# connectives instead of enumerating every prefix crossed with every lead-in.
_PLANNING_LEADINS = (
    "now",
    "next",
    "then",
    "first",
    "finally",
    "so",
    "ok",
    "okay",
    "alright",
    "good",
    "great",
    "perfect",
)

# A plan announcement is forward-looking from the outset.  Once this much prose
# has gone by, a "let me ..." sentence is a follow-up step appended to an answer
# that has already been given, and the answer is the part that matters.
_PLANNING_LEAD_MAX_CHARS = 200

# A reply ending on a colon is introducing work it never did — "Now let me update
# the smoke test:" with nothing after it.  This is the wording-independent half
# of the test: it catches openers no prefix list anticipated.  Bounded by length
# because a long answer that happens to close on a colon (a heading before a
# table the model then failed to emit) is still mostly answer, and discarding it
# costs more than the missed continuation.
_PLANNING_COLON_MAX_CHARS = 400


def _strip_planning_leadin(text: str) -> str:
    """Drop leading connectives so the planning phrase lands at position 0."""
    for _ in range(3):  # "Ok, so now let me ..." — a few stack, never many
        for w in _PLANNING_LEADINS:
            for sep in (", ", " "):
                if text.startswith(w + sep):
                    text = text[len(w) + len(sep) :].lstrip()
                    break
            else:
                continue
            break
        else:
            return text
    return text


def _is_planning_response(content: str) -> bool:
    """Return True if the response looks like a plan announcement rather than a final answer.

    Detects patterns like "Let me create X and then push it" where the model
    states its intent in future tense but stops before executing tool calls.
    Only returns True when tools are available (caller's responsibility).

    A trailing planning sentence does not make the whole response a plan.  Models
    routinely answer at length and then close with "Let me verify that link" ahead
    of one last tool call; treating that as a plan would discard the answer, so the
    planning phrase only counts while it is still near the start of the text.
    """
    if not content:
        return False
    # Strip thinking blocks
    text = content.split("</think>")[-1].strip() if "</think>" in content else content.strip()
    lower = text.lower()
    # A reconstruction opener is not a plan announcement.  After a context
    # compaction the harness itself asks the model to rebuild its state, and
    # every such reply opens with "Let me reconstruct ..." or "I need to
    # continue ..." -- planning prefixes, every one.  What separates the two
    # is what follows: a plan announces work and stops; a reconstruction
    # names work already done.  The pending-work phrases are that evidence,
    # and a reply holding any of them is mid-task by definition.
    if any(p in lower for p in _RECONSTRUCTION_PHRASES):
        return False

    # Every sentence or line start inside the lead window is a candidate opener,
    # each checked with its connectives stripped.  Matching on sentence starts
    # rather than on ". <prefix>" substrings is what lets "Good — X exists. Now
    # let me update the test." register: the plan is the second sentence and the
    # connective sits between the separator and the phrase.
    starts = [0]
    for sep in (". ", "\n"):
        idx = lower.find(sep)
        while idx != -1 and idx <= _PLANNING_LEAD_MAX_CHARS:
            starts.append(idx + len(sep))
            idx = lower.find(sep, idx + 1)
    for start in starts:
        head = _strip_planning_leadin(lower[start:].lstrip())
        if any(head.startswith(p) for p in _PLANNING_PREFIXES):
            return True

    if lower.endswith(":") and len(text) <= _PLANNING_COLON_MAX_CHARS:
        return True
    return False


# Filler a model emits when it treats a continuation prompt as an announcement to
# accept rather than work to resume.  Matched only against short replies, so an
# answer that happens to open with "Understood" still reaches the user intact.
_ACK_PHRASES = (
    "ready for the next message",
    "ready for your next",
    "awaiting further instructions",
    "awaiting your next",
    "context window management acknowledged",
    "acknowledged. ready",
    "understood. continuing",
    "understood, continuing",
    "continuing based on the context summary",
    # Mechanics reported as if they were the answer.  After a long tool run a
    # model sometimes signs off on the plumbing — "Done. Tool called
    # successfully." — which says the call returned, not what it found.  The
    # user asked about the task, never about the tool, so this is filler
    # however the run went.  Anchored on "tool" on purpose: a bare "Task
    # completed successfully" is a real answer for a task that was an action.
    "tool called successfully",
    "tool call succeeded",
    "tool call was successful",
    "tool call completed successfully",
    "tool executed successfully",
    "tool ran successfully",
    "called the tool successfully",
    "tools called successfully",
)
_ACK_MAX_CHARS = 200


def _is_acknowledgment_response(content: str) -> bool:
    """Return True if the response is content-free filler rather than an answer.

    A compaction or continuation prompt asks the model to resume work.  Weaker
    models sometimes reply "Understood. Ready for the next message." and stop,
    which the caller would otherwise hand back as the final answer — ending a
    long task on a non-answer.  Only short replies qualify: real work that opens
    with an acknowledgment goes on to say something.
    """
    if not content:
        return False
    text = content.split("</think>")[-1].strip() if "</think>" in content else content.strip()
    if not text or len(text) > _ACK_MAX_CHARS:
        return False
    lower = text.lower()
    return any(p in lower for p in _ACK_PHRASES)


# ── content-free replies, detected structurally ────────────────────────────
#
# _ACK_PHRASES and _META_PHRASES catch filler by recognising its exact wording,
# which means each new phrasing of the same failure needs its own entry — and
# the failure has unlimited phrasings.  "Working directory confirmed: <uuid>"
# matched nothing; neither did "Ready.", nor "Ready. What would you like me to
# do?", nor "The user asked me to call a tool" (the list had "you want me to
# call a tool", one pronoun away).
#
# The test below is about content rather than wording: strip everything the
# prompt itself supplied — the working directory, the date, the session uuid,
# stock status words, stock hand-backs, claims that the plumbing worked — and
# see whether anything is left.  A reply that says nothing the prompt did not
# already say is filler however it is phrased.
#
# Deliberately conservative: a single surviving content word is enough to keep
# a reply.  "Done — 3 files updated." keeps "3", "files", "updated" and lives;
# "Working directory confirmed: 9f1fd947-..." keeps nothing and does not.

# Session metadata the prompt states and a stuck model reads back.
_METADATA_PHRASES = (
    "working directory",
    "today's date",
    "todays date",
    "current date",
    "agent local filesystem",
    "local filesystem",
    "sandbox filesystem",
    "staging area for file transfers",
    "file operations policy",
    "context compacted",
    "original instruction",
    "summary of prior work",
    "reference only",
)

# Stock openers that report on the exchange instead of contributing to it.
#
# "done" is deliberately absent.  It reports the work rather than the exchange —
# the same distinction that keeps "Task completed successfully." an answer — and
# a run that finished may legitimately sign off with nothing more than "All
# done!".  Dropping a reply on the strength of that word alone would end such a
# run on silence, which is worse than the filler this catches.
_STATUS_WORDS = frozenset(
    (
        "ready",
        "ok",
        "okay",
        "understood",
        "acknowledged",
        "confirmed",
        "confirm",
        "noted",
        "sure",
        "certainly",
        "affirmative",
        "yes",
        "yep",
    )
)

# Stock closings that hand the turn back without saying anything.
_HANDBACK_PHRASES = (
    "what would you like me to do",
    "what would you like to do",
    "what would you like next",
    "what would you like me to",
    "how can i help",
    "how may i help",
    "anything else",
    "let me know",
    "please specify",
    "could you specify",
    "please provide",
    "awaiting",
    "standing by",
    "next instruction",
    "next message",
    "waiting for",
    "ready when you are",
)

# Claims that the plumbing worked.  Stripped rather than matched outright, so a
# reply that reports success *and* says what came of it keeps its content:
# "The command ran successfully and printed 42" loses the clause but keeps "42".
_MECHANICS_RE = re.compile(
    r"\b(?:the\s+|all\s+)?(?:tool(?:\s+call)?s?|command|script|code|call)\b"
    r"[^.;\n]{0,40}"
    r"\b(?:succeeded|successful|successfully|completed|complete|executed|"
    r"ran|run|finished|printed|returned|errors?)\b",
    re.I,
)
# The tail of a mechanics claim, which routinely falls outside the window above:
# "...was printed with no errors".  Its own pattern so the claim is stripped
# whole rather than leaving "errors" behind as if it were a finding.
_NO_ERRORS_RE = re.compile(
    r"\b(?:with\s+)?no\s+errors?\b|\bwithout\s+(?:any\s+)?errors?\b"
    r"|\berror[\s-]free\b",
    re.I,
)

# A session uuid and an absolute path are the two shapes of prompt metadata no
# static phrase list can hold: both are minted per session.
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_ABS_PATH_RE = re.compile(r"(?:/[\w.\-]+){2,}/?")

# Words carrying no information wherever they appear.
_FILLER_WORDS = frozenset(
    (
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "so",
        "then",
        "now",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "am",
        "i",
        "you",
        "it",
        "its",
        "my",
        "your",
        "me",
        "we",
        "us",
        "this",
        "that",
        "these",
        "those",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "as",
        "by",
        "have",
        "has",
        "had",
        "do",
        "did",
        "does",
        "will",
        "would",
        "should",
        "can",
        "could",
        "no",
        "not",
        "any",
        "all",
        "up",
        "out",
        "if",
        "there",
        "here",
        "what",
        "which",
        "who",
        "how",
        "user",
        "assistant",
        "task",
        "next",
        "further",
        "instructions",
        "instruction",
        "message",
        "please",
        "thanks",
        "thank",
    )
)

# Long enough for a short paragraph of filler, short enough that real work runs
# past it.  Matches _META_MAX_CHARS in spirit: length is what separates a filler
# reply from an answer that merely opens with filler.
_CONTENT_FREE_MAX_CHARS = 400


def _content_residue(text: str, data_path: str | None = None) -> list[str]:
    """Words left in ``text`` once everything the prompt supplied is removed."""
    lower = text.lower()
    # The session's own directory first: its basename is a uuid the model quotes
    # verbatim, and stripping the path before the generic patterns keeps a real
    # path in an answer ("the bug is in /etc/hosts") from being mistaken for it.
    if data_path:
        for token in (str(data_path).lower(), Path(str(data_path)).name.lower()):
            if token:
                lower = lower.replace(token, " ")
    lower = _UUID_RE.sub(" ", lower)
    lower = _ABS_PATH_RE.sub(" ", lower)
    lower = _MECHANICS_RE.sub(" ", lower)
    lower = _NO_ERRORS_RE.sub(" ", lower)
    for phrase in _METADATA_PHRASES + _HANDBACK_PHRASES:
        lower = lower.replace(phrase, " ")
    return [
        w
        for w in re.findall(r"[a-z0-9]+", lower)
        if w not in _FILLER_WORDS and w not in _STATUS_WORDS
    ]


def _is_content_free_response(content: str, data_path: str | None = None) -> bool:
    """Return True if the reply adds nothing the prompt did not already contain.

    The wording-independent counterpart to ``_is_acknowledgment_response`` and
    ``_is_meta_commentary_response``: those two name the filler they know, this
    one recognises filler by the absence of anything else.

    Meaningful only about a reply to a synthetic prompt — see
    ``_is_answering_a_nudge``.  "All done!" is filler as an answer to "resume the
    task" and a fair sign-off after a run that did the work, and nothing in the
    text tells the two apart; what tells them apart is the question.
    """
    if not content:
        return False
    text = content.split("</think>")[-1].strip() if "</think>" in content else content.strip()
    if not text or len(text) > _CONTENT_FREE_MAX_CHARS:
        return False
    return not _content_residue(text, data_path)


def _is_answering_a_nudge(messages: list) -> bool:
    """True if the most recent user turn is one the harness wrote, not the user.

    The continuation prompts and the compacted prompt all say the same thing —
    resume the task — so a content-free reply to one of them is a refusal to
    resume.  After a genuine user turn the same reply may be a real answer, so
    the structural test is scoped to this case.

    A tool result is skipped over, and so is the assistant tool-call message
    that asked for it: the last *user* turn before them is still the prompt
    that set the model going, so a reply that follows a tool call is still
    answering a harness turn when that prompt was one of these.  This is what
    lets the declined-nudge recovery fire after a tool call as well as before
    one — the model answered the nudge by calling a tool, the tool answered,
    and the model then said the task is unfinished anyway.
    """
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") in ("tool", "assistant"):
            continue
        if msg.get("role") != "user":
            break
        content = msg.get("content")
        if not isinstance(content, str):
            return False
        return (
            content
            in (
                _ACK_CONTINUATION_PROMPT,
                _FINAL_CONTINUATION_PROMPT,
                _REPEAT_RECOVERY_PROMPT,
                _NO_THINK_RETRY_PROMPT,
                _NO_THINK_ACT_PROMPT,
                _CONTINUATION_AFTER_NUDGE_PROMPT,
            )
            or content.startswith("[CONTEXT COMPACTED]")
            or "Use this exact JSON format:" in content
        )
    return False


# Shell tools make a poor example for a stuck model: `bash` is the one call it
# can satisfy without doing anything ("echo ok"), which passes the format check,
# resets the continuation counter, and advances the task not at all.  Lead with
# them only when the task itself reads like shell work.
_SHELL_TOOLS = ("bash", "shell", "run_command")
_FILE_TOOLS = ("write_file", "create_file", "read_file", "list_files")
_SHELL_TASK_HINTS = (
    "bash",
    "shell",
    "terminal",
    "command",
    "run ",
    "execute",
    "script",
    "install",
    "compile",
    "build",
    "git ",
    "npm",
    "pip ",
    "docker",
    "make ",
)


# A reply that discusses the instructions instead of following them.  Weaker
# models answer a continuation prompt by narrating it back — "I understand you
# want me to call a tool without any text" — which is neither a plan nor an
# acknowledgment, so without this it falls through every guard and is handed to
# the user as the final answer.
_META_PHRASES = (
    "i understand you want me to",
    "i understand that you want me to",
    "you want me to call a tool",
    "you may be testing",
    "testing my ability",
    "let me know what specific",
    "let me know what command",
    "i'll call it immediately",
    "i will call it immediately",
    "without any additional text",
    "without any extra text",
)
# Looser than _ACK_MAX_CHARS: this filler runs to a short paragraph, but real
# work still runs longer than one.
_META_MAX_CHARS = 700


def _is_meta_commentary_response(content: str) -> bool:
    """Return True if the reply is about the prompt rather than about the task.

    Only short replies qualify, on the same reasoning as
    ``_is_acknowledgment_response``: an answer that mentions the instructions in
    passing goes on to say something, and length is what separates the two.
    """
    if not content:
        return False
    text = content.split("</think>")[-1].strip() if "</think>" in content else content.strip()
    if not text or len(text) > _META_MAX_CHARS:
        return False
    lower = text.lower()
    return any(p in lower for p in _META_PHRASES)


def _build_tool_example(tool_registry, task: str = "") -> str:
    """Return a filled-in JSON tool-call example using the first available tool's schema.

    Prefers common action tools (write_file, create_file, bash) so the example
    contains real argument names rather than an empty ``{}``.  Shell tools lead
    only for shell-shaped tasks (see ``_SHELL_TASK_HINTS``); otherwise they trail
    the file tools but stay in the list, so a registry holding nothing else still
    produces a usable example.
    """
    lower_task = (task or "").lower()
    if any(hint in lower_task for hint in _SHELL_TASK_HINTS):
        preferred = _SHELL_TOOLS + _FILE_TOOLS
    else:
        preferred = _FILE_TOOLS + _SHELL_TOOLS
    tool_names = sorted(tool_registry.tools) if tool_registry else []
    # Pick preferred first, otherwise fall back to first alphabetically
    chosen = (
        next((t for t in preferred if t in tool_registry.tools), None) if tool_registry else None
    )
    if not chosen:
        chosen = tool_names[0] if tool_names else "bash"

    # Try to pull argument names from the schema
    sample_args: dict = {}
    try:
        items = tool_registry.get_tool_items()
        for item in items:
            fn = item.get("function", {}) if isinstance(item, dict) else {}
            if fn.get("name") == chosen:
                props = fn.get("parameters", {}).get("properties", {})
                for param_name, param_schema in list(props.items())[:2]:
                    ptype = param_schema.get("type", "string")
                    sample_args[param_name] = "<string>" if ptype == "string" else f"<{ptype}>"
                break
    except Exception:
        pass

    # Fall back to a sensible shape for well-known tools
    if not sample_args:
        _defaults = {
            "bash": {"command": "<shell command>"},
            "shell": {"command": "<shell command>"},
            "run_command": {"command": "<shell command>"},
            "write_file": {"path": "<file path>", "content": "<file content>"},
            "create_file": {"path": "<file path>", "content": "<file content>"},
            "read_file": {"path": "<file path>"},
        }
        sample_args = _defaults.get(chosen, {"input": "<value>"})

    return json.dumps({"name": chosen, "arguments": sample_args})


# Commands that report nothing about the world and change nothing in it.  A model
# cornered by tool_choice=required reaches for one of these to satisfy the
# requirement: the call succeeds, the task stands still.
_NOOP_COMMANDS = ("echo", "printf", "true", ":")
# Shell metacharacters that make a command consequential no matter how it starts:
# `echo x > f.py` writes a file, `echo $(git rev-parse HEAD)` reads a repo.
_CONSEQUENTIAL_SHELL_CHARS = (">", "|", "&", ";", "$(", "`", "<")


def _is_noop_tool_call(name: str, arguments: dict) -> bool:
    """Return True if this call cannot advance the task.

    Only shell tools qualify.  Every other tool does something observable by
    definition — a read returns content, a write lands a file — so there is no
    no-op shape to recognise.  A shell call is a no-op only when its whole
    command is one of ``_NOOP_COMMANDS`` used plainly: any redirect, pipe,
    substitution, or chaining means it is doing real work.
    """
    if name not in _SHELL_TOOLS:
        return False
    command = ""
    for key in ("command", "cmd", "script"):
        value = arguments.get(key)
        if isinstance(value, str):
            command = value.strip()
            break
    if not command:
        # A shell tool called with no command at all is the emptiest call there is.
        return True
    if any(c in command for c in _CONSEQUENTIAL_SHELL_CHARS):
        return False
    first = command.split(maxsplit=1)[0]
    return first in _NOOP_COMMANDS


# The task restated in the continuation prompt is trimmed to this much: enough to
# name the work again, short enough not to re-inflate a context the model is
# already struggling in.
_CONTINUATION_TASK_MAX_CHARS = 300


def _build_planning_continuation_prompt(
    tool_registry, continuation_count: int, task: str = ""
) -> str:
    """Build a direct continuation prompt for models stuck in planning mode.

    Includes a concrete JSON tool-call example (with real argument shapes) so the
    raw-tool-call parser can catch it even on models that don't honour
    tool_choice=required (e.g. Ollama).

    The task is restated alongside the example because that is what keeps the
    reply on the work.  A bare format command ("Do not write any text") leaves a
    weak model nothing to act on but the instruction itself, which it answers
    instead of working: "I understand you want me to call a tool without any
    text."  Naming the task gives the next call something to be about.
    """
    tool_names = sorted(tool_registry.tools)[:6] if tool_registry else []
    example = _build_tool_example(tool_registry, task)
    tools_list = ", ".join(tool_names)
    task_text = " ".join((task or "").split())
    if len(task_text) > _CONTINUATION_TASK_MAX_CHARS:
        task_text = task_text[:_CONTINUATION_TASK_MAX_CHARS].rstrip() + "..."
    task_line = f"Task: {task_text}\n" if task_text else ""
    if continuation_count > 1:
        lead = (
            "Your entire reply must be one JSON object: the tool call that "
            "takes the next step on this task, and nothing else."
        )
    else:
        lead = (
            "Take the next step on this task now by calling a tool. Reply with the tool call only."
        )
    return (
        f"{task_line}{lead}\nUse this exact JSON format:\n{example}\nAvailable tools: {tools_list}"
    )


# Prompt used to resume a final answer that was cut off mid-stream — by the
# output token limit, or by a host that dropped the tail (see _looks_incomplete).
# It does not name a cause: the model is being asked to finish a sentence, and
# telling it why the sentence stopped invites a reply about the interruption.
_FINAL_CONTINUATION_PROMPT = (
    "Your previous reply was cut off mid-sentence. Continue from exactly where "
    "it stopped. Do not repeat anything you already wrote, do not restate the "
    "question, and do not add any preamble — just continue the text seamlessly."
)

# Prompt used to push past a content-free acknowledgment.
_ACK_CONTINUATION_PROMPT = (
    "Do not acknowledge or restate the status. Resume the task now: either call "
    "the next tool you need, or give the final answer if the task is already done."
)

# Prompt used to break a verbatim repetition loop inside a single turn — the
# model re-emitting a short span ("Go. OK. Writing.") that feeds itself back as
# context.  It names the failure because the model cannot see it: from inside
# the loop, each copy looks like the next thing to say.
_REPETITION_CONTINUATION_PROMPT = (
    "You are repeating the same text over and over. Stop. Do not repeat any of "
    "the text above. Say something new, or if the task is finished, give the "
    "final answer once and stop."
)

# Prompt handed to a model whose identical tool call just tripped the
# repeated-call guard.  The guard's own bail names the failure; this prompt is
# what turns it into a recovery instead of a dead end: it arrives as a user
# turn the model must answer, and it asks for a *different* action rather than
# a restated one.  The task is restated because a model that has just been
# told off tends to answer the telling-off instead of the work.
_REPEAT_RECOVERY_PROMPT = (
    "Your last tool call just repeated an earlier call exactly — same tool, "
    "same arguments — and returned the same result, so the run was stopped to "
    "break the loop. The task is not done. Change strategy now:\n"
    "- Use what the earlier results already gave you instead of calling the "
    "same tool again (read a trimmed result back with result_read or "
    "result_grep if you need the part that was cut).\n"
    "- Or take a genuinely different step: different arguments, a different "
    "tool, a smaller subtask, or run_code to combine what you have.\n"
    "- Or, if the task cannot be finished from here, say plainly what is "
    "blocking it and give the user the best answer you have.\n"
    "Do not call the same tool with the same arguments again."
)

# Prompt for the one retry given to a turn that reasoned and never answered.
# Paired with thinking switched off for that turn — the prompt asks and the
# switch enforces, because a model that just spent a whole budget thinking will
# do it again if the template still lets it.
_NO_THINK_RETRY_PROMPT = (
    "You have already done the thinking for this task. Write the final answer "
    "now, directly and in full. Do not reason further, do not restate the "
    "question, and do not call any more tools."
)

# The tools-aware counterpart, used when the run has tools of its own.  The
# answer-only prompt above forbids tool calls, which is right for a plain
# question and a trap for a task mid-flight: a model whose thinking ended on
# "next I edit the file" is told to answer without the tool it just planned,
# argues with the instruction instead of complying, and the run ends on that
# argument as if it were the answer.  This prompt leaves both doors open, so
# the honest move — act, or answer if the work is already done — is always
# available.  With no tools in the payload the "call a tool" half is vacuous
# and the plain retry is used instead.
_NO_THINK_ACT_PROMPT = (
    "You have already done the thinking for this task. Act now: call the next "
    "tool you need to finish the task, or write the final answer in full if "
    "the work is complete. Do not reason further and do not restate the "
    "question."
)

# Prompt handed to a model that answered a harness nudge by arguing that the
# task is not finished instead of answering.  The nudge asked for an answer;
# the reply named the work still missing.  That is a continue request wearing
# an answer's clothes — handing it back ends the task on the model's own
# statement that it is unfinished, so the tools it says it needs are handed
# back with it.
_CONTINUATION_AFTER_NUDGE_PROMPT = (
    "You replied that the task is not finished. Continue it now: call the "
    "next tool you need and keep working. Give the final answer only when "
    "the task is done."
)

# What a reply says when the work behind it is not finished.  Matched only
# against replies to harness nudges — a narrow window — and budgeted, so a
# false positive costs one extra turn, not the answer.  The bare "haven't"
# is deliberately absent: it reads on third parties in honest answers ("the
# maintainers haven't merged it") as often as on the task.  The first-person
# forms below are what a declined nudge actually says.
_PENDING_WORK_PHRASES = (
    # The model says it cannot act under the constraint the nudge named.
    "can't call",
    "cannot call",
    "can't run",
    "cannot run",
    "can't apply",
    "cannot apply",
    "can't edit",
    "cannot edit",
    "no more tools",
    "not allowed to call",
    "tool calls are no longer",
    "cannot make the changes",
    "can't make the changes",
    # The model says its own work is not done.
    "i haven't",
    "i have not",
    "we haven't",
    "we have not",
    "hasn't been",
    "has not been",
    "not been made",
    "not done",
    "not yet",
    "isn't complete",
    "not complete",
    "incomplete",
    "still need",
    "left to do",
    "yet to",
    "before i can",
)


def _signals_pending_work(text: str) -> bool:
    """True when a reply says the task behind it is unfinished.

    The detector for a declined nudge: the model was told to answer now and
    answered by explaining what it has not done yet.  Deliberately narrow —
    it runs only on replies to harness-written prompts, where the cost of a
    false positive is one budgeted continuation and the cost of a miss is a
    task that ends on the model's own "this is incomplete".
    """
    if not text:
        return False
    body = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
    if not body:
        return False
    lower = body.lower()
    return any(p in lower for p in _PENDING_WORK_PHRASES)


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think_blocks(text: str) -> str:
    """Remove thinking from an answer that carries it inline.

    Complete ``<think>…</think>`` pairs go first, wherever they sit — a model
    that pauses to think in the middle of an answer leaves one there, and
    splitting on the first closing tag would return the middle of the answer
    and drop everything after it.  What can remain after that is an orphan
    closing tag, from a server that stripped the opener but not the closer;
    there the answer is what follows the last one.
    """
    text = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text


def _ends_with_unclosed_think(text: str) -> bool:
    """True when ``text`` holds a think opener no closer ever shut.

    Paired blocks do not count -- _strip_think_blocks already removes
    those.  What is left is an opener the host never saw closed: the model
    was still thinking when the turn ended, or it was quoting a template
    and the host mistook the quoted opener for a real one (glm-5.3-flash
    explaining the Qwen3.5 template loses its tail this way).  Both are a
    turn that stopped mid-thought, whatever ``finish_reason`` said.
    """
    if not text:
        return False
    body = _THINK_BLOCK_RE.sub("", text)
    return "<think>" in body


def _extract_final_response(content: str | None, full_reasoning: str, full_content: str) -> str:
    """Clean up the final text response, stripping think tags and applying fallbacks."""
    last_response = content or ""
    if "</think>" in last_response:
        last_response = _strip_think_blocks(last_response)
    elif "<think>" in last_response:
        # An opener with no closer.  Two readings: the model was still
        # thinking when the turn ended (everything from the opener on is
        # reasoning), or it was *quoting* a template and the host treated
        # the quoted opener as a real one -- glm-5.3-flash:cloud explaining
        # the Qwen3.5 chat template loses its tail this way, done_reason
        # "stop" and all.  Either way the text after the opener is not the
        # answer: cut there.  The cut is what makes the turn read as
        # incomplete downstream (_looks_incomplete) and earn a resume;
        # leaving the opener in the answer would end the run on a sentence
        # that stops mid-quote with no evidence anything went wrong.
        last_response = last_response.rsplit("<think>", 1)[0]
    # Fallback: if the content was empty but the thinking field had the answer,
    # surface the reasoning so the user gets a non-empty reply.
    if not last_response or not last_response.strip():
        if full_reasoning and full_reasoning.strip():
            last_response = full_reasoning.strip()
        elif full_content and "<think>" in full_content and "</think>" in full_content:
            # Model put entire answer inside inline <think> tags
            think_body = full_content.split("<think>", 1)[1].split("</think>", 1)[0].strip()
            if think_body:
                last_response = think_body
    return last_response


def _is_reasoning_only(content: str | None, full_reasoning: str, full_content: str) -> bool:
    """True when a turn produced thinking and no answer at all.

    A thinking model that spends its whole output budget reasoning ends the
    turn with an empty ``content`` and a full reasoning field.  The fallback in
    _extract_final_response then hands that thinking back as the reply, which
    is right for a host that simply puts the answer in the other field — and
    wrong for a resume.  Thinking is not a partial answer: handed back as one,
    with a prompt asking the model to continue from where it stopped, it only
    makes the model think the same thoughts again, and every pass gets stitched
    on to the last until the user is reading the same paragraph four times.
    """
    answer = content or ""
    if "</think>" in answer:
        answer = _strip_think_blocks(answer)
    if answer.strip():
        return False  # the turn wrote real answer text; resume from that
    return bool(_extract_final_response(content, full_reasoning, full_content).strip())


# How much of a resumed turn to match against the answer so far when looking
# for the seam.  Long enough that a match is not a coincidence, short enough
# that the scan stays linear on an answer of any length.
_OVERLAP_PROBE = 120
# A resumed turn shorter than this is not treated as a repeat just because its
# text appears somewhere in the answer already: a resume that closes a bracket
# or finishes a word is a few characters long, and those few characters are
# bound to occur earlier in any long answer.
_MIN_REPEAT_CHARS = 40


def _overlap_len(prefix: str, partial: str) -> int:
    """How much of ``partial``'s opening the answer so far already ends with.

    The length of the longest suffix of ``prefix`` that ``partial`` repeats at
    its start — the seam to drop when stitching the two together.
    """
    probe = partial[:_OVERLAP_PROBE]
    if not probe:
        return 0
    # A seam longer than the probe: find where the probe sits in ``prefix`` and
    # check the rest from there.  Earliest match first — the earlier the seam
    # starts in ``prefix``, the more of ``prefix`` the resumed turn repeated.
    if len(partial) >= _OVERLAP_PROBE:
        idx = prefix.find(probe)
        while idx != -1:
            if partial.startswith(prefix[idx:]):
                return len(prefix) - idx
            idx = prefix.find(probe, idx + 1)
    # A seam shorter than the probe never matches the search above, since only
    # the head of the probe is in ``prefix`` at all.  Scan for it directly,
    # longest first, bounded by the probe so this stays cheap on long answers.
    for size in range(min(len(prefix), len(partial), _OVERLAP_PROBE), 0, -1):
        if prefix.endswith(partial[:size]):
            return size
    return 0


def _stitch_continuation(prefix: str, partial: str) -> str:
    """Join a resumed turn onto the answer so far, dropping what it repeats.

    ``_FINAL_CONTINUATION_PROMPT`` asks the model not to repeat itself, and a
    model that obeys can be concatenated as it stands.  One that does not —
    routinely a thinking model, which re-derives an answer rather than picking
    it up mid-sentence — hands back the same text again, and a run that
    concatenates blindly shows the user three copies of one paragraph.

    Returning ``prefix`` unchanged is also the signal that the resume achieved
    nothing, which is why the caller compares lengths rather than resuming on
    faith.
    """
    if not prefix:
        return partial
    if not partial.strip():
        return prefix
    # The seam comes first: a turn that repeats the last paragraph and then
    # carries on is the good case, and trimming the seam keeps what it added.
    trimmed = partial[_overlap_len(prefix, partial) :]
    if not trimmed.strip():
        return prefix  # the turn was the seam and nothing else
    if len(partial.strip()) >= _MIN_REPEAT_CHARS and partial.strip() in prefix:
        # Repeated text that is not at the seam: a turn that went back and
        # re-wrote a paragraph from the middle of the answer.
        return prefix
    return prefix + trimmed


# ── verbatim degeneration inside one turn ────────────────────────────────────
#
# The failure this catches is not the loop above: it is a single turn that
# re-emits the same short span until the output budget runs out — "Go. OK.
# Writing. Let me output." over and over.  Nothing in the loop keys on it,
# because every other guard counts turns or tool calls and this is neither.
#
# The span is contiguous and sits at the tail, which is what makes it cheap to
# find: only the end of the reply has to be scanned, and the period is bounded
# by the window.  A period is a candidate when it repeats enough times to be
# degenerate rather than emphatic — "very very very" is a period of 5 and is
# left alone, while a repeated sentence is not.
_MIN_REPEAT_UNIT = 4  # shortest period that can be a loop, in chars
_MIN_REPEAT_COPIES = 3  # copies of a long period that make it degenerate
_LONG_REPEAT_UNIT = 16  # a period this long needs only _MIN_REPEAT_COPIES
_SHORT_REPEAT_COPIES = 6  # a short period needs this many to be degenerate
_REPEAT_WINDOW = 600  # only this much of the tail is scanned


def _collapse_ws(text: str) -> str:
    """Whitespace-normalized view, for comparing spans that differ only in it."""
    return " ".join(text.split())


def _copies_required(period: int) -> int:
    """How many contiguous copies of ``period`` make a loop, not emphasis."""
    return _MIN_REPEAT_COPIES if period >= _LONG_REPEAT_UNIT else _SHORT_REPEAT_COPIES


def _repetition_span(text: str) -> tuple:
    """The repeated tail of ``text``, as ``(period, copies, start)``.

    ``(0, 0, 0)`` when there is no loop.  Whitespace is collapsed first, so a
    loop that varies its spacing still reads as one span.

    The period is found by periodicity, not by tiling from the end: ``p`` is a
    period of a suffix when ``tail[i] == tail[i - p]`` for every ``i`` past the
    start of that suffix.  Tiling from the end would fail on the very case this
    exists for — a loop cut off mid-copy by the output budget, whose last
    "unit" is a truncated fragment that matches nothing.  Periodicity does not
    care: a truncated final copy is still periodic.

    ``start`` is where the periodic suffix begins in the collapsed text, so the
    caller can keep everything before the loop and the first copy of it.
    """
    collapsed = _collapse_ws(text)
    if len(collapsed) < _MIN_REPEAT_UNIT * _MIN_REPEAT_COPIES:
        return (0, 0, 0)
    tail = collapsed[-_REPEAT_WINDOW:]
    n = len(tail)
    best = (0, 0, 0)
    # A period longer than half the tail cannot repeat even twice, so the
    # search stops there.  It must not stop at n // copies: the last copy is
    # usually the truncated one, and capping here is what would hide the loop.
    for period in range(_MIN_REPEAT_UNIT, n // 2 + 1):
        # The earliest a periodic suffix can start: one past the last position
        # where the period fails to hold.
        start = 0
        for i in range(period, n):
            if tail[i] != tail[i - period]:
                start = i - period + 1
        # A truncated final copy still counts when it is at least half a unit:
        # a loop cut off by the output budget is the case this exists for, and
        # its last copy is the one the budget cut.  A one-character tail is not
        # a copy of anything.
        span = n - start
        copies = span // period
        if span % period >= period // 2:
            copies += 1
        if copies >= _copies_required(period) and period * copies > best[0] * best[1]:
            best = (period, copies, start)
    return best


# ── one model call, with its retries ────────────────────────────────────────
#
# The retry loop and its provider branches used to sit inside chat()'s
# while-True body, 620 lines between the compaction decisions and the
# answer handling.  As a class the run-stable inputs (clients, sampling
# parameters, the tool payload) are the constructor signature, the per-turn
# ones (messages, state, whether this turn thinks) are the method's, and
# the handoff to the answer phase is the _TurnResult fields instead of a
# dozen bare locals.


@dataclasses.dataclass
class _TurnResult:
    """What one model call handed back, unified across the four provider paths.

    ``api_error`` set means every retry was spent and the turn failed; the
    caller ends the run.  ``model`` is
    returned because the NotFoundError handler may replace it with an
    auto-detected fallback mid-run.
    """

    content: Optional[str] = None
    full_reasoning: str = ""
    full_content: str = ""
    tool_calls: Optional[list] = None
    finish_reason: Optional[str] = None
    message_for_history: Optional[Any] = None
    completion_tokens: int = 0
    usage: Optional[Any] = None
    chat_completion: Optional[Any] = None
    model: str = ""
    api_error: Optional[str] = None


async def _build_ollama_request(
    *,
    model: str,
    messages: list,
    stream: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    num_ctx: int,
    api_max_tokens: int,
    presence_penalty: float,
    repetition_penalty: float,
    tools,
    state,
    turn_think: bool,
    ollama_client,
) -> dict:
    """Build the kwargs for ``ollama_client.chat`` for one turn.

    Extracted verbatim from ``_ModelCaller.call_turn``.  The ``think``
    switch is sent only when the model can take it: a non-thinking Ollama
    model refuses the whole request over ``think``, so a run that defaults
    thinking on would spend every turn on three identical 400s and then
    fail with no answer.  The probe is one /api/show per model per process
    (cached, so retries cost nothing), and a refusal is remembered too, so
    a server that does not publish capabilities still recovers after one
    wasted attempt.
    """
    ollama_kwargs = dict(
        model=model,
        messages=_adapt_messages_for_ollama(messages),
        stream=stream,
        options={
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "num_ctx": num_ctx,
            "num_predict": api_max_tokens,
            "presence_penalty": presence_penalty,
            "repeat_penalty": repetition_penalty,
            # Ollama's default stop tokens include "[/]",
            # which terminates the stream when the model
            # echoes Rich markup (e.g. "[/yellow]") in code.
            # Clearing them lets the model stop naturally
            # via EOS or num_predict.
            "stop": [],
        },
    )
    # Send the switch only when the model can take it.  A
    # non-thinking Ollama model refuses the whole request over
    # ``think``, so a run that defaults thinking on would spend
    # every turn on three identical 400s and then fail with no
    # answer.  The probe is one /api/show per model per process
    # (cached, so the retries below cost nothing), and a refusal
    # is remembered too — see the handler — so a server that
    # does not publish capabilities still recovers after one
    # wasted attempt.
    #
    # It is sent in the negative direction too.  Omitting
    # ``think`` does not mean "off" — it asks for the server's
    # default, and a server that reports ``thinking.default``
    # reasons anyway: measured against Ollama 0.34.4, a model
    # with default ``medium`` sent no ``think`` field spends
    # the whole output budget on reasoning and returns empty
    # ``content`` with ``done_reason: length``.  The
    # OpenAI-compatible path used to say ``enable_thinking:
    # false`` in chat_template_kwargs and got this right, so
    # the native path has to say ``think: false`` or it is a
    # regression against the path it replaces.
    await _get_ollama_thinking_capability(ollama_client, model)
    if not _ollama_think_unsupported(model):
        ollama_kwargs["think"] = bool(turn_think)
    if tools:
        ollama_kwargs["tools"] = tools
    # Force JSON output when the model keeps generating planning prose
    # instead of tool calls.  Ollama's format="json" ensures the response
    # is parseable by _parse_tool_call_from_content even though Ollama has
    # no tool_choice="required" equivalent.
    if state.force_tool_call and tools:
        ollama_kwargs["format"] = "json"
    return ollama_kwargs


def _build_responses_request(
    *,
    model: str,
    messages: list,
    api_max_tokens: int,
    responses_effort: str | None,
    tools,
    force_tool_call: bool,
) -> dict:
    """Build the kwargs for ``client.responses`` for one turn.

    Extracted verbatim from ``_ModelCaller.call_turn``.  The gpt-6 family
    is served by /v1/responses -- /v1/chat/completions refuses every
    reasoning_effort a tool-carrying request can name (see
    ``_is_openai_responses_model``).  The history stays in
    chat-completions shape and is converted per request.
    """
    _responses_kwargs: dict = dict(
        model=model,
        input=_openai_responses_input(messages),
        max_output_tokens=api_max_tokens,
        store=False,
    )
    if responses_effort:
        _responses_kwargs["reasoning"] = {"effort": responses_effort}
    if tools:
        _responses_kwargs["tools"] = _openai_responses_tools(tools)
        _responses_kwargs["tool_choice"] = "required" if force_tool_call else "auto"
    return _responses_kwargs


def _build_chat_completions_request(
    *,
    host: str,
    model: str,
    messages: list,
    stream: bool,
    api_max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    presence_penalty: float,
    repetition_penalty: float,
    openai_strip_sampling: bool,
    turn_think: bool,
) -> tuple[dict, dict | None]:
    """Build the kwargs for ``client.chat.completions.create`` for one turn.

    Extracted verbatim from ``_ModelCaller.call_turn``.  Two shapes:
    OpenAI rejects unknown body params, so it gets no vLLM extensions and
    no chat-template switch; vLLM takes both.  Returns
    ``(completion_kwargs, extra_body)`` -- ``extra_body`` is ``None`` on
    the OpenAI path, where it is already folded into the kwargs.
    """
    if _is_openai_host(host):
        # OpenAI rejects unknown body params: no vLLM extensions
        # here, and no chat-template thinking switch.  Output
        # budget goes out as max_completion_tokens — the spelling
        # every OpenAI chat model takes (max_tokens is deprecated
        # and reasoning models refuse it outright).
        completion_kwargs = dict(
            model=model,
            messages=messages,
            stream=stream,
            max_completion_tokens=api_max_tokens,
        )
        # Reasoning and function tools don't mix on
        # /v1/chat/completions — but only for models that
        # actually refuse the combination ("Function tools with
        # reasoning_effort are not supported").  Others reject
        # the parameter outright, or reject "none" specifically
        # ("does not support 'none' with this model", gpt-6
        # class: supported values low/medium/high/xhigh).  No
        # single value works everywhere, so nothing is sent
        # until the model itself asks for it: the tools+effort
        # 400 is retried with effort "none", and any other
        # reasoning_effort rejection drops the parameter for the
        # rest of the run (handler below).  The send itself
        # happens where tools are attached, further below, so
        # the flag and the tools list are read at the same
        # point.
        # Reasoning models (o-series, gpt-5) take only default
        # sampling; a rejection names the parameter and the
        # handler below drops these for the rest of the run.
        if not openai_strip_sampling:
            completion_kwargs["temperature"] = temperature
            completion_kwargs["top_p"] = top_p
            if presence_penalty:
                completion_kwargs["presence_penalty"] = presence_penalty
        return completion_kwargs, None

    _extra_body = {
        "top_k": top_k,  # vLLM extension, important for Qwen3
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "repetition_penalty": repetition_penalty,
    }
    if turn_think and not _template_kwargs_unsupported(host):
        _chat_template_kwargs: dict = {"enable_thinking": True}
        # preserve_thinking is only supported on Qwen3.6+
        _model_lower = model.lower()
        _qwen3_ver = next(
            (
                float(p.removeprefix("qwen"))
                for p in _model_lower.replace("/", "-").split("-")
                if p.startswith("qwen") and p[4:].replace(".", "", 1).isdigit()
            ),
            None,
        )
        if _qwen3_ver is not None and _qwen3_ver >= 3.6:
            _chat_template_kwargs["preserve_thinking"] = True
        _extra_body["chat_template_kwargs"] = _chat_template_kwargs
    elif not turn_think and not _template_kwargs_unsupported(host):
        # Thinking off has to be *said*, not left unsaid.  The
        # Qwen3 family's chat template reads a missing
        # ``enable_thinking`` as thinking on, so omitting the
        # switch made both ``think: false`` and
        # ``think_tool_turns: false`` no-ops against vLLM: the
        # model reasoned on every turn anyway, the reasoning
        # arrived on ``reasoning_content`` where the answer
        # should have been, and a final turn that thought to
        # the end of its budget returned no answer at all.
        _extra_body["chat_template_kwargs"] = {"enable_thinking": False}
    completion_kwargs = dict(
        model=model,
        messages=messages,
        stream=stream,
        temperature=temperature,
        top_p=top_p,
        max_tokens=api_max_tokens,
        extra_body=_extra_body,
    )
    return completion_kwargs, _extra_body


class _ModelCaller:
    """One turn's model call: kwargs build, send, retry, response unify.

    Holds what does not change across a run — the resolved clients, the
    sampling parameters, the tool payload — and exposes ``call_turn`` for
    what does.  The retry loop's memory (a model that refused sampling, an
    effort that was refused) lives for exactly one call_turn invocation,
    which is what the per-turn re-initialization inside the old loop body
    did too.
    """

    def __init__(
        self,
        *,
        host: str,
        model: str,
        is_ollama: bool,
        num_ctx,
        client,
        ollama_client,
        tools: list,
        stream: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        repetition_penalty: float,
        max_tokens: int,
        max_context_tokens: Optional[int],
        max_api_retries: int,
        chat_ui,
        verbose: bool,
        metrics,
        timeout=None,
    ):
        self.host = host
        self.model = model
        self.is_ollama = is_ollama
        self.num_ctx = num_ctx
        self.client = client
        self.ollama_client = ollama_client
        self.tools = tools
        self.stream = stream
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens
        self.max_context_tokens = max_context_tokens
        self.max_api_retries = max_api_retries
        self.chat_ui = chat_ui
        self.verbose = verbose
        self.metrics = metrics
        # Rotation needs the run's timeout/stream and a first-read estimate;
        # the estimate is recomputed per turn from the live message payload.
        self.timeout = timeout

    async def call_turn(
        self, messages: list, state: RunState, turn_think: bool
    ) -> Optional[_TurnResult]:
        """Send one request, retrying transient failures.

        Returns a ``_TurnResult`` with ``api_error`` set when the retries ran
        out, and otherwise the unified response.  ``messages`` is mutated in place by
        the timeout handler (oldest tool results decayed); ``state`` is
        mutated as the loop always did.
        """
        model = self.model

        # Run-stable inputs, aliased once so the body reads exactly as it did
        # as a closure inside chat().
        _turn_think = turn_think
        # Streaming state, initialized here as the old while-body preamble did.
        _full_content = ""
        _full_reasoning = ""
        _finish_reason: str | None = None
        _completion_tokens = 0  # set from usage where the provider reports it
        chat_ui = self.chat_ui
        verbose = self.verbose
        is_ollama = self.is_ollama
        num_ctx = self.num_ctx
        client = self.client
        ollama_client = self.ollama_client
        tools = self.tools
        temperature = self.temperature
        top_p = self.top_p
        top_k = self.top_k
        min_p = self.min_p
        presence_penalty = self.presence_penalty
        repetition_penalty = self.repetition_penalty
        max_tokens = self.max_tokens
        max_context_tokens = self.max_context_tokens
        max_api_retries = self.max_api_retries
        stream = self.stream
        host = self.host
        _m = self.metrics

        # Retry loop for transient API errors — preserves accumulated messages/tool history
        api_error = None
        # Reasoning-model sampling rejection, remembered for the rest of the
        # run: once OpenAI refuses temperature/top_p the same refusal would
        # repeat every turn (see the OpenAI branch above).
        _openai_strip_sampling = False
        # Same memory for a model that does not take reasoning_effort at all
        # (a non-reasoning model): the branch stops sending it.
        _openai_strip_reasoning = False
        # Set when a reasoning model refuses function tools under its
        # default effort: the retry goes out with reasoning_effort "none",
        # the only value that keeps tools reachable on this endpoint.
        _openai_effort_400 = False
        # The chat-completions response object, when that is the path taken.
        # The Responses and Ollama paths never assign it; the converged
        # end_api call below must not read it on those paths.
        chat_completion = None
        # The Responses path's usage object, same bargain in the other
        # direction: None until that path assigns it.
        _usage = None
        # The Responses path's effort, run-scoped like the flags above: a
        # model that refuses an effort is retried one step down, then never
        # asked above what it takes.  None means the parameter is omitted.
        _responses_effort = _openai_responses_reasoning_effort(_turn_think)
        # Timeout retries are capped separately from MAX_API_RETRIES: a
        # timeout is a prompt-size/server-load signal, and retrying the same
        # oversized prompt three times converts one slow prefill into
        # minutes of stalling before the turn fails anyway.
        _MAX_TIMEOUT_RETRIES = 1
        _timeout_retries = 0
        for api_attempt in range(1, max_api_retries + 1):
            api_error = None
            # Internal bookkeeping keys never ride in a request.  Popped per
            # attempt (cheap) rather than once before the loop: the timeout
            # handler below mutates ``messages`` between attempts, and the
            # marker must not survive into any payload regardless of path.
            _strip_internal_keys(messages)
            try:
                _m.start_api()

                # Cap output tokens so that prompt + output never approaches the context limit.
                # Never expand beyond the configured max_tokens — only shrink when the
                # remaining context window is tighter than max_tokens.
                _api_max_tokens = state.active_max_tokens
                if max_context_tokens:
                    _prompt_est = state.last_prompt_tokens if state.last_prompt_tokens > 0 else 0
                    # Use MAX_TOOL_RESPONSE // 2 because code/JSON can be ~1.5 chars/token,
                    # so the same char limit costs more tokens than a /3 estimate implies.
                    _growth_buffer = max(MAX_TOOL_RESPONSE // 2, 1024)
                    _available = max(max_context_tokens - _prompt_est - _growth_buffer, 64)
                    _api_max_tokens = min(_api_max_tokens, _available)

                if is_ollama:
                    ollama_kwargs = await _build_ollama_request(
                        model=model,
                        messages=messages,
                        stream=stream,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        num_ctx=num_ctx,
                        api_max_tokens=_api_max_tokens,
                        presence_penalty=presence_penalty,
                        repetition_penalty=repetition_penalty,
                        tools=tools,
                        state=state,
                        turn_think=_turn_think,
                        ollama_client=ollama_client,
                    )
                    chat_completion = await ollama_client.chat(**ollama_kwargs)
                elif _is_openai_host(host) and _is_openai_responses_model(model):
                    # The gpt-6 family is served by /v1/responses —
                    # /v1/chat/completions refuses every reasoning_effort a
                    # tool-carrying request can name (see
                    # _is_openai_responses_model).  The history stays in
                    # chat-completions shape and is converted per request;
                    # the reply is flattened back into the same variables
                    # the chat-completions paths fill, so the rest of the
                    # loop reads one shape.
                    _responses_kwargs: dict = _build_responses_request(
                        model=model,
                        messages=messages,
                        api_max_tokens=_api_max_tokens,
                        responses_effort=_responses_effort,
                        tools=tools,
                        force_tool_call=state.force_tool_call,
                    )
                    if stream:
                        _responses_stream = client.responses.stream(**_responses_kwargs)
                        _stream_entered = False
                        try:
                            # The SDK's stream() returns a manager whose
                            # __aenter__ yields the event iterator itself —
                            # the manager is not the iterator, so enter it
                            # and hand the iterator to the processor.
                            _responses_events_iter = await _responses_stream.__aenter__()
                            _stream_entered = True
                            (
                                _full_content,
                                _full_reasoning,
                                _full_tool_calls,
                                _ui_was_streaming,
                                _stream_usage,
                                _finish_reason,
                            ) = await _process_responses_streaming_response(
                                _responses_events_iter,
                                chat_ui,
                                on_first_token=_m.first_token,
                            )
                        finally:
                            if _stream_entered:
                                await _responses_stream.__aexit__(None, None, None)
                        if _stream_usage is not None:
                            state.last_prompt_tokens = _stream_usage.prompt_tokens
                            _completion_tokens = _stream_usage.completion_tokens
                            if max_context_tokens and chat_ui:
                                chat_ui.set_context_usage(
                                    state.last_prompt_tokens / max_context_tokens * 100,
                                    max_context_tokens,
                                )
                        _m.end_api(
                            state.last_prompt_tokens,
                            _completion_tokens,
                            _finish_reason,
                            cached_tokens=_cached_tokens_of(_stream_usage),
                        )
                        if (
                            not _full_tool_calls
                            and _ui_was_streaming
                            and chat_ui
                            and _looks_like_raw_tool_call(_full_content)
                        ):
                            chat_ui.stream_fold(_step_summary(_full_content))
                        if _ui_was_streaming and chat_ui:
                            chat_ui.stream_end()
                        if _finish_reason == "length":
                            _log_to_ui_or_verbose(
                                "Model response truncated (finish_reason=length). "
                                "Consider increasing max_tokens.",
                                chat_ui,
                                verbose,
                                level="warning",
                            )
                            state.force_compact = True
                        elif _finish_reason == "tool_calls" and not _full_tool_calls:
                            _log_to_ui_or_verbose(
                                f"Model signaled finish_reason=tool_calls but no tool calls received "
                                f"(model={model}). Checking content for raw tool calls.",
                                chat_ui,
                                verbose,
                                level="warning",
                            )
                        _content, _tool_calls, _message_for_history = _unify_streaming_result(
                            _full_content,
                            _full_tool_calls,
                        )
                        await asyncio.sleep(0)
                        break  # success — exit retry loop
                    _response = await client.responses.create(**_responses_kwargs)
                    (_content, _full_reasoning, _tool_calls, _finish_reason, _usage) = (
                        _openai_responses_result(_response)
                    )
                    _full_content = _content
                    _message_for_history = (
                        {
                            "role": "assistant",
                            "content": _content or None,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in (_tool_calls or [])
                            ]
                            if _tool_calls
                            else None,
                        }
                        if _tool_calls
                        else {"role": "assistant", "content": _content}
                    )
                    if _usage is not None:
                        state.last_prompt_tokens = _usage.prompt_tokens
                        _completion_tokens = _usage.completion_tokens
                        if max_context_tokens and chat_ui:
                            chat_ui.set_context_usage(
                                state.last_prompt_tokens / max_context_tokens * 100,
                                max_context_tokens,
                            )
                    if _finish_reason == "length":
                        _log_to_ui_or_verbose(
                            "Model response truncated (finish_reason=length). "
                            "Consider increasing max_tokens.",
                            chat_ui,
                            verbose,
                            level="warning",
                        )
                        state.force_compact = True
                    await asyncio.sleep(0)
                    break  # success — exit retry loop
                completion_kwargs, _extra_body = _build_chat_completions_request(
                    host=host,
                    model=model,
                    messages=messages,
                    stream=stream,
                    api_max_tokens=_api_max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=presence_penalty,
                    repetition_penalty=repetition_penalty,
                    openai_strip_sampling=_openai_strip_sampling,
                    turn_think=_turn_think,
                )
                # Shared by the OpenAI and vLLM branches: the request goes
                # out here, after each branch has built its kwargs.  The
                # Ollama branch above already sent its own request and set
                # chat_completion itself.
                if not is_ollama:
                    if tools:  # and not images_bytes:  # vLLM doesn't support tools + images in the same message, so only include tools if no images are present
                        completion_kwargs["tools"] = tools
                        # vLLM rejects tool_choice when tools is unset, so
                        # only send it alongside tools.
                        completion_kwargs["tool_choice"] = (
                            "required" if state.force_tool_call else "auto"
                        )
                    # A reasoning model that refused function tools under
                    # its default effort: the retry goes out with
                    # reasoning_effort "none", the only value that keeps
                    # the tool loop reachable on this endpoint.  A
                    # non-reasoning model (gpt-4o class) takes "none"
                    # from the first call, which keeps a chatty default
                    # effort from spending the output budget on thinking
                    # nobody asked for.  A reasoning model gets nothing
                    # until its own 400 asks — gpt-6 class refuses "none"
                    # outright, and the others refuse it alongside tools.
                    # A model that refuses the parameter itself stops
                    # being asked for it (handler below).
                    if (
                        _is_openai_host(host)
                        and not _openai_strip_reasoning
                        and (
                            _openai_effort_400
                            or (not tools and not _is_openai_reasoning_model(model))
                        )
                    ):
                        completion_kwargs["reasoning_effort"] = "none"
                    if stream:
                        completion_kwargs["stream_options"] = {"include_usage": True}
                    chat_completion = await client.chat.completions.create(**completion_kwargs)

                # Streaming path: iterate chunks, populate shared variables
                if stream:
                    if is_ollama:
                        try:
                            stream_result = await _ollama_process_streaming_response(
                                chat_completion,
                                chat_ui,
                                _turn_think,
                                on_first_token=_m.first_token,
                            )
                        finally:
                            # The processor returns None on a safety abort and
                            # raises on cancellation (\bye mid-turn); either way
                            # the chain is abandoned mid-flight.  Draining here
                            # closes it while the loop can still run the
                            # generators' finally blocks -- at interpreter exit
                            # shutdown_asyncgens would log httpx2's
                            # "aclose(): asynchronous generator is already
                            # running" instead.
                            await _drain_stream(chat_completion)
                        (
                            _full_content,
                            _full_reasoning,
                            _ollama_tcs,
                            _ui_was_streaming,
                            _ollama_prompt_tokens,
                            _finish_reason,
                            _ollama_eval_count,
                        ) = stream_result
                        _completion_tokens = _ollama_eval_count
                        if _ollama_prompt_tokens:
                            state.last_prompt_tokens = _ollama_prompt_tokens
                            if max_context_tokens and chat_ui:
                                chat_ui.set_context_usage(
                                    state.last_prompt_tokens / max_context_tokens * 100,
                                    max_context_tokens,
                                )
                        # Before stream_end: the footer it prints reports this
                        # turn, and reads it from the metrics sink.  Ollama's
                        # /api_chat stream carries prompt_eval_count but no
                        # cached-token field, so there is nothing to pass.
                        _m.end_api(state.last_prompt_tokens, _completion_tokens, _finish_reason)
                        # A raw-JSON tool call streams as ordinary content, so
                        # its narration reached the screen as if it were the
                        # answer.  Fold it here, at the last moment before
                        # stream_end() persists it -- the structured path
                        # above folds on the tool-calls chunk; this is the
                        # same decision made at the only point the raw
                        # path can make it.
                        if (
                            not _ollama_tcs
                            and _ui_was_streaming
                            and chat_ui
                            and _looks_like_raw_tool_call(_full_content)
                        ):
                            chat_ui.stream_fold(_step_summary(_full_content))
                        if _ui_was_streaming and chat_ui:
                            chat_ui.stream_end()
                        if _finish_reason == "length":
                            _log_to_ui_or_verbose(
                                "Model response truncated (finish_reason=length). "
                                "Consider increasing num_ctx/max_tokens.",
                                chat_ui,
                                verbose,
                                level="warning",
                            )
                            state.force_compact = True
                        if _ollama_tcs:
                            _tool_calls = _adapt_ollama_tool_calls(_ollama_tcs)
                            # arguments must be dict in the history message (Ollama validates this)
                            _message_for_history = {
                                "role": "assistant",
                                "content": _prose_alongside_tool_calls(_full_content),
                                "tool_calls": [
                                    {
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.function.name,
                                            "arguments": json.loads(tc.function.arguments),
                                        },
                                    }
                                    for tc in _tool_calls
                                ],
                            }
                            _content = None
                        else:
                            _tool_calls = None
                            _content = _full_content
                            _message_for_history = {"role": "assistant", "content": _full_content}
                    else:
                        try:
                            stream_result = await _process_streaming_response(
                                chat_completion,
                                chat_ui,
                                _turn_think,
                                on_first_token=_m.first_token,
                            )
                        finally:
                            # Same contract as the Ollama branch above: the
                            # abandoned chain is closed here, on abort or
                            # cancellation, not left for shutdown_asyncgens.
                            await _drain_stream(chat_completion)
                        (
                            _full_content,
                            _full_reasoning,
                            _full_tool_calls,
                            _ui_was_streaming,
                            _stream_usage,
                            _finish_reason,
                        ) = stream_result
                        if _stream_usage is not None:
                            state.last_prompt_tokens = _stream_usage.prompt_tokens
                            _completion_tokens = getattr(_stream_usage, "completion_tokens", 0)
                            if max_context_tokens and chat_ui:
                                chat_ui.set_context_usage(
                                    state.last_prompt_tokens / max_context_tokens * 100,
                                    max_context_tokens,
                                )
                        # Before stream_end: the footer it prints reports this
                        # turn, and reads it from the metrics sink.
                        _m.end_api(
                            state.last_prompt_tokens,
                            _completion_tokens,
                            _finish_reason,
                            cached_tokens=_cached_tokens_of(_stream_usage),
                        )
                        # A raw-JSON tool call streams as ordinary content, so
                        # its narration reached the screen as if it were the
                        # answer.  Fold it here, at the last moment before
                        # stream_end() persists it -- the structured path
                        # above folds on the first tool-call delta; this is
                        # the same decision made at the only point the raw
                        # path can make it.
                        if (
                            not _full_tool_calls
                            and _ui_was_streaming
                            and chat_ui
                            and _looks_like_raw_tool_call(_full_content)
                        ):
                            chat_ui.stream_fold(_step_summary(_full_content))
                        if _ui_was_streaming and chat_ui:
                            chat_ui.stream_end()
                        if _finish_reason == "length":
                            _log_to_ui_or_verbose(
                                "Model response truncated (finish_reason=length). "
                                "Consider increasing max_tokens.",
                                chat_ui,
                                verbose,
                                level="warning",
                            )
                            state.force_compact = True
                        elif _finish_reason == "tool_calls" and not _full_tool_calls:
                            _log_to_ui_or_verbose(
                                f"Model signaled finish_reason=tool_calls but no tool calls received "
                                f"(model={model}). Checking content for raw tool calls.",
                                chat_ui,
                                verbose,
                                level="warning",
                            )
                        _content, _tool_calls, _message_for_history = _unify_streaming_result(
                            _full_content,
                            _full_tool_calls,
                        )

                await asyncio.sleep(0)
                break  # success — exit retry loop
            except (APITimeoutError, *_TRANSPORT_TIMEOUT_ERRORS) as e:
                api_error = f"Request to {host} timed out (read timeout during streaming)."
                logger.error(api_error)
                _log_to_ui_or_verbose(api_error, chat_ui, verbose, level="error")
                # tool_choice="required" engages guided decoding on vLLM, which
                # can stall on large tool schemas.  If that's what we asked for,
                # retry without it rather than wedging the server again.
                if state.force_tool_call:
                    state.force_tool_call = False
                    state.active_max_tokens = max_tokens
                    _log_to_ui_or_verbose(
                        "Dropping tool_choice=required for retry (possible guided-decoding stall).",
                        chat_ui,
                        verbose,
                        level="warning",
                    )
                # A timeout is a prompt-size or server-load problem, not a
                # transient blip: the identical prompt re-sent into the same
                # loaded server stalls for the same budget again, and at
                # MAX_API_RETRIES that is minutes of stalling per failure.
                # One retry, and the retry goes out *smaller* — the oldest
                # tool results are decayed to their heads, which is exactly
                # what _decay_old_tool_results does to aged results anyway.
                if _timeout_retries >= _MAX_TIMEOUT_RETRIES:
                    logger.warning("Timeout retry budget spent; failing this call.")
                    break
                _timeout_retries += 1
                _trimmed = _decay_old_tool_results(messages, keep_full=1)
                if _trimmed:
                    _log_to_ui_or_verbose(
                        "Timed out; retrying once with older tool results trimmed to their heads.",
                        chat_ui,
                        verbose,
                        level="warning",
                    )
            except NotFoundError as e:
                api_error = f"Model {model!r} not found at {host}: {e}."
                logger.error(api_error)
                _log_to_ui_or_verbose(api_error, chat_ui, verbose, level="warning")
                _detected = await _autodetect_fallback_model(
                    client, ollama_client, is_ollama, host, model
                )
                if _detected:
                    model = _detected
                    if chat_ui:
                        chat_ui.model_name = model
                    _log_to_ui_or_verbose(
                        f"Falling back to auto-detected model: {model}",
                        chat_ui,
                        verbose,
                        level="warning",
                    )
            except OpenAIError as e:
                # A host that validates chat_template_kwargs refuses the whole
                # request over the thinking switch.  Remember that and the
                # retry below goes out without it — the same bargain
                # _verify_ask strikes, and the reason every turn now sends the
                # switch rather than only the thinking ones.
                if (
                    not is_ollama
                    and _is_parameter_rejection(e)
                    and not _template_kwargs_unsupported(host)
                ):
                    _NO_TEMPLATE_KWARGS[host] = time.monotonic() + _NO_TEMPLATE_KWARGS_TTL
                    logger.info(
                        "Host %s rejected chat_template_kwargs (%s); "
                        "retrying without the thinking switch.",
                        host,
                        e,
                    )
                # OpenAI names the offending parameter in the rejection:
                # o-series and gpt-5 take only default sampling, so drop
                # temperature/top_p/presence_penalty for the rest of the run.
                if (
                    _is_openai_host(host)
                    and _is_parameter_rejection(e)
                    and any(
                        p in str(e).lower() for p in ("temperature", "top_p", "presence_penalty")
                    )
                ):
                    _openai_strip_sampling = True
                    logger.info(
                        "OpenAI rejected a sampling parameter (%s); "
                        "retrying with provider defaults.",
                        e,
                    )
                # A reasoning model that refuses function tools under its
                # default effort: remember it and let the retry above go
                # out with reasoning_effort "none" — the only value that
                # keeps the tool loop reachable on this endpoint.  The
                # error's own wording ("function tools") is the evidence;
                # `tools` is not required here, because a run whose tools
                # list is empty this turn can still grow one next turn.
                if (
                    _is_openai_host(host)
                    and _is_parameter_rejection(e)
                    and "reasoning_effort" in str(e).lower()
                    and "function tools" in str(e).lower()
                ):
                    _openai_effort_400 = True
                    logger.info(
                        "OpenAI refused function tools under the "
                        "default reasoning effort (%s); retrying "
                        "with reasoning_effort='none'.",
                        e,
                    )
                # And a model that takes no reasoning_effort at all (a
                # non-reasoning model): stop sending it, for the rest of
                # the run.  A model that takes the parameter but refuses
                # "none" specifically (gpt-6 class: low/medium/high/xhigh
                # only) is handled the same way — the parameter is not
                # sent again, because with tools the request would just
                # 400 the other way ("Function tools with reasoning_effort
                # are not supported").
                if (
                    _is_openai_host(host)
                    and _is_parameter_rejection(e)
                    and "reasoning_effort" in str(e).lower()
                    and "function tools" not in str(e).lower()
                ):
                    _openai_strip_reasoning = True
                    logger.info("OpenAI rejected reasoning_effort (%s); retrying without it.", e)
                # The Responses path names its effort in the error too
                # ("Unsupported value: 'effort' ... supported values are").
                # One step down and remember it for the rest of the run —
                # a model that refuses "medium" is asked for "low" once and
                # then never above what it takes.
                if (
                    _is_openai_host(host)
                    and _is_openai_responses_model(model)
                    and _is_parameter_rejection(e)
                    and ("effort" in str(e).lower() or "reasoning" in str(e).lower())
                ):
                    _responses_effort = "low" if _responses_effort == "medium" else None
                    logger.info(
                        "OpenAI refused reasoning effort (%s); retrying with effort %s.",
                        e,
                        _responses_effort or "omitted",
                    )
                api_error = f"Error communicating with {host}: {e}."
                logger.error(api_error)
                _log_to_ui_or_verbose(api_error, chat_ui, verbose, level="warning")
            except _ollama_error_types() as e:
                # An Ollama model that does not take the thinking switch
                # refuses the whole request, and the generic path below would
                # retry the identical payload until the budget ran out — three
                # identical 400s and a dead turn.  Remember the refusal instead;
                # the next attempt goes out without ``think`` and answers.
                # A refusal of anything else is left to the generic handler, so
                # it still logs and retries exactly as before.
                if is_ollama and _remember_ollama_think_unsupported(model, e):
                    api_error = None
                    continue
                # A refused or rate-limited key is worth one move to the next
                # account's key, when a second one is configured: the request
                # is identical, only the credential changes, and staying on
                # the exhausted key burns the retry budget on the same 401/429.
                if (
                    is_ollama
                    and isinstance(e, OllamaResponseError)
                    and getattr(e, "status_code", None) in (401, 403, 429)
                    and _rotate_ollama_key()
                ):
                    ollama_client = _ollama_client_for_current_key(
                        host,
                        self.timeout,
                        stream,
                        prompt_tokens=(
                            state.last_prompt_tokens if state.last_prompt_tokens > 0 else 0
                        ),
                    )
                    api_error = None
                    _log_to_ui_or_verbose(
                        f"Ollama key refused ({getattr(e, 'status_code', '?')}); "
                        "retrying with the next configured key.",
                        chat_ui,
                        verbose,
                        level="warning",
                    )
                    continue
                api_error = f"Error communicating with {host}: {e}."
                logger.error(api_error)
                _log_to_ui_or_verbose(api_error, chat_ui, verbose, level="warning")
            except Exception as e:
                api_error = f"Unexpected error ({type(e).__name__}): {e}"
                logger.error(api_error, exc_info=True)
                _log_to_ui_or_verbose(api_error, chat_ui, verbose, level="error")

            # Log retry attempt if we haven't exhausted retries
            if api_attempt < max_api_retries:
                _m.add_retry()
                retry_msg = f"Retrying API call (attempt {api_attempt + 1}/{max_api_retries})..."
                logger.info(retry_msg)
                _log_to_ui_or_verbose(retry_msg, chat_ui, verbose, level="info")
                await asyncio.sleep(min(2**api_attempt, 10))  # exponential backoff

        if api_error is not None:
            # All retries exhausted.
            return _TurnResult(api_error=api_error, model=model)

        # Non-streaming: extract from response object into unified variables
        if not stream:
            if _is_openai_host(host) and _is_openai_responses_model(model):
                # The Responses path already extracted everything the
                # non-streaming branch below reads out of a chat completion;
                # it set these variables inside the retry loop and broke out
                # with them.
                pass
            elif is_ollama:
                _msg = chat_completion.message
                _content = _msg.content
                _full_reasoning = _reasoning_text(_msg)  # Ollama: .thinking
                _raw_tcs = getattr(_msg, "tool_calls", None)
                _tool_calls = _adapt_ollama_tool_calls(_raw_tcs) if _raw_tcs else None
                _finish_reason = getattr(chat_completion, "done_reason", None)
                if _tool_calls:
                    _message_for_history = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": json.loads(tc.function.arguments),
                                },
                            }
                            for tc in _tool_calls
                        ],
                    }
                else:
                    _message_for_history = {"role": "assistant", "content": _content}
                # Ollama exposes prompt_eval_count for token tracking
                _completion_tokens = getattr(chat_completion, "eval_count", 0)
                _pec = getattr(chat_completion, "prompt_eval_count", None)
                if _pec is not None:
                    state.last_prompt_tokens = _pec
                    if max_context_tokens and chat_ui:
                        chat_ui.set_context_usage(
                            state.last_prompt_tokens / max_context_tokens * 100, max_context_tokens
                        )
            else:
                _choice = chat_completion.choices[0]
                _msg = _choice.message
                _content = _msg.content
                # Same split the streaming path handles: a host that puts the
                # thinking in its own field can hand back an empty content with
                # the answer sitting in the other one.
                _full_reasoning = _reasoning_text(_msg)
                _tool_calls = _msg.tool_calls if _msg.tool_calls else None
                _finish_reason = _choice.finish_reason
                _message_for_history = _msg
                # Warn on unexpected finish reasons
                if _finish_reason == "length":
                    _log_to_ui_or_verbose(
                        "Model response truncated (finish_reason=length). "
                        "Consider increasing max_tokens.",
                        chat_ui,
                        verbose,
                        level="warning",
                    )
                    state.force_compact = True
                elif _finish_reason == "tool_calls" and not _tool_calls:
                    _log_to_ui_or_verbose(
                        f"Model signaled finish_reason=tool_calls but no tool calls received "
                        f"(model={model}). Checking content for raw tool calls.",
                        chat_ui,
                        verbose,
                        level="warning",
                    )
                # Capture token usage for context tracking
                if chat_completion.usage is not None:
                    state.last_prompt_tokens = chat_completion.usage.prompt_tokens
                    _completion_tokens = getattr(chat_completion.usage, "completion_tokens", 0)
                    if max_context_tokens and chat_ui:
                        chat_ui.set_context_usage(
                            state.last_prompt_tokens / max_context_tokens * 100, max_context_tokens
                        )

        # Both paths have converged: the model call for this turn is done.
        # cached_tokens: the chat-completions paths carry a usage object with
        # prompt_tokens_details; the Responses path reports usage through
        # _usage instead, and the Ollama path has no such field.  Read
        # whichever exists — None, never 0, when the path does not say.
        _usage_for_cache = (
            getattr(chat_completion, "usage", None) if chat_completion is not None else _usage
        )
        self.metrics.end_api(
            state.last_prompt_tokens,
            _completion_tokens,
            _finish_reason,
            cached_tokens=_cached_tokens_of(_usage_for_cache),
        )
        return _TurnResult(
            content=_content,
            full_reasoning=_full_reasoning,
            full_content=_full_content,
            tool_calls=_tool_calls,
            finish_reason=_finish_reason,
            message_for_history=_message_for_history,
            completion_tokens=_completion_tokens,
            usage=_usage,
            chat_completion=chat_completion,
            model=model,
        )


# ── sentence-level loop detection ───────────────────────────────────────────
#
# The periodicity scan above has a structural blind spot: a loop whose unit is
# long relative to the text can never reach the copies its period class
# requires.  A 118-character unit repeated twice is 236 characters, the scan
# caps the period at half the text (117), so the true period is never tried —
# and even if it were, a long period needs three copies and only two exist.
# deepseek-v4.1-flash:cloud produced exactly this: an eleven-sentence
# planning chant ("Go. (Producing.) Let me write. …") repeated twice, budget
# cut mid-second-copy, and every guard let it through to the user.
#
# This detector works at sentence granularity instead.  It asks whether the
# tail of the reply — a run of sentences — appears verbatim earlier in the
# reply, which a two-copy loop satisfies no matter how long the unit is.  A
# single repeated sentence (rhetorical emphasis) stays below the window floor,
# and a repeated block shorter than _SENT_LOOP_MIN_CHARS is too small to be a
# degenerate loop rather than a deliberate echo.
_SENT_LOOP_MIN_SENTENCES = 3  # shortest window that can be a loop, in sentences
_SENT_LOOP_MIN_CHARS = 40  # a window shorter than this is an echo, not a loop


def _split_sentences(text: str) -> list:
    """The reply split into sentences, whitespace-collapsed.

    Splits after ``.``/``!``/``?`` at a space or the end of text.  A sentence
    is whatever stands between two enders, so "(Producing.) Let me write." is
    one sentence when the period sits inside the parenthesis — close enough
    for loop detection, which compares whole runs, not grammar.
    """
    collapsed = _collapse_ws(text)
    parts = re.split(r"(?<=[.!?])\s+", collapsed)
    return [p for p in parts if p.strip()]


def _sentence_loop_span(text: str) -> tuple:
    """The longest repeated tail of ``text``, at sentence granularity.

    ``(sentences, copies, first)`` — the window size in sentences, how many
    times the window repeats, and the index the first copy starts at.
    ``(0, 0, 0)`` when there is no loop.  Scanned largest-window-first so the
    eleven-sentence block is reported rather than the two-sentence chant
    running inside it: the trim that consumes the result keeps the most
    original text this way.

    The tail window must reappear ending before the tail copy starts, so the
    two copies do not overlap; overlapping matches are how a single repeated
    sentence ("very very very") masquerades as a loop.  The second copy may sit
    one sentence off the aligned position — a loop whose last sentence bleeds
    into the start of the next copy shifts the phase — so the extension also
    accepts a reoccurrence at ``first + window ± 1`` and counts the off-by-one
    copy.  What it must not accept is a second occurrence far from the tail:
    two appearances of a window anywhere in the text is ordinary structure
    (a plan restated in the summary), not a loop.
    """
    sents = _split_sentences(text)
    n = len(sents)
    if n < 2 * _SENT_LOOP_MIN_SENTENCES:
        return (0, 0, 0)
    for window in range(n // 2, _SENT_LOOP_MIN_SENTENCES - 1, -1):
        tail = sents[-window:]
        first = -1
        for i in range(0, n - window + 1):
            if sents[i : i + window] == tail:
                first = i
                break
        if first == -1 or first + window > n - window:
            continue
        copies = 1
        pos = first + window
        while pos + window <= n and sents[pos : pos + window] == tail:
            copies += 1
            pos += window
        if copies == 1:
            # Phase-shifted reoccurrence: the loop unit ends with a sentence
            # that opens the next copy, so copy two starts one sentence early.
            for shift in (-1, 1):
                p = first + window + shift
                if p >= 0 and p + window <= n and sents[p : p + window] == tail:
                    copies = 2
                    break
        if sum(len(s) for s in tail) >= _SENT_LOOP_MIN_CHARS:
            return (window, copies, first)
    return (0, 0, 0)


def _trim_sentence_loop(text: str) -> str:
    """``text`` cut back to the first copy of its sentence-level loop.

    Everything before the second copy starts is kept.  The cut lands on a
    sentence boundary by construction, so the kept text ends on a complete
    sentence.  ``text`` returned unchanged when there is no loop.
    """
    window, copies, first = _sentence_loop_span(text)
    if not window or copies < 2:
        return text
    sents = _split_sentences(text)
    return " ".join(sents[: first + window]).strip() or text


def _trim_repetition(text: str) -> str:
    """``text`` cut back to the first copy of its repeated tail.

    Everything before the loop is kept, plus one copy of it.  The index comes
    from the whitespace-collapsed view, so it is mapped back onto the original
    by walking it — the user's spacing survives in what is kept.  A word
    boundary is preferred, so the answer does not end mid-word.
    """
    period, copies, start = _repetition_span(text)
    if not period or copies < 2:
        return text
    keep_collapsed = start + period
    # Walk the original, counting collapsed characters, to find the cut.
    seen = 0
    cut = len(text)
    prev_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                seen += 1
            prev_space = True
        else:
            seen += 1
            prev_space = False
        if seen >= keep_collapsed:
            cut = i + 1
            break
    trimmed = text[:cut].rstrip()
    # Snap back to a word boundary when one is close by, so the kept text does
    # not end on half a word.
    if trimmed and not text[cut : cut + 1].isspace() and cut < len(text):
        space = trimmed.rfind(" ")
        if space > len(trimmed) - 40:
            trimmed = trimmed[:space]
    return trimmed or text


# Delimiters that come in pairs.  An answer holding one of these open on its
# last line stopped in the middle of writing it.
_UNCLOSED_PAIRS = (("(", ")"), ("[", "]"))
# A fenced code block's opening or closing line, in either markdown spelling.
_FENCE_RE = re.compile(r"^[ \t]*(?:`{3,}|~{3,})", re.MULTILINE)
# An answer cut off inside a fenced block, with the closing fence dropped
# together with the tail, is still recoverable — but only when there is
# enough of it to be worth resuming.  Below this the reply is short enough
# to hand back as-is.
_FENCE_MIN_CHARS = 200


# Chars per token when turning delivered text back into a token count.  Low on
# purpose: it overestimates what arrived, so _output_unaccounted() only fires
# when the shortfall is far too large to be an estimation error.
_CHARS_PER_TOKEN = 3
# A shortfall below this is noise — special tokens, a template suffix, a few
# multi-byte glyphs.
_MIN_UNACCOUNTED_TOKENS = 512


def _output_unaccounted(completion_tokens: int, *delivered: str) -> bool:
    """True when usage reports far more output than actually arrived.

    A host whose reasoning parser loses track mid-answer closes the stream with
    ``finish_reason="stop"`` and a token count the text cannot explain: the
    tail was generated and billed, then dropped on the way out.  Nothing in the
    response says so — the arithmetic is the only evidence there is.

    Reasoning counts as delivered.  A thinking model legitimately spends most
    of a turn on text that never reaches the answer, and charging it as missing
    would call every such turn truncated.  What this catches is the turn where
    neither the answer nor the thinking accounts for the tokens billed.
    """
    try:
        billed = int(completion_tokens)
    except (TypeError, ValueError):
        return False  # a host that reports no usage reports no evidence
    if billed <= 0:
        return False
    arrived = sum(len(t or "") for t in delivered) // _CHARS_PER_TOKEN
    return billed - arrived >= _MIN_UNACCOUNTED_TOKENS and billed > arrived * 2


def _looks_incomplete(text: str) -> bool:
    """True when a finished-looking response actually stops mid-thought.

    ``finish_reason="length"`` is the honest report of a truncated answer and
    is handled on its own.  This is for the dishonest case: a server-side
    reasoning parser that swallows the rest of the answer and still closes the
    stream with ``"stop"``.  vLLM does exactly that when the model opens a
    ``<think>`` block partway through an answer and generation ends before the
    closing tag — the usage figures report thousands of tokens the text does
    not contain, and nothing in the response says anything went wrong.

    So the text itself is the only evidence, and only an unclosed pair counts
    as evidence.  Ending without a full stop does not: answers legitimately
    end on a bare URL, a table row, or a path.  An unclosed code fence, bold
    marker, backtick or bracket is a different thing — the model was mid-token
    when it was cut off, and no finished answer looks like that.
    """
    body = (text or "").rstrip()
    if not body:
        return False
    # An odd fence count is an answer cut off inside a code block: the model
    # was mid-block when the budget ran out, and the closing fence went with
    # the tail.  A finished answer never ends inside a block it opened, so
    # with enough text behind it this is a resume, not a reply.  The length
    # floor keeps a short reply that happens to end on a lone fence line from
    # looping — there is little enough of it that handing it back costs less
    # than a resume turn.
    if len(_FENCE_RE.findall(body)) % 2:
        return len(body) >= _FENCE_MIN_CHARS
    line = body.rsplit("\n", 1)[-1].strip()
    # A closing fence is the most common way for a good answer to end, and its
    # three backticks read as an unclosed span to the checks below.
    if not line or _FENCE_RE.match(line):
        return False
    if line.count("**") % 2 or line.count("`") % 2:
        return True
    return any(line.count(opener) > line.count(closer) for opener, closer in _UNCLOSED_PAIRS)


# Prose only counts as the dropped answer if there is enough of it to be one.
_ANSWER_MIN_CHARS = 200
# A post-tool reply is an acknowledgment rather than an answer when the prose
# before it is at least this many times longer.
_ACK_RATIO = 3

# Closings that point at the answer instead of being it. However long these
# run, they are a reference to prose the caller is about to drop, so they can
# never stand in for it.
_ACK_REFERENCE_RE = re.compile(
    r"\b(?:provided|described|detailed|outlined|listed|covered|answered|shown"
    r"|summarized|summarised)\s+(?:in\s+full\s+)?above\b"
    r"|\bas\s+(?:described|detailed|outlined|noted|stated)\s+above\b"
    r"|\bsee\s+(?:the\s+)?(?:answer|response|details|list|breakdown)\s+above\b",
    re.IGNORECASE,
)


def _message_content(message) -> str:
    """Read the content of a history message, dict or SDK object alike."""
    if isinstance(message, dict):
        return message.get("content") or ""
    return getattr(message, "content", None) or ""


def _recover_dropped_answer(final: str, prose: str) -> str:
    """Restore answer text the model wrote before its last tool call.

    Models routinely write out the whole answer, call one more tool (save the
    file, verify a link), then close with "Done." — leaving the caller holding
    only the acknowledgment while the answer scrolls away.  When the earlier
    prose is substantial and the closing line is not, return both.

    "Not substantial" is judged against the prose, not against a fixed length:
    a closing that summarizes what it replaces ("the full answer was provided
    above, covering ...") runs to a few hundred characters and would clear any
    absolute cap while still being an acknowledgment.  Such a closing names the
    answer as being elsewhere, so _ACK_REFERENCE_RE recovers the prose whatever
    the lengths work out to.
    """
    prose = (prose or "").strip()
    if len(prose) < _ANSWER_MIN_CHARS:
        return final
    closing = (final or "").strip()
    if not closing:
        return prose
    if not _ACK_REFERENCE_RE.search(closing) and len(closing) * _ACK_RATIO > len(prose):
        return final
    return f"{prose}\n\n{closing}"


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
    }
)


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

    if len(calls) > 1 and any(name in _READ_ONLY_TOOLS for name, _, _ in calls):
        # Partition a mixed batch: the read-only subset runs concurrently,
        # then the rest run sequentially in the order the model asked for
        # them.  Requiring *every* call to be read-only serialized a
        # search+write_file turn behind the write; now only the write pays
        # the serial cost.  Read-only calls run first so the turn's I/O
        # overlaps while the side-effecting calls queue behind them.
        readonly = [c for c in calls if c[0] in _READ_ONLY_TOOLS]
        sequential = [c for c in calls if c[0] not in _READ_ONLY_TOOLS]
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


async def _compact_context(
    messages: list,
    client,
    model: str,
    max_tokens: int,
    chat_ui: Optional[ChatUIProtocol],
    verbose: bool,
    is_ollama: bool = False,
    is_openai: bool = False,
    instruction: str = "",
    harness_note: str = "",
    max_transcript_chars: int = MAX_TRANSCRIPT_CHARS,
    max_transcript_messages: int = MAX_TRANSCRIPT_MESSAGES,
    max_transcript_mentions: int = MAX_TRANSCRIPT_MENTIONS,
    prior_summary: str = "",
    summarized_upto: int = 0,
) -> list:
    """Summarize the conversation and return a compacted messages list.

    Keeps the system message, generates a dense LLM summary of all other
    messages, and returns [system_msg, compacted_user_msg] — ending on the user
    turn so the model resumes the task rather than acknowledging the summary.
    When ``instruction`` is given it is restated verbatim in the compacted
    user message, so it survives the lossy summary.  ``harness_note`` is the
    model-facing announcement that this happened at all (see
    ``harness.COMPACTION_NOTICE``): it goes inside the compacted message rather
    than after it, because the resume line has to stay last — see below.

    Callers pass only the volatile half of the instruction — the session
    context and the task.  The standing rules (tool routing, citations,
    sandbox) live in the system message, which compaction preserves untouched,
    so restating them here would duplicate them in every compacted prompt.

    Incremental mode: ``prior_summary`` (the summary from the previous
    compaction) plus ``summarized_upto`` (how many of ``messages[1:]`` it
    already covers) make the summarizer see only the *new* messages, folded
    into the prior summary — one bounded call over the delta instead of a full
    re-read of a transcript that can reach 60k chars.  The transcript caps
    bound the delta the same way they bounded the whole thing before.

    Falls back to the original messages list if the summarization call fails.
    On success the caller receives the new summary back via ``state`` (see
    ``_compact`` in chat()); ``summarized_upto`` is returned inside the
    messages as metadata the caller strips, so the signature stays a list.
    """
    system_msg = (
        messages[0]
        if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system"
        else None
    )
    messages_to_summarize = messages[1:] if system_msg else messages[:]
    if not messages_to_summarize:
        return messages

    # Incremental mode: only the messages past summarized_upto are new.  A
    # stale or out-of-range marker falls back to full summarization — the
    # marker is an optimization, never a correctness condition.
    _new_start = 0
    if prior_summary and 0 < summarized_upto <= len(messages_to_summarize):
        _new_start = summarized_upto
    _new_messages = messages_to_summarize[_new_start:]

    # Build plain-text conversation transcript for the summarization prompt.
    # Messages may be plain dicts or OpenAI SDK objects (ChatCompletionMessage);
    # read fields via an accessor that handles both.
    def _field(m, key, default=None):
        if isinstance(m, dict):
            return m.get(key, default)
        return getattr(m, key, default)

    parts: list[str] = []
    # The transcript feeds an LLM call made while the context is already near
    # the compaction threshold, so it must not reproduce the problem it exists
    # to solve: unbounded, a 200-message run hands the summarizer ~100k chars
    # and the call can fail *because* the context is full.  Render the newest
    # window in full (bounded by message count and total chars); compress
    # everything older to one-line mentions, and drop mentions past a cap.
    _full_budget = max_transcript_chars
    _older: list[str] = []
    _omitted = 0
    for msg in reversed(_new_messages):
        role = _field(msg, "role", "?")
        content = _field(msg, "content") or ""
        if isinstance(content, list):
            content = " ".join(
                _field(p, "text", "") for p in content if isinstance(p, dict) or hasattr(p, "text")
            )
        content = str(content)
        name = _field(msg, "name", "")
        if role == "user":
            line = f"User: {content[:600]}"
        elif role == "assistant":
            tcs = _field(msg, "tool_calls")
            if tcs:
                tc_names = []
                for tc in tcs:
                    if isinstance(tc, dict):
                        tc_names.append(tc.get("function", {}).get("name", "?"))
                    else:
                        tc_names.append(getattr(getattr(tc, "function", None), "name", "?"))
                line = f"Assistant called tools: {', '.join(tc_names)}"
            elif content:
                line = f"Assistant: {content[:600]}"
            else:
                continue
        elif role == "tool":
            line = f"Tool({name}): {content[:400]}"
        else:
            continue
        if len(parts) < max_transcript_messages and len(line) <= _full_budget:
            parts.append(line)
            _full_budget -= len(line)
        elif len(_older) < max_transcript_mentions:
            _older.append(f"{role}: {content[:100]}")
        else:
            _omitted += 1
    parts.reverse()
    _older.reverse()
    if _older:
        _head = (
            f"[{_omitted + len(_older)} earlier messages condensed]"
            if _omitted
            else f"[{len(_older)} earlier messages condensed]"
        )
        parts = [_head] + _older + parts

    compaction_prompt = (
        (
            "Update the running summary below with everything important from the "
            "new messages. Keep every task, key tool result, decision, and open "
            "item from the existing summary; fold in what the new messages add; "
            "drop nothing that still matters. Be thorough but concise — this "
            "summary replaces the full history.\n\n"
            "## Existing summary\n" + prior_summary + "\n\n"
            "## New messages\n"
        )
        if prior_summary and _new_start > 0
        else "Summarize the following agent conversation. Include: the original task, "
        "key tool results and findings, decisions made, and what still needs to be "
        "done. Be thorough but concise — this summary replaces the full history.\n\n"
    )
    compaction_prompt += "\n".join(parts)
    try:
        if is_ollama:
            resp = await client.chat(
                model=model,
                messages=[{"role": "user", "content": compaction_prompt}],
                options={"num_predict": min(2048, max_tokens), "stop": []},
                stream=False,
            )
            summary = (resp.message.content or "").strip()
        else:
            # OpenAI takes the output budget as max_completion_tokens; the
            # reasoning models reject max_tokens outright.
            _budget_kw = (
                {"max_completion_tokens": min(2048, max_tokens)}
                if is_openai
                else {"max_tokens": min(2048, max_tokens)}
            )
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": compaction_prompt}],
                stream=False,
                **_budget_kw,
            )
            summary = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        logger.warning("Context compaction failed: %s", e)
        return messages

    _log_to_ui_or_verbose(
        f"Context compacted: {len(_new_messages)} new message(s)"
        + (
            f" merged into prior summary ({_new_start} already summarized)"
            if _new_start > 0
            else f" ({len(messages_to_summarize)} messages)"
        )
        + f" → {len(summary):,} char summary",
        chat_ui,
        verbose,
        level="info",
    )
    if chat_ui:
        chat_ui.show_context_compaction(len(messages_to_summarize), len(summary))

    new_messages: list = []
    if system_msg:
        new_messages.append(system_msg)
    # The closing line says explicitly not to acknowledge.  A compacted prompt
    # restates the session context — the working directory among it — and frames
    # it as rules still in effect, which is exactly the cue a weak model answers
    # with "Working directory confirmed: <uuid>" instead of resuming work.
    _resume = (
        "[Resume the task now. Do not acknowledge this message, do not "
        "restate the context or the summary — either call the next tool "
        "you need, or give the final answer if the task is already done.]"
    )
    # Compaction is an event the model can now do something about, so it is
    # told.  Placed before _resume and not as a message of its own: the resume
    # line is deliberately the last thing in the last message, and a notice
    # appended after it is a second thing to react to in the position reserved
    # for "get back to work".
    if harness_note:
        _resume = harness_note + "\n" + _resume
    if instruction:
        compacted_content = (
            "[CONTEXT COMPACTED]\n"
            "The original task instruction is restated below and all of its "
            "rules remain in effect, followed by a summary of prior work.\n\n"
            "## Original instruction\n"
            + instruction
            + "\n\n## Summary of prior work\n"
            + summary
            + "\n\n"
            + _resume
        )
    else:
        compacted_content = (
            "[CONTEXT COMPACTED]\nThe following is a summary of prior work:\n\n"
            + summary
            + "\n\n"
            + _resume
        )
    new_messages.append(
        {
            "role": "user",
            "content": compacted_content,
        }
    )
    # The compacted user message is deliberately last.  Appending a synthetic
    # assistant acknowledgment here would leave the model generating a second
    # consecutive assistant turn with nothing new to respond to — it answers
    # with filler ("Ready for the next message.") and no tool call, which the
    # loop then returns as the final answer, silently ending a long task.
    # The compaction marker rides on the last message under a reserved key:
    # the caller reads it to advance the incremental-summary cursor, and the
    # serializer strips it before anything reaches the API.
    new_messages[-1]["_compaction"] = {
        "summary": summary,
        "summarized_upto": len(messages_to_summarize),
    }
    return new_messages


# ── fact-checking the answer ─────────────────────────────────────────────────
#
# The whole verification apparatus, built once per run.  It used to live as
# seven nested closures inside chat(), which put 270 lines of checking logic
# between the run's setup and its loop and made the closure inputs — twenty
# names, all read-only — invisible.  As a class the inputs are the constructor
# signature and the methods are the same functions under the same names.


class _FactChecker:
    """Two-stage verification of a finished answer (see verify.py).

    The fast pass (``fact_check``) decides the answer the user keeps: one
    verdict call, no tools, no rewrite, a hard deadline.  The deep check
    (``deep_check``) runs behind the answer on whoever's clock the caller
    lent via ``background_verify``: read-only lookups and a real revision,
    cancelled the moment the user asks something else.

    Everything here is read-only relative to the run: the checker may look
    things up, and nothing else.  A checker able to write a file or run a
    command would be a second agent acting after the user was told the work
    was done.
    """

    def __init__(
        self,
        *,
        tools: list,
        tool_registry,
        harness,
        metrics,
        host: str,
        model: str,
        is_ollama: bool,
        num_ctx,
        client,
        ollama_client,
        timeout,
        data_path: str,
        session_id: str,
        chat_ui,
        verbose: bool,
        max_tokens: int,
        max_repeated_tool_calls: int,
        task_instruction: str,
        verify_answers: bool,
        verify_background: bool,
        background_verify,
        verify_max_tool_turns: int,
        verify_timeout_s: float,
        verify_trusted_domains: tuple,
    ):
        # Tools the check may use: the read-only ones, and only those.
        self.tools = [
            t
            for t in (tools or [])
            if isinstance(t, dict)
            and isinstance(t.get("function"), dict)
            and t["function"].get("name") in _READ_ONLY_TOOLS
        ]
        self.tool_registry = tool_registry
        self.metrics = metrics
        # The harness carries the run's wiki flag: a run whose memory
        # answered must be deep-checked even with no gathered evidence.
        self.harness = harness
        self.host = host
        self.model = model
        self.is_ollama = is_ollama
        self.num_ctx = num_ctx
        self.client = client
        self.ollama_client = ollama_client
        self.timeout = timeout
        self.data_path = data_path
        self.session_id = session_id
        self.chat_ui = chat_ui
        self.verbose = verbose
        self.max_tokens = max_tokens
        self.max_repeated_tool_calls = max_repeated_tool_calls
        self.task_instruction = task_instruction
        self.verify_answers = verify_answers
        self.verify_background = verify_background
        self.background_verify = background_verify
        self.verify_max_tool_turns = verify_max_tool_turns
        self.verify_timeout_s = verify_timeout_s
        self.verify_trusted_domains = verify_trusted_domains

    async def ask(
        self, msgs: list, tools: list | None = None, max_tokens: int = VERDICT_MAX_TOKENS
    ):
        """One non-streaming completion for the fact-check.

        Deliberate at temperature 0: the check is a judgment about text that
        already exists, and sampling it is how a clean answer acquires an
        imaginary error on the second run.

        And explicitly without thinking, which is the whole cost of the pass.
        A hybrid model reasons its way through a verdict by default — measured
        on Qwen3.6-27B at 18s and 1,277 tokens to report two wrong figures, and
        6.7s to report that a correct answer was correct.  The same two calls
        with thinking off returned the same verdicts in 1.2s and 0.1s.  Reading
        a claim off a source and comparing it to a sentence is recognition, not
        deliberation, and paying for a chain of thought to do it turns a check
        that runs behind a finished answer into a wait the user notices.
        """
        if self.is_ollama:
            _kw: dict = dict(
                model=self.model,
                messages=_adapt_messages_for_ollama(msgs),
                stream=False,
                think=False,
                options={
                    "temperature": 0.0,
                    "num_ctx": self.num_ctx,
                    "num_predict": max_tokens,
                    "stop": [],
                },
            )
            if tools:
                _kw["tools"] = tools
            resp = await self.ollama_client.chat(**_kw)
            _msg = resp.message
            _raw = getattr(_msg, "tool_calls", None)
            return (_verify_content(_msg), _adapt_ollama_tool_calls(_raw) if _raw else None)
        _kw = dict(model=self.model, messages=msgs, temperature=0.0, stream=False)
        if _is_openai_host(self.host):
            # The same OpenAI-only spelling for the output budget.  The
            # effort is deliberately NOT pinned here: models disagree on
            # what they accept (gpt-6 class rejects "none" outright), and
            # the checker is offered tools only when the caller has them —
            # a model that refuses tools under its default effort 400s the
            # same way the main loop does, and the caller's own retry with
            # reasoning_effort "none" covers it.
            _kw["max_completion_tokens"] = max_tokens
        else:
            _kw["max_tokens"] = max_tokens
        if tools:
            _kw["tools"] = tools
        # Asked of the chat template, which is where a hybrid model's thinking
        # is switched.  A template without the switch ignores an unknown
        # variable, but a server that validates them rejects the request — so
        # a rejection is retried plainly and remembered for a while.  Only a
        # rejection: any other failure is re-raised, because retrying it
        # without the switch would answer a transient error by permanently
        # buying two orders of magnitude more latency per check.
        _no_think = {"chat_template_kwargs": {"enable_thinking": False}}
        # OpenAI rejects the unknown body parameter outright — and its
        # models have no chat-template thinking switch to address — so the
        # attempt list collapses to the plain call.
        _attempts = ({},) if _is_openai_host(self.host) else (_no_think, {})
        for _attempt in _attempts:
            if _attempt and _template_kwargs_unsupported(self.host):
                continue
            try:
                resp = await self.client.chat.completions.create(**_kw, extra_body=_attempt)
                break
            except OpenAIError as e:
                if not _attempt or not _is_parameter_rejection(e):
                    raise
                logger.info(
                    "Host %s rejected chat_template_kwargs (%s); "
                    "running the fact-check without it.",
                    self.host,
                    e,
                )
                _NO_TEMPLATE_KWARGS[self.host] = time.monotonic() + _NO_TEMPLATE_KWARGS_TTL
        _msg = resp.choices[0].message
        return _verify_content(_msg), (_msg.tool_calls or None)

    async def run_tools(self, tool_calls: list, msgs: list) -> None:
        """Run the lookups the checker asked for, into its own message list.

        Its own list, not the run's: the check is a separate conversation
        about the answer, and folding its detour back into the history the
        answer was written from would rewrite the evidence under it.
        """
        _args = (lambda a: json.loads(a)) if self.is_ollama else (lambda a: a)
        _history = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": _args(tc.function.arguments),
                    },
                }
                for tc in tool_calls
            ],
        }
        _t0 = time.monotonic()
        _tool_log: list = []
        # A fresh call history, so a lookup the run already made during the
        # task is not refused here as a repeat — checking a claim against the
        # same source the answer used is the point, not a loop.
        bail = await _handle_structured_tool_calls(
            tool_calls,
            _history,
            self.tool_registry,
            self.timeout,
            self.data_path,
            self.chat_ui,
            self.verbose,
            msgs,
            [],
            self.max_repeated_tool_calls,
            session_id=self.session_id,
            tool_log=_tool_log,
        )
        self.metrics.add_tools(
            [tc.function.name for tc in tool_calls], time.monotonic() - _t0, runs=_tool_log
        )

    def verdict_budget(self) -> int:
        """Output room for one verdict.

        A verdict is a short JSON list and 512 tokens is that with room to
        spare — unless this host cannot switch thinking off, in which case the
        same verdict arrives behind a thousand tokens of reasoning and a small
        budget buys finish_reason=length instead of a shorter answer.
        """
        ceiling = (
            VERDICT_MAX_TOKENS
            if not _template_kwargs_unsupported(self.host)
            else THINKING_VERDICT_MAX_TOKENS
        )
        return min(self.max_tokens, ceiling)

    def log(self, message: str, level: str = "info") -> None:
        _log_to_ui_or_verbose(message, self.chat_ui, self.verbose, level=level)

    async def fact_check(self, answer: str, msgs: list) -> str:
        """The answer the user keeps, decided fast.

        Runs after the draft has finished streaming, so the user has already
        read it — and it is the last thing between them and a final answer,
        which is the whole reason it is bounded.  Everything expensive is left
        to ``deep_check`` behind it: no lookups here, no rewrite, and a hard
        deadline over the one call it does make.
        """
        if not self.verify_answers or not answer or not needs_verification(answer):
            return answer
        # A wiki hit must be checked even when the run gathered nothing:
        # the answer was served from memory, which is a claim with
        # provenance, never a verified answer.  The deep check behind it
        # is what turns "from memory" into "confirmed" or "corrected".
        wiki_hit = bool(getattr(self.harness, "wiki_hit", False))
        if not wiki_hit and not has_tool_evidence(msgs):
            return answer
        # The wiki consult (plan §5, phase 5): when memory answered, the
        # wiki's own facts ride into the check as evidence.  They are
        # labeled unverified, so they can never *clear* a claim -- but an
        # answer that contradicts the wiki is a finding, and the
        # contradiction is recorded for the next dream pass to reconcile.
        wiki_evidence = ""
        wiki_slug = ""
        if wiki_hit:
            try:
                from ...learn import memory as _memory

                _task = (self.task_instruction or "").strip()
                _ev = _memory.evidence_for(_task)
                wiki_evidence = _ev["text"]
                wiki_slug = _ev["slug"]
            except Exception as e:
                logger.debug("wiki evidence unavailable: %s", e)
        if self.chat_ui:
            self.chat_ui.verification_start()
        _t0 = time.monotonic()
        try:
            checked, note, issues = await asyncio.wait_for(
                verify_answer(
                    task=self.task_instruction,
                    answer=answer,
                    messages=msgs,
                    ask=self.ask,
                    # No tools and no rewrite: both cost more than the budget
                    # this stage has, and both are what the deep check is for.
                    run_tools=None,
                    tools=None,
                    max_tool_turns=0,
                    allow_revision=False,
                    verdict_max_tokens=self.verdict_budget(),
                    trusted_domains=self.verify_trusted_domains,
                    wiki_evidence=wiki_evidence,
                    log=self.log,
                ),
                timeout=(self.verify_timeout_s if self.verify_timeout_s > 0 else None),
            )
        except asyncio.TimeoutError:
            # The ceiling exists so that a slow endpoint costs the answer
            # nothing.  The draft stands, and the deep check behind it still
            # gets to look at the same claims without a clock on it.
            logger.info(
                "Fact-check exceeded its %.1fs budget; keeping the draft.", self.verify_timeout_s
            )
            self.log(
                "Fact-check ran long; the answer stands while the check "
                "continues in the background."
            )
            checked, note, issues = answer, "", []
        except Exception as e:
            logger.warning("Fact-check pass failed: %s", e)
            checked, note, issues = answer, "", []
        self.metrics.add_verification(time.monotonic() - _t0, len(issues), bool(note))
        # A finding that contradicts the wiki is recorded where the next
        # dream pass finds it.  The contradiction is *recorded*, never
        # applied: the checker found that the world disagrees with the
        # wiki, and deciding which one survives is the dreaming pass's
        # job, with the transcript in hand.  The page then fails its
        # contradiction gate, so the fast path stops serving it until
        # the pass resolves the dispute -- which is exactly the
        # "unless contradicted by changed circumstances" rule, enforced.
        if wiki_hit and wiki_slug and issues:
            try:
                from ...learn import memory as _memory

                _stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                for issue in issues[:3]:
                    _memory.record_contradiction(
                        wiki_slug,
                        claim=str(issue.get("claim") or ""),
                        correction=str(issue.get("correction") or ""),
                        provenance=["fact-check %s" % _stamp],
                    )
                logger.info("Recorded %d wiki contradiction(s) on %s", len(issues[:3]), wiki_slug)
            except Exception as e:
                logger.debug("contradiction not recorded: %s", e)
        if self.chat_ui:
            self.chat_ui.verification_end(checked, note)
        self.schedule_deep_check(checked, msgs, already_found=bool(issues))
        return checked

    async def deep_check(self, answer: str, msgs: list) -> tuple[str, str]:
        """The check that runs after the user has their answer.

        Nothing here is on anyone's clock, so this is where the expensive parts
        live: read-only lookups for claims the run never gathered evidence for,
        and a real revision rather than a note.  It is cancelled outright when
        the user asks something else — a correction to an answer they have
        stopped caring about is not worth the tokens, let alone the
        interruption.

        Returns ``(answer, note)``; an empty note means nothing came of it and
        the caller has nothing to show.
        """
        _t0 = time.monotonic()
        try:
            checked, note, issues = await verify_answer(
                task=self.task_instruction,
                answer=answer,
                messages=msgs,
                ask=self.ask,
                run_tools=self.run_tools if self.tools else None,
                tools=self.tools,
                max_tool_turns=self.verify_max_tool_turns,
                verdict_max_tokens=self.verdict_budget(),
                # The rewrite is the answer again, not a fresh answer — cap it
                # at the verify module's own budget instead of the whole
                # response budget (which with the default max_tokens reserved
                # 128k tokens of context for a rewrite).
                revision_max_tokens=min(self.max_tokens, REVISION_MAX_TOKENS),
                allow_revision=True,
                trusted_domains=self.verify_trusted_domains,
                log=self.log,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("Background fact-check failed: %s", e)
            return answer, ""
        self.metrics.add_verification(time.monotonic() - _t0, len(issues), bool(note))
        if not note:
            return answer, ""
        logger.info(
            "Background fact-check corrected %d claim(s) after %.1fs",
            len(issues),
            time.monotonic() - _t0,
        )
        # Told here rather than by the caller, because this is where the UI
        # contract already lives — the same object that was told the check had
        # started is the one owed the outcome.  Persisting it to the session is
        # the caller's half; showing it is this one.
        if self.chat_ui:
            try:
                self.chat_ui.verification_correction(checked, note)
            except Exception as e:
                logger.warning("Could not deliver the correction: %s", e)
        return checked, note

    def schedule_deep_check(self, answer: str, msgs: list, already_found: bool) -> None:
        """Hand the deep check to whoever owns the session's background work.

        Handed over rather than started here: this function returns the
        answer, and a task started here would outlive it with nobody left to
        cancel it when the user types their next question.  The caller owns the
        session, so the caller owns the task — and a caller that has no way to
        show a late correction simply does not take it, which is why this is
        opt-in rather than opt-out.
        """
        if not (self.verify_answers and self.verify_background and self.background_verify):
            return
        if not answer or not needs_verification(answer):
            return
        if already_found:
            # The fast pass already found and flagged something.  Sending the
            # same answer round again would re-report what the user is already
            # looking at.
            return
        try:
            self.background_verify(self.deep_check(answer, list(msgs)))
        except Exception as e:  # a scheduler that refuses must not fail the turn
            logger.warning("Could not schedule the background fact-check: %s", e)


def _wiki_tool_available(config_data: dict | None) -> bool:
    """Whether this run's tool list should include ``wiki_search``.

    Three conditions: the autonomy level admits the wiki, the memory
    switch is on, and the run's *own* store has pages.  Every check
    resolves through ``config_data`` -- the 2026-11-18 gate run's
    treatment arm pinned its store under ``learn.memory.path`` and
    still went without the tool because this check read the operator's
    default store instead: an empty default hid three seeded pages, the
    tool was never offered, and the treatment ran on the injected index
    digest alone.  A store check that ignores the config is not a
    store check.
    """
    from ...learn import memory as _memory
    from ...learn.config import ADAPT, autonomy as _autonomy

    cfg = config_data or {}
    return bool(_autonomy(cfg) >= ADAPT and _memory.enabled(cfg) and _memory.list_pages(cfg))


async def chat(
    host: str = "http://127.0.0.1:8001/v1",
    host_key: str = "EMPTY",
    model: str = None,
    instruction: str = "Tell me more about yourself.",
    images: List[str] | str = None,
    tool_registry: Optional[Any] = None,
    timeout: int = None,
    stream: bool = False,
    think: bool = DEFAULT_THINK,
    endpoint_name: str | None = None,
    **kwargs,
) -> Optional[str]:

    tools = _api_tool_payload(tool_registry.get_tool_items()) if tool_registry else []
    chat_ui: Optional[ChatUIProtocol] = kwargs["chat_ui"] if "chat_ui" in kwargs else None
    verbose = kwargs["verbose"] if "verbose" in kwargs else False
    data_path = kwargs.get("data_path", "")
    session_id = kwargs.get("session_id", "")
    max_tokens = kwargs.get("max_tokens", DEFAULT_MAX_TOKENS)
    temperature = kwargs.get("temperature", 0.6)
    top_p = kwargs.get("top_p", 0.95)
    top_k = kwargs.get("top_k", 20)
    min_p = kwargs.get("min_p", 0.0)
    presence_penalty = kwargs.get("presence_penalty", 0.0)
    repetition_penalty = kwargs.get("repetition_penalty", 1.0 if think else 1.05)
    prompt_intro = kwargs.get("prompt_intro", "I am a helpful AI assistant. My name is OnIt.")
    max_context_tokens: Optional[int] = kwargs.get("max_context_tokens", None)
    num_ctx: Optional[int] = kwargs.get("num_ctx", None)  # Ollama context window override

    # The harness's own tools (see harness.py).  They ride in the same tool
    # payload as the MCP ones because from the model's side there is no
    # difference — only the dispatch is local.  ``max_context_tokens`` is not
    # resolved yet on some providers; the loop keeps this object current below.
    # Offered only to a run that has tools of its own.  A plain question with
    # no registry behind it runs one turn and never compacts, so the schemas
    # would be paid for on every request to buy nothing — and a model told to
    # keep notes in a conversation that cannot outlive them will keep them.
    async def _harness_approval(name, args, result, handler):
        """The approval exchange for a tool called from inside the interpreter.

        Same helper the direct tool path uses, so the two cannot drift into
        answering the question differently.
        """
        return await _resolve_approval(
            name,
            args,
            result,
            lambda a: handler(**a),
            chat_ui,
            verbose,
            timeout if timeout and timeout > 0 else DEFAULT_TOOL_TIMEOUT,
        )

    harness = HarnessTools(
        data_path=data_path,
        max_context_tokens=max_context_tokens,
        enabled=bool(tools) and kwargs.get("harness_tools", True),
        result_store=kwargs.get("result_store", True),
        # Code as action: off unless a deployment asked for
        # it.  The registry rides along because every tool
        # in it becomes a Python function inside the
        # interpreter, dispatched back out through here.
        code_execution=kwargs.get("code_execution", False),
        session_id=session_id,
        tool_registry=tool_registry,
        tool_timeout=timeout if timeout and timeout > 0 else DEFAULT_TOOL_TIMEOUT,
        code_timeout=_as_float(
            kwargs.get("code_timeout", DEFAULT_CODE_TIMEOUT), DEFAULT_CODE_TIMEOUT
        ),
        approval_resolver=_harness_approval,
        config_data=kwargs.get("config_data") or None,
    )
    # The memory wiki, offered as a tool when the store has pages and the
    # autonomy level admits it.  The gate is here rather than in the
    # constructor because the config rides on the run state's caller, not
    # in chat()'s kwargs -- so it is read off the run state's wiki flag,
    # which _attach_learned_context set only when a page actually hit.
    try:
        if _wiki_tool_available(kwargs.get("config_data")):
            harness.wiki_available = True
    except Exception as e:  # a store that cannot be read offers no tool
        logger.debug("wiki_search not offered: %s", e)
    tools = tools + _api_tool_payload(harness.tool_items())
    # Optional caller-owned dict, filled in turn by turn (see TurnMetrics).
    # Accounting always runs: with no caller sink it fills a throwaway dict, so
    # every recording site is unconditional rather than each one remembering a
    # null guard.  The timers it wraps run either way.
    _metrics_sink = kwargs.get("metrics", None)
    _m = TurnMetrics(_metrics_sink if _metrics_sink is not None else {})
    # The terminal prints its per-answer footer while the run is still going,
    # so it needs the live sink rather than the summary the caller reads once
    # chat() has returned.
    if chat_ui is not None:
        chat_ui.set_metrics(_m.sink)
    # Whether thinking, when enabled, is also spent on the turns that only
    # pick a tool.  A thinking model emits its full reasoning before every
    # tool-call JSON, so in a loop of N tool calls the reasoning is paid for N
    # times to produce N pieces of JSON.  Turning this off keeps thinking for
    # the opening turn — where the approach is actually decided — and drops it
    # for the rest of the loop, the final answer included.  That last part is
    # the cost: it trades answer deliberation for latency and a large token
    # saving, which is why it is a dial.  The default is the cheap side: a
    # deployment that wants per-tool-turn reasoning sets it explicitly.
    think_tool_turns = kwargs.get("think_tool_turns", False)
    # Fact-checking the finished answer (see verify.py).  On by default, and
    # split in two so that being careful and being quick stop competing.
    #
    # verify_timeout_s caps the part the user waits for: past it the draft is
    # final and the check carries on behind them.  verify_background is that
    # second stage — lookups and a real rewrite, cancelled the moment the user
    # asks something else — and it happens only when the caller passed a
    # background_verify to own the task, since a surface with no way to show a
    # late correction should not be spending tokens producing one.
    # verify_max_tool_turns applies to that background stage alone; the fast
    # one never calls a tool.
    verify_answers = kwargs.get("verify_answers", True)
    verify_max_tool_turns = max(0, _as_int(kwargs.get("verify_max_tool_turns", 2)))
    verify_timeout_s = max(0.0, _as_float(kwargs.get("verify_timeout_s", 2.0), 2.0))
    verify_background = kwargs.get("verify_background", True)
    background_verify = kwargs.get("background_verify", None)
    verify_trusted_domains = tuple(
        kwargs.get("verify_trusted_domains", None) or DEFAULT_TRUSTED_DOMAINS
    )

    images_bytes = _load_images(images, chat_ui, verbose)
    # The standing rules go to the system message, where they stay put across
    # requests; only the session context and the task ride in the user message.
    system_rules, task_instruction = split_instruction(instruction)
    # The learned context (Loop A recall, Loop B playbook) rides in the
    # volatile half, ahead of the task.  It comes off the run state,
    # which the caller populated; chat() does not go looking for it, so
    # a run at autonomy 0 or 1 sends exactly the bytes it always did.
    _run_state = kwargs.get("run_state", None)
    _learned_context = getattr(_run_state, "learned_context", "") or ""
    # The fast-path flag: the memory wiki answered this task, so the
    # answer the user is about to read is provisional until the deep
    # check confirms or corrects it.  Carried on the harness because the
    # fact-checker already holds that object.
    if harness is not None:
        harness.wiki_hit = bool(getattr(_run_state, "wiki_hit", False))
    messages = _build_messages(
        task_instruction,
        images_bytes,
        prompt_intro,
        kwargs.get("session_history", None),
        system_rules=system_rules,
        learned_context=_learned_context,
    )

    # Size the first read from the standing payload.  The client below is
    # built before the first API call, so this estimate — chars/4 over the
    # opening messages, plus the tool schemas the request will carry — is what
    # the first-read budget in _build_client_timeout scales on.  It is a floor
    # for queue+prefill, deliberately generous: a false stall costs the turn.
    _standing_chars = sum(
        len(m.get("content") or "") if isinstance(m, dict) else 0 for m in messages
    )
    _prompt_tokens_estimate = _standing_chars // 4 + len(tools) * 48

    api_key = _resolve_api_key(host, host_key)
    host = _normalize_openai_base_url(host)
    # Explicit positive timeout applies to the whole request; -1/None means no
    # overall limit but connect and per-chunk stall timeouts still apply (see
    # _build_client_timeout) so a wedged server can't hang the loop forever.
    is_ollama = _is_ollama_host(host)
    # The timeout is built before the first prompt exists, so the first-read
    # budget is sized from the standing payload estimate computed above.  It
    # is a floor for queue+prefill, not a per-chunk gap, and errs generous —
    # a false stall costs the whole turn.
    _first_read_est = _prompt_tokens_estimate
    if is_ollama:
        ollama_client = _create_ollama_client(
            host, api_key, timeout, stream, prompt_tokens=_first_read_est
        )
        _set_ollama_primary_key(api_key)
        client = None
    else:
        client = AsyncOpenAI(
            base_url=host,
            api_key=api_key,
            timeout=_build_client_timeout(timeout, stream, prompt_tokens=_first_read_est),
        )
        ollama_client = None

    # Resolve model: use explicit name if provided, otherwise auto-detect.
    if not model:
        _MODEL_RETRIES = 3
        for _attempt in range(1, _MODEL_RETRIES + 1):
            try:
                if is_ollama:
                    model = await _ollama_resolve_model_id(ollama_client, host)
                else:
                    model = await _resolve_model_id(client, host)
                break
            except Exception as e:
                _err = f"Failed to resolve model from {host} (attempt {_attempt}/{_MODEL_RETRIES}): {e}"
                logger.error(_err)
                _log_to_ui_or_verbose(_err, chat_ui, verbose, level="error")
                if _attempt < _MODEL_RETRIES:
                    await asyncio.sleep(min(2**_attempt, 10))
        if model is None:
            return None

    if chat_ui:
        chat_ui.model_name = model
        # The endpoint that actually answered, labelled for the footer.  Set
        # next to the model because both are per-run facts the UI prints; the
        # host itself is too long for that line and only useful in logs.
        chat_ui.provider_name = provider_label(host)
    _log_to_ui_or_verbose(f"Starting chat with model: {model}", chat_ui, verbose, level="info")

    # Query vLLM for the model's maximum context window if not provided in config.
    # Skip for OpenRouter and Ollama (neither exposes max_model_len via vLLM endpoint).
    if (
        max_context_tokens is None
        and "openrouter.ai" not in host
        and "api.openai.com" not in host
        and not is_ollama
    ):
        max_context_tokens = await _get_model_max_context(host, api_key, model)
        if max_context_tokens:
            _log_to_ui_or_verbose(
                f"Model max context: {max_context_tokens:,} tokens", chat_ui, verbose, level="info"
            )

    # Whether the window in force is still a request rather than a fact.  Only
    # the Ollama branch below can say yes; the reconcile block in the turn loop
    # is guarded by it, so it has to be bound on every path.
    _ollama_window_unconfirmed = False
    # Set when num_ctx came from the model's own metadata, which /api/ps must
    # not second-guess.
    _ollama_window_confirmed = False

    # Ollama: resolve the context window (num_ctx).  Ollama defaults num_ctx to
    # 2048, which silently truncates any response longer than ~prompt+2048 tokens
    # regardless of num_predict.  Use the explicit override if given, otherwise the
    # model's native window, capped to a sane ceiling so a huge-context model
    # doesn't try to allocate a giant KV cache and fail to load.
    if is_ollama:
        if num_ctx is None:
            # A window the caller named is a window Ollama has to be asked
            # for.  --max-context-tokens sets both keys in the config for
            # exactly this reason, but a caller that passes only
            # max_context_tokens (the API, a test, a script) would otherwise
            # have its prompts measured against 1M while Ollama allocated its
            # own default of 2048 — compaction accounting and the KV cache
            # would then describe two different servers.  num_ctx still wins
            # when it is set: it is the more specific knob.
            if max_context_tokens:
                num_ctx = max_context_tokens
            else:
                _native_ctx = await _get_ollama_max_context(ollama_client, model)
                # Ceiling keeps auto-sizing safe; raise serving.num_ctx to go
                # higher.  It follows DEFAULT_MAX_CONTEXT_TOKENS rather than a
                # number of its own: the window a run is accounted against and
                # the window Ollama is asked to allocate have to be the same
                # size, or a 1M default measures prompts against a window
                # Ollama never allocated.
                _ctx_ceiling = max(max_tokens * 2, DEFAULT_MAX_CONTEXT_TOKENS)
                if _native_ctx:
                    num_ctx = min(_native_ctx, _ctx_ceiling)
                    # The request is already inside the model's trained window,
                    # so there is nothing left for /api/ps to tell us.  It is
                    # worth having: measured on Ollama 0.34.4, a server whose
                    # OLLAMA_CONTEXT_LENGTH is 262144 reports 4096 from
                    # /api/ps for every request, whatever num_ctx was asked
                    # for.  Trusting that would account the run against 4096
                    # and compact at 3,686 tokens -- a fifth of the window the
                    # server really holds, on a prompt it answered happily.
                    _ollama_window_confirmed = True
                else:
                    num_ctx = _ctx_ceiling
        _log_to_ui_or_verbose(
            f"Ollama context window (num_ctx): {num_ctx:,} tokens", chat_ui, verbose, level="info"
        )
        # Keep compaction accounting consistent with the window Ollama allocates.
        if max_context_tokens is None:
            max_context_tokens = num_ctx
        # The window asked for is not always the window granted: Ollama clamps
        # ``num_ctx`` to the model's trained size without saying so, so the
        # figure above is a request, not a fact.  Check what was allocated once
        # the model is resident (after the first turn) and account for that
        # instead — see the reconcile block in the turn loop.
        #
        # Only when the request was a guess.  A window derived from the model's
        # own metadata is already clamped, and /api/ps is the less reliable of
        # the two: it reports the runner's per-request figure, which can sit far
        # below the window the server will actually accept.
        _ollama_window_unconfirmed = not _ollama_window_confirmed

    # Nothing knew the real window: no configured value, no CLI flag, and
    # either a provider that does not publish one or a query that failed.  An
    # assumed size beats None, which switched compaction and output clamping
    # off entirely and let the run walk into a context-length error instead.
    if max_context_tokens is None:
        max_context_tokens = DEFAULT_MAX_CONTEXT_TOKENS
        _log_to_ui_or_verbose(
            f"Model context window unknown; assuming "
            f"{DEFAULT_MAX_CONTEXT_TOKENS:,} tokens. Set "
            f"serving.max_context_tokens (or --max-context-tokens) for the "
            f"real size.",
            chat_ui,
            verbose,
            level="info",
        )

    # Both budgets are final here — the window has been asked for, guessed at,
    # or taken from config — so this is the first point the UI can name them.
    if chat_ui:
        chat_ui.set_token_budgets(
            max_output_tokens=max_tokens, max_context_tokens=max_context_tokens
        )

    # ── loop policy ─────────────────────────────────────────────────────────
    #
    # Every one of these is a ceiling on a way the loop can fail to terminate,
    # and every one is reachable from ``serving:`` in the config (see
    # SERVING_PASSTHROUGH in onit.py).  The default lives here, in the
    # signature's kwargs, so there is exactly one place each is defined — a
    # caller that does not set it does not mention it.
    #
    # Total turns before the loop gives up.  Disabled by default: a turn count
    # is not a measure of whether a task is going anywhere.  A real multi-file
    # task legitimately runs hundreds of turns, and capping it at a fixed
    # number stopped that work mid-step and handed back the half-sentence the
    # model had written before its next tool call — a wrong answer to a task
    # that was in fact progressing.  A ceiling that fires on healthy runs is
    # worse than no ceiling.
    #
    # What this costs: MAX_REPEATED_TOOL_CALLS is now the only thing bounding a
    # stuck run, and it keys on the tool name *and* byte-identical arguments,
    # so a model alternating between calls that differ by a page number or a
    # timestamp never trips it and never stops.  Set max_chat_iterations to a
    # positive number to put the turn ceiling back.
    #
    # A typo ("fifty") resolves to the same default, so it unbounds rather than
    # falling back to a cap — there is no safe cap to fall back to now.
    MAX_CHAT_ITERATIONS = _as_positive_or_disabled(
        kwargs.get("max_chat_iterations", -1), default=-1
    )
    MAX_REPEATED_TOOL_CALLS = kwargs.get("max_repeated_tool_calls", 30)
    MAX_API_RETRIES = kwargs.get("max_api_retries", 3)
    MAX_PLANNING_CONTINUATIONS = kwargs.get("max_planning_continuations", 2)
    # Compaction-transcript caps live at module level (MAX_TRANSCRIPT_*); the
    # builder is a module function and the caps are _compact_context params,
    # overridable per call for tests.
    # Max times to push past a content-free acknowledgment before accepting the
    # reply as-is.  Bounded low: a model that keeps acknowledging is stuck, and
    # looping on it burns the context that compaction just freed.
    MAX_ACK_CONTINUATIONS = kwargs.get("max_ack_continuations", 2)
    # Max times to break a verbatim repetition loop inside one turn before
    # accepting the trimmed reply.  Bounded low: a model that loops once will
    # loop again, and each attempt costs a full generation.
    MAX_REPETITION_CONTINUATIONS = kwargs.get("max_repetition_continuations", 2)
    # Max times to resume a final answer that was cut off by the output token
    # budget (finish_reason=length).  Each resume grants another max_tokens of
    # output, so this bounds a very long answer at ~(N+1)*max_tokens tokens.
    MAX_FINAL_CONTINUATIONS = kwargs.get("max_final_continuations", 3)
    # Max *consecutive* resumes that added nothing (empty or byte-identical
    # reply) before the run stops on the stall warning instead of spending the
    # remaining resume budget on copies of text already on screen.  One stall
    # is retried — a hiccup turn must not end the answer mid-sentence — a
    # second in a row is a model that cannot continue from the prefix.
    MAX_FINAL_STALLS = max(0, _as_int(kwargs.get("max_final_stalls", 1)))
    # Max times to convert a repeated-call bail into a strategy-change prompt
    # instead of ending the run.  Bounded low, like every recovery budget: the
    # first bail is information ("this exact call keeps returning the same
    # thing"), the second is a warning, and a model that re-loops after both
    # has proven the recovery does not work — the run should then end on the
    # guard's own actionable message rather than burn turns restating it.
    MAX_REPEAT_RECOVERIES = max(0, _as_int(kwargs.get("max_repeat_recoveries", 2)))
    # Max times to hand the tools back to a model that answered a harness
    # nudge by saying the task is unfinished instead of answering.  Bounded
    # low, like every recovery budget: the first argument is information ("I
    # still need to edit the file"), a model that argues again after being
    # handed its tools back has said its piece, and the reply is then returned
    # as-is rather than loop on the same argument.
    MAX_NUDGE_DECLINE_RECOVERIES = max(0, _as_int(kwargs.get("max_nudge_decline_recoveries", 1)))
    # Continuation token budget: thinking models can emit thousands of reasoning tokens
    # before the tool-call JSON, so give them the full max_tokens when think=True.
    # Without thinking, 512 is still enough for any tool-call JSON payload.
    CONTINUATION_MAX_TOKENS = max_tokens if think else 512

    # Compaction threshold: fire early enough that prompt_tokens + max_tokens still fits
    # within the context window after new messages are added (tool results, etc.).
    # Reserve max_tokens output budget + 5% of the window as a safety buffer.
    #
    # A function of the window rather than a number computed once, because the
    # window can still change below: Ollama may allocate less than it was asked
    # for, and a threshold fixed against the request would then describe a
    # window the server never created.  See the reconcile block after the first
    # turn.
    def _compact_threshold(window: Optional) -> float:
        if not window:
            return 0.90
        _reserved = max_tokens + int(window * 0.05)
        return min(0.90, max(0.50, 1.0 - _reserved / window))

    CONTEXT_COMPACT_THRESHOLD = _compact_threshold(max_context_tokens)
    # Everything about this run that changes while it runs — turn number, what
    # has been called, how much of each budget is spent, the answer text carried
    # between turns.  See state.py.
    #
    # Caller-owned and mutated in place, exactly like the metrics sink above and
    # for the same reason: this loop returns from a dozen places, so a summary
    # built on the way out would be missing from most of them.  A caller that
    # passes one reads what the run did after it returns, including after the
    # returns that report a failure — and a test can construct "twenty turns in,
    # planning budget spent" and assert on the next decision without driving the
    # twenty turns.  Absent, the loop makes its own and behaves as it always did.
    state: RunState = kwargs.get("run_state") or RunState()
    # The one field whose opening value the state object cannot know.  A caller
    # that set it deliberately keeps it.
    if state.active_max_tokens is None:
        state.active_max_tokens = max_tokens

    async def _compact(msgs: list) -> list:
        """Compact the conversation, timing it.  Compaction is itself an LLM
        call, so its cost belongs in the telemetry rather than hidden inside
        whichever turn happened to trigger it.

        Incremental: the summary from the previous compaction and the count of
        messages it covered live in ``state``, so this call only summarizes
        the delta.  The marker returned on the compacted message carries the
        new summary and cursor back; it is stripped before the next API call.
        """
        _t0 = time.monotonic()
        out = await _compact_context(
            msgs,
            ollama_client if is_ollama else client,
            model,
            max_tokens,
            chat_ui,
            verbose,
            is_ollama=is_ollama,
            is_openai=_is_openai_host(host),
            instruction=task_instruction,
            harness_note=COMPACTION_NOTICE if harness.enabled else "",
            prior_summary=state.compaction_summary,
            summarized_upto=state.compaction_summarized_upto,
        )
        _m.add_compaction(time.monotonic() - _t0)
        harness.observe(compactions=harness.compactions + 1)
        _marker = None
        if out and isinstance(out[-1], dict):
            _marker = out[-1].pop("_compaction", None)
        if _marker:
            state.compaction_summary = _marker.get("summary", "")
            state.compaction_summarized_upto = int(_marker.get("summarized_upto", 0))
        else:
            # Full fallback path (summarizer failed, or an unexpected shape):
            # forget the cursor so the next compaction re-reads everything
            # rather than trusting a summary it cannot account for.
            state.compaction_summary = ""
            state.compaction_summarized_upto = 0
        return out

    fact_checker = _FactChecker(
        tools=tools,
        tool_registry=tool_registry,
        harness=harness,
        metrics=_m,
        host=host,
        model=model,
        is_ollama=is_ollama,
        num_ctx=num_ctx,
        client=client,
        ollama_client=ollama_client,
        timeout=timeout,
        data_path=data_path,
        session_id=session_id,
        chat_ui=chat_ui,
        verbose=verbose,
        max_tokens=max_tokens,
        max_repeated_tool_calls=MAX_REPEATED_TOOL_CALLS,
        task_instruction=task_instruction,
        verify_answers=verify_answers,
        verify_background=verify_background,
        background_verify=background_verify,
        verify_max_tool_turns=verify_max_tool_turns,
        verify_timeout_s=verify_timeout_s,
        verify_trusted_domains=verify_trusted_domains,
    )

    # The answer-or-nothing retry: set for the next turn only, and spent once
    # per task.  Per-task rather than per-session, because a task that ends
    # having used it has ended — nothing carries the flag forward.
    _no_think_next = False
    _no_think_retries = 0

    caller = _ModelCaller(
        host=host,
        model=model,
        is_ollama=is_ollama,
        num_ctx=num_ctx,
        client=client,
        ollama_client=ollama_client,
        tools=tools,
        stream=stream,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
        max_context_tokens=max_context_tokens,
        max_api_retries=MAX_API_RETRIES,
        chat_ui=chat_ui,
        verbose=verbose,
        metrics=_m,
        timeout=timeout,
    )

    while True:
        state.iteration_count += 1
        if MAX_CHAT_ITERATIONS > 0 and state.iteration_count > MAX_CHAT_ITERATIONS:
            # Distinct from the repeated-tool-call bail-out below, which used
            # to return this same sentence.  The two are different failures —
            # one is a model stuck on one call, the other a model making
            # progress too slowly to finish — and a log that cannot tell them
            # apart cannot be used to pick a better ceiling.
            _log_to_ui_or_verbose(
                f"Chat loop hit its turn limit ({MAX_CHAT_ITERATIONS} turns), stopping. "
                f"Raise serving.max_chat_iterations if this task legitimately needs more.",
                chat_ui,
                verbose,
                level="warning",
            )
            # add_log only fills a panel most runs never show, so on its own the
            # run just stops mid-thought with no stated reason.  Tell the UI as
            # well, so a stop the user is watching for is one they are told about.
            if chat_ui:
                chat_ui.show_turn_limit(MAX_CHAT_ITERATIONS)
            state.stop_reason = STOP_TURN_LIMIT
            _partial = state.final_answer_prefix or state.prose_before_tools
            if _partial.strip():
                # Work was done and some of it was written down; handing back
                # nothing would throw away an answer the user already watched
                # stream past.  But state.prose_before_tools is, by definition, a
                # sentence announcing a tool call that never ran ("Now let me
                # update X:") — returned bare it reads as a finished answer and
                # silently drops the task.  The note travels with the text so
                # every surface that stores or forwards it says so too.
                return _partial.rstrip() + (
                    f"\n\n⚠ I stopped after {MAX_CHAT_ITERATIONS} steps without finishing — "
                    "the text above is where the work got to, not a completed answer. "
                    "Raise serving.max_chat_iterations, or break the task into smaller pieces."
                )
            return (
                f"I stopped after {MAX_CHAT_ITERATIONS} steps without finishing 😅. "
                "Could you narrow the task, or break it into smaller pieces?"
            )

        # Forced compaction: previous response was truncated (finish_reason=length).
        # Compact unconditionally so the next call fits within the context window.
        if state.force_compact:
            state.force_compact = False
            _log_to_ui_or_verbose(
                "Compacting context after truncated response (finish_reason=length)...",
                chat_ui,
                verbose,
                level="warning",
            )
            messages = await _compact(messages)
            state.last_prompt_tokens = 0

        # Context compaction: check if the previous call used ≥90% of the context window.
        if state.last_prompt_tokens > 0 and max_context_tokens:
            usage_pct = state.last_prompt_tokens / max_context_tokens
            if chat_ui:
                chat_ui.set_context_usage(usage_pct * 100, max_context_tokens)
            if usage_pct >= CONTEXT_COMPACT_THRESHOLD:
                _log_to_ui_or_verbose(
                    f"Context at {usage_pct:.0%} ({state.last_prompt_tokens:,}/{max_context_tokens:,} tokens). Compacting...",
                    chat_ui,
                    verbose,
                    level="warning",
                )
                messages = await _compact(messages)
                state.last_prompt_tokens = 0

        _strip_old_images(messages)
        _decay_old_tool_results(messages, store=harness.results)  # noqa: F841 — return count unused on the normal path
        # What context_status answers with.  Read here, after the compaction
        # decisions above: a turn that just compacted has no token count until
        # the next response, and reporting the pre-compaction number would tell
        # the model its context is full moments after it was emptied.
        harness.observe(
            prompt_tokens=state.last_prompt_tokens,
            max_context_tokens=max_context_tokens,
            turns=state.iteration_count,
            tools_called=len(state.tool_call_history),
        )
        if chat_ui:
            # Prose written on a turn that follows tool calls is the answer
            # being written; the UI shows it as such rather than as one more
            # indistinguishable phase.
            chat_ui.set_turn_context(tools_run=len(state.tool_call_history))

        # Reasoning on the opening turn is the plan; on later turns it is spent
        # deciding which tool to call next.  See think_tool_turns.  The third
        # term is the answer-or-nothing retry below, and it lasts exactly one
        # turn: it is consumed here whether or not it was set.
        _turn_think = (
            think and (think_tool_turns or state.iteration_count == 1) and not _no_think_next
        )
        _no_think_next = False

        # Pre-call compaction: state.last_prompt_tokens is from the previous API call and may
        # underestimate the true prompt size after large tool results were appended.
        # If the estimated output budget is critically small, compact now rather than
        # letting the model hit finish_reason=length with an empty/tag-only response.
        if max_context_tokens and state.last_prompt_tokens > 0:
            _growth_buffer_pre = max(MAX_TOOL_RESPONSE // 2, 1024)
            _available_est = max_context_tokens - state.last_prompt_tokens - _growth_buffer_pre
            _min_useful_output = max(256, min(max_tokens // 4, 1024))
            if _available_est < _min_useful_output:
                _log_to_ui_or_verbose(
                    f"Estimated output budget ({max(_available_est, 0):,} tokens) is below "
                    f"minimum ({_min_useful_output:,}). Compacting context before API call...",
                    chat_ui,
                    verbose,
                    level="warning",
                )
                messages = await _compact(messages)
                state.last_prompt_tokens = 0

        turn = await caller.call_turn(messages, state, _turn_think)
        if turn is None:
            # Safety queue fired mid-call; exit without an answer.
            return None
        if turn.api_error is not None:
            # All retries exhausted.
            return None
        model = turn.model
        # The NotFoundError handler may have swapped in an auto-detected
        # fallback; subsequent turns must use it too.
        caller.model = model
        _content = turn.content
        _full_reasoning = turn.full_reasoning
        _full_content = turn.full_content
        _tool_calls = turn.tool_calls
        _finish_reason = turn.finish_reason
        _message_for_history = turn.message_for_history
        _completion_tokens = turn.completion_tokens
        _usage = turn.usage
        chat_completion = turn.chat_completion

        # Ollama clamps ``num_ctx`` to the model's trained window and says so
        # nowhere in the response: ask for 1M on a 262144-token model and the
        # request succeeds with a quarter of the window accounted for.  The
        # cost of not looking is the whole point of the accounting —
        # compaction would not fire until 90% of 1M while the server overflowed
        # at 262144.  /api/ps names the window that was really allocated, so
        # after the first turn (the model is resident by then) take the smaller
        # of the two and re-derive everything that was computed from the
        # request.
        if is_ollama and _ollama_window_unconfirmed:
            _ollama_window_unconfirmed = False
            _allocated_ctx = await _get_ollama_allocated_context(ollama_client, model)
            if _allocated_ctx and max_context_tokens and _allocated_ctx < max_context_tokens:
                _log_to_ui_or_verbose(
                    f"Ollama allocated {_allocated_ctx:,} tokens of context, not the "
                    f"{max_context_tokens:,} requested; accounting for {_allocated_ctx:,}.",
                    chat_ui,
                    verbose,
                    level="warning",
                )
                max_context_tokens = _allocated_ctx
                caller.max_context_tokens = _allocated_ctx
                CONTEXT_COMPACT_THRESHOLD = _compact_threshold(max_context_tokens)
                if chat_ui:
                    chat_ui.set_token_budgets(
                        max_output_tokens=max_tokens, max_context_tokens=max_context_tokens
                    )
                    if state.last_prompt_tokens > 0:
                        chat_ui.set_context_usage(
                            state.last_prompt_tokens / max_context_tokens * 100,
                            max_context_tokens,
                        )

        tool_calls = _tool_calls
        if tool_calls is None or len(tool_calls) == 0:
            # No structured tool calls -- check for raw JSON tool calls in content
            _t_tools = time.monotonic()
            _tool_log: list = []
            should_continue, bail = await _handle_raw_tool_call(
                _content,
                tool_registry,
                timeout,
                data_path,
                chat_ui,
                verbose,
                messages,
                state.tool_call_history,
                MAX_REPEATED_TOOL_CALLS,
                session_id=session_id,
                tool_log=_tool_log,
                harness=harness,
            )
            if should_continue or bail:
                # A tool ran; its name was parsed out of the content inside the
                # handler, so record it under the shape it arrived in.
                _m.add_tools(["<raw tool call>"], time.monotonic() - _t_tools, runs=_tool_log)
            if bail:
                # Same recovery as the structured path below: a bail is a
                # verdict on the loop, not on the task, and the first one
                # becomes a strategy-change prompt.
                if state.repeat_recovery_count < MAX_REPEAT_RECOVERIES:
                    state.repeat_recovery_count += 1
                    _trim_repeat_streak(state.tool_call_history)
                    _log_to_ui_or_verbose(
                        f"Repeated tool call loop stopped; recovering "
                        f"{state.repeat_recovery_count}/{MAX_REPEAT_RECOVERIES}"
                        " — asking the model to change strategy.",
                        chat_ui,
                        verbose,
                        level="warning",
                        notify=True,
                    )
                    messages.append({"role": "user", "content": _REPEAT_RECOVERY_PROMPT})
                    continue
                state.stop_reason = STOP_REPEATED_TOOL_CALL
                return bail
            if should_continue:
                continue

            # Truncated final answer: the model produced plain-text output (not a
            # tool call) that stopped before the answer was finished.  Resume
            # generation from the partial text so the user gets the complete
            # response, stitching the pieces together.  Compaction would be wrong
            # here — there is context room to spare; the answer simply ran out of
            # output budget — and it would summarize away the exact partial text
            # we need to continue from.
            #
            # Two ways to arrive: the honest one, finish_reason=length, and the
            # one no field reports.  A host whose reasoning parser swallows the
            # tail of an answer closes the stream with "stop" and a token count
            # that does not match the text, and the only trace left is a sentence
            # that ends mid-word — see _looks_incomplete.
            _partial = _extract_final_response(_content, _full_reasoning, _full_content)
            # Verbatim degeneration inside this one turn: the model re-emitted a
            # short span until the budget ran out.  Every other guard counts
            # turns or tool calls, so this is the only one that can see it, and
            # it has to run before the resume logic below — a loop is not a
            # truncated answer, and resuming one just generates more of it.
            _repeat_period, _repeat_copies, _ = _repetition_span(_partial)
            # The sentence-level fallback: a loop whose unit is long relative
            # to the reply never reaches the copy count the periodicity scan
            # requires — two copies of a 118-character unit are invisible to
            # it.  See _sentence_loop_span for why this second detector exists.
            if not _repeat_period:
                _sent_window, _sent_copies, _sent_first = _sentence_loop_span(_partial)
                if _sent_window and _sent_copies >= 2:
                    _repeat_period, _repeat_copies = _sent_window, _sent_copies
                    _sent_loop = True
                else:
                    _sent_loop = False
            else:
                _sent_loop = False
            if (
                _repeat_period
                and state.repetition_continuation_count < MAX_REPETITION_CONTINUATIONS
            ):
                state.repetition_continuation_count += 1
                _trimmed = (
                    _trim_sentence_loop(_partial) if _sent_loop else _trim_repetition(_partial)
                )
                state.force_compact = False
                state.active_max_tokens = max_tokens
                _log_to_ui_or_verbose(
                    f"Model repeated the same text {_repeat_copies} times "
                    f"(continuation {state.repetition_continuation_count}/"
                    f"{MAX_REPETITION_CONTINUATIONS}); asking it to continue.",
                    chat_ui,
                    verbose,
                    level="info",
                    notify=True,
                )
                if _trimmed.strip():
                    messages.append({"role": "assistant", "content": _trimmed})
                messages.append({"role": "user", "content": _REPETITION_CONTINUATION_PROMPT})
                continue
            # Judged on the whole answer so far, not on this piece: a resumed
            # turn opens mid-sentence by design, and a continuation that closes
            # a bold marker opened before the cut would otherwise read as one
            # more unclosed pair and resume forever.
            # The third way in, and the one the text above cannot show: usage
            # reports thousands of tokens that neither the answer nor the
            # thinking contains.  A sentence can end mid-word and still close
            # every bracket it opened, so the arithmetic catches cuts that
            # _looks_incomplete has no evidence for.
            _swallowed = _output_unaccounted(
                _completion_tokens, _full_content or _content or "", _full_reasoning
            )
            # The answer as the user would see it with this turn stitched on,
            # repeated text dropped.  Both the "is it still cut off?" question
            # and the "did resuming achieve anything?" one are asked of this.
            _stitched = _stitch_continuation(state.final_answer_prefix, _partial)
            # An empty reply while a partial answer is pending is a failed
            # resume, not a finished one: with finish_reason="stop", no usage
            # and no unclosed pair there is no other evidence, and without
            # this the empty turn fell through every guard and was handed
            # back as the final answer — the run "completing" with "".
            _empty_resume = not _partial.strip() and bool(state.final_answer_prefix)
            # A stalled resume is evidence of its own: the model was asked to
            # continue from the prefix and came back with nothing new.  That
            # is not an answer finishing — it is the resume failing — and
            # with finish_reason="stop" and no usage it is the only evidence
            # there is.  Without it the stall fell through to the
            # final-answer return and the run ended mid-sentence.
            _stalled = bool(state.final_answer_prefix) and len(_stitched) <= len(
                state.final_answer_prefix
            )
            _cut_short = (
                _finish_reason in ("length", "error")
                or _looks_incomplete(_stitched)
                or _swallowed
                or _empty_resume
                or _stalled
                # A think opener the host never saw closed: the tail was
                # reasoning, or a quoted template opener the host took for
                # real (see _ends_with_unclosed_think).  Judged on the turn
                # itself -- the extraction above has already cut the opener
                # out of the answer, so the stitched text cannot show it.
                or _ends_with_unclosed_think(_full_content or _content or "")
            )
            # Two turns that look truncated but that resuming cannot mend, and
            # that resuming actively makes worse — each pass costs a full
            # generation and adds another copy of text already on screen.
            _thinking_only = _is_reasoning_only(_content, _full_reasoning, _full_content)
            # A resume that added nothing: the reply was empty, or it repeated
            # text the prefix already holds.  One such turn is a hiccup — the
            # model may continue cleanly on the next ask — but it must not end
            # the run while resume budget remains, which is what handing it
            # back as the final answer did.  Counted, not fatal: see the
            # stall retry below.
            if _stalled:
                state.final_stall_count += 1
            elif _partial.strip():
                # Progress resets the count: the stall budget is for
                # consecutive no-ops, not for the lifetime of the run.
                state.final_stall_count = 0
            if (
                _cut_short
                and not _thinking_only
                and not _stalled
                and state.final_continuation_count < MAX_FINAL_CONTINUATIONS
            ):
                state.final_continuation_count += 1
                state.force_compact = False  # don't discard the partial answer
                # A planning continuation earlier in the run may have capped the
                # budget; resuming an answer under that cap truncates it again.
                state.active_max_tokens = max_tokens
                state.final_answer_prefix = _stitched
                if _partial.strip():
                    # An empty partial in the history is a turn that said
                    # nothing; the continuation prompt reads as the whole ask.
                    messages.append({"role": "assistant", "content": _partial})
                messages.append({"role": "user", "content": _FINAL_CONTINUATION_PROMPT})
                if _finish_reason == "length":
                    _why = "finish_reason=length"
                elif _finish_reason == "error":
                    _why = "the stream ended without the host's verdict (connection dropped)"
                elif _swallowed:
                    _why = (
                        f"finish_reason={_finish_reason}, {_completion_tokens:,} "
                        "tokens generated but never received"
                    )
                else:
                    _why = f"finish_reason={_finish_reason}, text ends mid-sentence"
                _log_to_ui_or_verbose(
                    f"Final response truncated ({_why}); resuming "
                    f"({state.final_continuation_count}/{MAX_FINAL_CONTINUATIONS})...",
                    chat_ui,
                    verbose,
                    level="info",
                    notify=True,
                )
                continue
            if (
                _cut_short
                and not _thinking_only
                and _stalled
                and state.final_stall_count <= MAX_FINAL_STALLS
                and state.final_continuation_count < MAX_FINAL_CONTINUATIONS
            ):
                # The resume came back empty or as a copy of the prefix.  One
                # retry with the same continuation prompt, still inside the
                # resume budget: a hiccup turn (a host that dropped the body,
                # a thinking model that answered in the wrong field) costs one
                # attempt instead of the whole answer.  The stall counter
                # bounds it — a second consecutive no-op ends the run below —
                # so a model that cannot continue from the prefix is not
                # handed the remaining budget to burn on copies.
                state.final_continuation_count += 1
                state.force_compact = False
                state.active_max_tokens = max_tokens
                messages.append({"role": "user", "content": _FINAL_CONTINUATION_PROMPT})
                _log_to_ui_or_verbose(
                    f"Resume added nothing (stall {state.final_stall_count}/"
                    f"{MAX_FINAL_STALLS}); asking once more "
                    f"({state.final_continuation_count}/{MAX_FINAL_CONTINUATIONS})...",
                    chat_ui,
                    verbose,
                    level="info",
                    notify=True,
                )
                continue
            if _thinking_only and _no_think_retries < 1:
                # The turn produced thinking and no answer.  Resuming it as a
                # cut-off answer is what _is_reasoning_only exists to prevent —
                # the model thinks the same thoughts again and the user reads
                # the same paragraph twice.  Asking again with thinking *off*
                # is a different move and does not have that failure: the first
                # token the model is allowed to write is the answer.
                #
                # One attempt, and the reasoning is kept in the history so the
                # answer is written from the work already done rather than from
                # nothing.  If it comes back empty too, the fallback below still
                # hands the thinking over — this only ever adds an answer.
                _no_think_retries += 1
                _no_think_next = True
                state.force_compact = False
                state.active_max_tokens = max_tokens
                _reasoning_note = (_full_reasoning or "").strip()
                if _reasoning_note:
                    messages.append({"role": "assistant", "content": _reasoning_note})
                # Tools-aware retry: a run that has tools is mid-task, and an
                # answer-only prompt forbids exactly the move its thinking was
                # leading to.  The act prompt leaves both doors open — call the
                # next tool, or answer if the work is done.  Without tools the
                # "call a tool" half is vacuous and the plain retry is right.
                messages.append(
                    {
                        "role": "user",
                        "content": (_NO_THINK_ACT_PROMPT if tools else _NO_THINK_RETRY_PROMPT),
                    }
                )
                _log_to_ui_or_verbose(
                    (
                        "The model reasoned but never wrote an answer; asking "
                        "once more with thinking switched off — it may act or "
                        "answer..."
                        if tools
                        else "The model reasoned but never wrote an answer; asking once "
                        "more with thinking switched off..."
                    ),
                    chat_ui,
                    verbose,
                    level="info",
                    notify=True,
                )
                continue
            if _cut_short:
                # No resume, or no more of them.  The answer that follows stops
                # mid-thought and the run has no way to finish it — say so, and
                # say which of the reasons it was, rather than let it read
                # as a complete reply.  Budget first: a run that has spent its
                # resumes stopped for that reason whatever else is also true.
                # The stop reason records the truncation either way: a session
                # resumed after this must not read the partial as a finished
                # reply (see STOP_TRUNCATED).
                state.stop_reason = STOP_TRUNCATED
                if state.final_continuation_count >= MAX_FINAL_CONTINUATIONS:
                    _stop_why = (
                        f"Answer is still incomplete after {MAX_FINAL_CONTINUATIONS} "
                        "resume attempts — it may stop mid-sentence."
                    )
                elif _thinking_only:
                    _stop_why = (
                        "The model spent its whole output budget thinking and never "
                        "wrote an answer; its thinking is below. Raise max_tokens, or "
                        "turn thinking off for this task."
                    )
                else:
                    _stop_why = (
                        "The resumed reply added nothing the answer did not already "
                        "have, so the run stopped rather than spend more attempts "
                        "repeating it — the answer may stop mid-sentence."
                    )
                _log_to_ui_or_verbose(
                    _stop_why,
                    chat_ui,
                    verbose,
                    level="warning",
                    notify=True,
                )

            # Detect planning responses: the model announced intent ("Let me create X")
            # but stopped without calling any tools.  Inject a concrete JSON-format
            # continuation prompt and cap tokens to limit time waste on stuck models.
            # Skip when finish_reason=length: a token-truncated response is not a plan —
            # "Let me" appearing mid-response would cause a false positive continuation loop.
            if (
                tools
                and tool_registry
                and _finish_reason not in ("length", "error")
                and _is_planning_response(_content)
                and state.planning_continuation_count < MAX_PLANNING_CONTINUATIONS
            ):
                state.planning_continuation_count += 1
                state.force_tool_call = True
                state.active_max_tokens = CONTINUATION_MAX_TOKENS
                _log_to_ui_or_verbose(
                    f"Model announced a plan without calling tools (continuation "
                    f"{state.planning_continuation_count}/{MAX_PLANNING_CONTINUATIONS}, "
                    f"capping tokens={CONTINUATION_MAX_TOKENS}).",
                    chat_ui,
                    verbose,
                    level="info",
                )
                continuation_prompt = _build_planning_continuation_prompt(
                    tool_registry, state.planning_continuation_count, task_instruction
                )
                messages.append({"role": "assistant", "content": _content})
                messages.append({"role": "user", "content": continuation_prompt})
                continue

            # Continuations exhausted — model cannot call tools
            if (
                tools
                and tool_registry
                and _finish_reason not in ("length", "error")
                and _is_planning_response(_content)
                and state.planning_continuation_count >= MAX_PLANNING_CONTINUATIONS
            ):
                _log_to_ui_or_verbose(
                    f"Model ({model}) failed to call tools after "
                    f"{MAX_PLANNING_CONTINUATIONS} continuation attempts. "
                    "It may not support agentic tool use.",
                    chat_ui,
                    verbose,
                    level="warning",
                )
                state.stop_reason = STOP_PLANNING_EXHAUSTED
                return (
                    f"This model ({model}) was unable to complete the task — it repeatedly "
                    f"described a plan but did not call any tools after "
                    f"{MAX_PLANNING_CONTINUATIONS} attempts. "
                    "Try a model with stronger tool-calling support "
                    "(e.g. qwen3, mistral-nemo, llama3.1, deepseek-r1)."
                )

            # Content-free acknowledgment, or commentary on the prompt itself:
            # the model answered a compaction or continuation prompt with filler
            # instead of resuming work.  Handing that back would end the task on a
            # non-answer, so nudge it once.  Both share one budget — a model doing
            # either is stuck the same way.
            _is_ack = _is_acknowledgment_response(_content)
            _is_meta = _is_meta_commentary_response(_content)
            # Third test, and the one that does not depend on knowing the
            # wording in advance: the reply carries nothing the prompt did not
            # already state.  data_path goes in because the session directory is
            # the metadata most often read back.
            _is_empty = (
                not _is_ack
                and not _is_meta
                and _is_answering_a_nudge(messages)
                and _is_content_free_response(_content, data_path)
            )
            if (
                _finish_reason not in ("length", "error")
                and (_is_ack or _is_meta or _is_empty)
                and state.ack_continuation_count < MAX_ACK_CONTINUATIONS
            ):
                state.ack_continuation_count += 1
                _what = (
                    "acknowledged"
                    if _is_ack
                    else "commented on the prompt"
                    if _is_meta
                    else "replied with nothing the prompt did not supply"
                )
                _log_to_ui_or_verbose(
                    f"Model {_what} instead of resuming the task (continuation "
                    f"{state.ack_continuation_count}/{MAX_ACK_CONTINUATIONS}).",
                    chat_ui,
                    verbose,
                    level="info",
                )
                messages.append({"role": "assistant", "content": _content})
                messages.append({"role": "user", "content": _ACK_CONTINUATION_PROMPT})
                continue

            state.force_tool_call = False
            state.active_max_tokens = max_tokens
            _final = _extract_final_response(_content, _full_reasoning, _full_content)
            # Stitch on any text from earlier turns that were truncated and
            # resumed, dropping whatever this turn repeated of them.
            if state.final_answer_prefix:
                _final = _stitch_continuation(state.final_answer_prefix, _final)

            # A declined nudge: the previous user turn was harness-written and
            # the reply answers it by stating the task is unfinished instead of
            # answering.  Handing that back ends the task on the model's own
            # "this is incomplete" — the exact failure the nudge budgets exist
            # to prevent — so the tools are handed back once and the run
            # continues.  Budgeted low like every recovery: a model that argues
            # a second time after being handed its tools back has said its
            # piece, and the reply is then returned as-is (it is at least an
            # honest account of where the work stands).
            if (
                _is_answering_a_nudge(messages)
                and _signals_pending_work(_final)
                and state.nudge_decline_count < MAX_NUDGE_DECLINE_RECOVERIES
            ):
                state.nudge_decline_count += 1
                state.force_compact = False
                state.active_max_tokens = max_tokens
                _log_to_ui_or_verbose(
                    "Model replied that the task is unfinished instead of "
                    f"answering; handing the tools back "
                    f"({state.nudge_decline_count}/"
                    f"{MAX_NUDGE_DECLINE_RECOVERIES})...",
                    chat_ui,
                    verbose,
                    level="info",
                    notify=True,
                )
                messages.append({"role": "assistant", "content": _content})
                messages.append({"role": "user", "content": _CONTINUATION_AFTER_NUDGE_PROMPT})
                continue

            # The loop budget is spent and the model is still looping.  Hand
            # back the first copy of the span rather than the whole thing: the
            # user asked for an answer, not for the loop.  The stop reason says
            # which failure this was, so it is not read as a finished answer.
            # Both detectors run — the periodicity scan for short-period loops,
            # the sentence scan for the two-copy long-unit loop neither the
            # scan cap nor the copy threshold can reach.
            _char_loop = _repetition_span(_final)[0]
            _sent_window, _sent_copies, _sent_first = _sentence_loop_span(_final)
            if _char_loop:
                _final = _trim_repetition(_final)
            elif _sent_window and _sent_copies >= 2:
                _final = _trim_sentence_loop(_final)
            if _char_loop or (_sent_window and _sent_copies >= 2):
                state.stop_reason = STOP_REPETITION_LOOP
                _log_to_ui_or_verbose(
                    "The model kept repeating the same text after "
                    f"{MAX_REPETITION_CONTINUATIONS} attempts; returning the "
                    "reply with the repetition trimmed.",
                    chat_ui,
                    verbose,
                    level="warning",
                    notify=True,
                )
            elif state.stop_reason != STOP_TRUNCATED:
                state.stop_reason = STOP_ANSWERED
            if not _final.strip() and state.final_answer_prefix.strip():
                # The last turn said nothing and the budget is spent.  The
                # partial answer the earlier turns wrote is all there is:
                # handing back "" would report the run as empty rather than
                # incomplete, and the prefix is answer text the user already
                # watched stream past.  The warning travels with it.
                _final = state.final_answer_prefix
                state.stop_reason = (
                    STOP_REPETITION_LOOP
                    if state.stop_reason == STOP_ANSWERED
                    else state.stop_reason
                )
                _log_to_ui_or_verbose(
                    "The final turn returned nothing; returning the answer "
                    "as written so far — it may stop mid-sentence.",
                    chat_ui,
                    verbose,
                    level="warning",
                    notify=True,
                )
            # The one exit that hands back an answer about the world.  Every
            # other return above is the loop reporting on itself — a limit hit,
            # a model that cannot call tools — and there is nothing in those to
            # check against evidence.
            return await fact_checker.fact_check(
                _recover_dropped_answer(_final, state.prose_before_tools), messages
            )

        # Keep the answer text written ahead of this tool call.  A model that
        # answers and then calls one last tool often signs off with "Done." —
        # the user already saw the real answer stream by, so don't lose it.
        _prose = _prose_alongside_tool_calls(_message_content(_message_for_history))
        if _prose and not _is_planning_response(_prose):
            state.prose_before_tools = _prose

        # Structured tool calls: execute them and loop back.
        # Reset force/token/planning flags — the model successfully called a tool.
        # A batch of nothing but no-ops does not clear the planning budget: that is
        # how a stuck model launders "echo ok" into another two continuations and
        # loops indefinitely.  The call still runs — it may be the model's own way
        # of orienting — it just doesn't count as progress.
        state.force_tool_call = False
        state.active_max_tokens = max_tokens
        _all_noop = all(
            _is_noop_tool_call(tc.function.name, _parse_tool_arguments(tc, verbose))
            for tc in tool_calls
        )
        if _all_noop:
            _log_to_ui_or_verbose(
                "Tool call does nothing (no-op shell command); keeping the "
                f"planning budget at {state.planning_continuation_count}/"
                f"{MAX_PLANNING_CONTINUATIONS}.",
                chat_ui,
                verbose,
                level="info",
            )
        else:
            # Only a call that did something counts as progress.  The ack budget
            # is reset on the same condition and for the same reason: a model
            # that acknowledges, runs "echo ok", then acknowledges again has not
            # advanced, and refreshing its budget here lets it do that forever.
            state.planning_continuation_count = 0
            state.ack_continuation_count = 0
            state.repetition_continuation_count = 0
        _t_tools = time.monotonic()
        _tool_log = []
        bail = await _handle_structured_tool_calls(
            tool_calls,
            _message_for_history,
            tool_registry,
            timeout,
            data_path,
            chat_ui,
            verbose,
            messages,
            state.tool_call_history,
            MAX_REPEATED_TOOL_CALLS,
            session_id=session_id,
            tool_log=_tool_log,
            harness=harness,
        )
        _m.add_tools(
            [tc.function.name for tc in tool_calls], time.monotonic() - _t_tools, runs=_tool_log
        )
        if bail:
            # A bail is a verdict on the loop, not on the task.  The first one
            # becomes a strategy-change prompt — the same recovery the
            # planning and repetition guards get — and the run continues; only
            # a model that re-loops after being told to change course ends the
            # run here, on the guard's own actionable message.  The streak is
            # trimmed with the recovery so the next call starts from a clean
            # count: leaving it would re-bail on the very next identical call
            # and the recovery turn would have bought nothing.
            if state.repeat_recovery_count < MAX_REPEAT_RECOVERIES:
                state.repeat_recovery_count += 1
                _trim_repeat_streak(state.tool_call_history)
                _log_to_ui_or_verbose(
                    f"Repeated tool call loop stopped ({bail[:80]}...); "
                    f"recovering {state.repeat_recovery_count}/"
                    f"{MAX_REPEAT_RECOVERIES} — asking the model to change "
                    "strategy.",
                    chat_ui,
                    verbose,
                    level="warning",
                    notify=True,
                )
                messages.append({"role": "user", "content": _REPEAT_RECOVERY_PROMPT})
                continue
            state.stop_reason = STOP_REPEATED_TOOL_CALL
            return bail
