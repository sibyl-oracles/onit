"""One model call, with its retries.

The retry loop and its provider branches used to sit inside chat()'s
while-True body, 620 lines between the compaction decisions and the
answer handling.  As a class the run-stable inputs (clients, sampling
parameters, the tool payload) are the constructor signature, the per-turn
ones (messages, state, whether this turn thinks) are the method's, and
the handoff to the answer phase is the _TurnResult fields instead of a
dozen bare locals.  Also the three per-provider request builders.  Split
out of chat.py in task 2.3 step 2; chat.py re-exports every moved name.
"""

import asyncio
import dataclasses
import json
import logging
from typing import Any, Optional

import time
from openai import APITimeoutError, NotFoundError, OpenAIError

from .endpoint import (
    OllamaResponseError,
    _NO_TEMPLATE_KWARGS,
    _NO_TEMPLATE_KWARGS_TTL,
    _autodetect_fallback_model,
    _get_ollama_thinking_capability,
    _is_openai_host,
    _is_openai_reasoning_model,
    _is_openai_responses_model,
    _is_parameter_rejection,
    _ollama_client_for_current_key,
    _ollama_error_types,
    _ollama_think_unsupported,
    _openai_responses_result,
    _openai_responses_tools,
    _remember_ollama_think_unsupported,
    _rotate_ollama_key,
    _template_kwargs_unsupported,
)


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


from .messages import (
    _adapt_messages_for_ollama,
    _openai_responses_input,
    _reasoning_text,
    _strip_internal_keys,
)
from .tools_exec import (
    MAX_TOOL_RESPONSE,
    _TRANSPORT_TIMEOUT_ERRORS,
    _adapt_ollama_tool_calls,
    _decay_old_tool_results,
    _drain_stream,
    _log_to_ui_or_verbose,
    _looks_like_raw_tool_call,
    _ollama_process_streaming_response,
    _process_responses_streaming_response,
    _process_streaming_response,
    _prose_alongside_tool_calls,
    _step_summary,
)
from .response_analysis import _unify_streaming_result
from .retry import RetryPolicy
from .state import RunState

logger = logging.getLogger(__name__)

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
        # What the server has already refused, and what a timeout is still
        # owed: the sticky per-run memory behind every retry decision below.
        # The policy lives in retry.py so each rule is testable on its own;
        # the loop here only carries the mechanics.
        _retry = RetryPolicy(_turn_think)
        # The chat-completions response object, when that is the path taken.
        # The Responses and Ollama paths never assign it; the converged
        # end_api call below must not read it on those paths.
        chat_completion = None
        # The Responses path's usage object, same bargain in the other
        # direction: None until that path assigns it.
        _usage = None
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
                        responses_effort=_retry.responses_effort,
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
                    openai_strip_sampling=_retry.strip_sampling,
                    turn_think=_turn_think,
                )
                # Shared by the OpenAI and vLLM branches: the request goes
                # out here, after each branch has built its kwargs.  The
                # Ollama branch above already sent its own request and set
                # chat_completion itself.
                if not is_ollama:
                    if tools:  # and not images_bytes:  # vLLM doesn't support tools + images in the same message, so only include tools if no images are present
                        completion_kwargs["tools"] = tools
                        # Say parallel calls are allowed.  Omitting it let some
                        # servers (vLLM's OpenAI-compat layer among them) fall
                        # back to their default of False and force the model
                        # to emit one tool call per turn — serializing a batch
                        # of spawn_subagent calls the model did ask to run
                        # together (chat.py's _BATCH_OK_TOOLS partition then
                        # had nothing to run concurrently).
                        completion_kwargs["parallel_tool_calls"] = True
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
                        and not _retry.strip_reasoning
                        and _retry.send_reasoning_effort_none(
                            is_openai_host=_is_openai_host(host),
                            has_tools=bool(tools),
                            is_reasoning_model=_is_openai_reasoning_model(model),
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
                if not _retry.timeout_retry_left():
                    logger.warning("Timeout retry budget spent; failing this call.")
                    break
                _retry.spend_timeout_retry()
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
                    _retry.strip_sampling = True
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
                    _retry.effort_400 = True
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
                    _retry.strip_reasoning = True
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
                    _retry.downgrade_responses_effort()
                    logger.info(
                        "OpenAI refused reasoning effort (%s); retrying with effort %s.",
                        e,
                        _retry.responses_effort or "omitted",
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
                await asyncio.sleep(RetryPolicy.backoff_seconds(api_attempt))  # exponential backoff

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
