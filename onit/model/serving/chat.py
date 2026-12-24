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
import logging
import time
from openai import AsyncOpenAI
from typing import List, Optional, Any

from ...contract.protocol import ChatUIProtocol
from .verify import (
    DEFAULT_TRUSTED_DOMAINS,
)

from .harness import COMPACTION_NOTICE, HarnessTools

# Re-exported for backward compatibility: tests and learn/llm import these from chat.
from .messages import (  # noqa: F401
    HISTORY_DECAY_CHARS,
    HISTORY_KEEP_FULL,
    _REASONING_FIELDS,
    _THINK_BLOCK_RE,
    _adapt_messages_for_ollama,
    _build_messages,
    _ends_with_unclosed_think,
    _message_content,
    _ollama_image,
    _openai_responses_input,
    _reasoning_text,
    _responses_text_of,
    _strip_internal_keys,
    _strip_think_blocks,
    _trim_history,
)
from .interpreter import DEFAULT_CODE_TIMEOUT, DEFAULT_SUBAGENT_TIMEOUT, DEFAULT_TOOL_TIMEOUT

# Subagent nesting ceiling: a run at this depth offers no spawn_subagent, so
# a child of a child is structurally impossible rather than merely discouraged.
MAX_SUBAGENT_DEPTH = 2
# Default bound on spawn_subagent calls gathered in one parent turn.
MAX_CONCURRENT_SUBAGENTS = 4

# Re-exported for backward compatibility: tests and other modules import these
# from chat.  Task 2.3 moved the tool-dispatch machinery into tools_exec.py.
from .tools_exec import (  # noqa: F401
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_THINK,
    MAX_TOOL_RESPONSE,
    MAX_TRANSCRIPT_CHARS,
    MAX_TRANSCRIPT_MENTIONS,
    MAX_TRANSCRIPT_MESSAGES,
    APPROVAL_TIMEOUT,
    TOOL_RESPONSE_BUDGETS,
    TOOL_RESULT_DECAY_CHARS,
    TOOL_RESULT_KEEP_FULL,
    TOOL_RESULT_STORED_DECAY_CHARS,
    _READ_ONLY_TOOLS,
    _TRANSPORT_TIMEOUT_ERRORS,
    _adapt_ollama_tool_calls,
    _collect_read_timeout_errors,
    _decay_old_tool_results,
    _drain_stream,
    _execute_tool,
    _execute_tools_in_parallel,
    _extract_base64_file,
    _handle_raw_tool_call,
    _handle_structured_tool_calls,
    _known_tool_name,
    _load_images,
    _log_to_ui_or_verbose,
    _looks_like_raw_tool_call,
    _ollama_process_streaming_response,
    _parse_commands_format,
    _parse_tool_arguments,
    _parse_tool_call_from_content,
    _parse_truncated_tool_call,
    _post_think_text,
    _process_responses_streaming_response,
    _process_streaming_response,
    _prose_alongside_tool_calls,
    _repair_json_quotes,
    _resolve_approval,
    _run_approved,
    _same_question,
    _resolve_sandbox_download_locally,
    _responses_events,
    _responses_finish_reason,
    _RESPONSES_STREAM_DEAD,
    _DECAY_MARKER,
    _REPEAT_STEER_AFTER,
    _REPEAT_STREAK_BAIL,
    _step_summary,
    _strip_old_images,
    _top_level_json_spans,
    _trim_repeat_streak,
    _truncate_tool_response,
    _verify_content,
)

# Re-exported for backward compatibility: task 2.3 step 2 moved the metrics
# and value-coercion helpers into metrics.py; tests import them from here.
from .metrics import (  # noqa: F401
    TurnMetrics,
    _as_float,
    _as_int,
    _as_positive_or_disabled,
    decode_rate,
    format_token_footer,
    provider_label,
    summarize_metrics,
)

# Re-exported for backward compatibility: task 2.3 step 2 moved endpoint
# detection, clients, and per-endpoint caches into endpoint.py.  The caches
# are re-exported so tests and ui code mutating them via chat_mod still hit
# the same objects.
from .endpoint import (  # noqa: F401
    CONNECT_TIMEOUT,
    STREAM_STALL_TIMEOUT,
    _HTTPX_FOR_TIMEOUT,
    _build_client_timeout,
    _httpx_module,
    _MAX_CONTEXT_CACHE,
    _MODEL_ID_CACHE,
    _NEGATIVE_CACHE_TTL,
    _NO_OLLAMA_THINK,
    _NO_TEMPLATE_KWARGS,
    _NO_TEMPLATE_KWARGS_TTL,
    _OLLAMA_ALT_KEYS,
    _OLLAMA_CONTEXT_CACHE,
    _OLLAMA_HTTPX,
    _OLLAMA_KEY_INDEX,
    _OLLAMA_THINKING_CAPS,
    _OLLAMA_TRIM_WARNED,
    _TEMPLATE_KWARGS_REJECTED,
    _autodetect_fallback_model,
    _cache_get,
    _cache_put,
    _create_ollama_client,
    _get_model_max_context,
    _get_ollama_allocated_context,
    _get_ollama_max_context,
    _get_ollama_thinking_capability,
    _is_ollama_host,
    _is_openai_host,
    _is_openai_reasoning_model,
    _is_openai_responses_model,
    _is_parameter_rejection,
    _normalize_ollama_base_url,
    _normalize_openai_base_url,
    _ollama_client_for_current_key,
    _ollama_error_types,
    _ollama_httpx_module,
    _ollama_keys,
    _ollama_model_matches,
    _ollama_resolve_model_id,
    _ollama_think_unsupported,
    _openai_responses_reasoning_effort,
    _openai_responses_result,
    _openai_responses_tools,
    _record_ollama_thinking_capability,
    _remember_ollama_think_unsupported,
    _resolve_api_key,
    _resolve_model_id,
    _rotate_ollama_key,
    _set_ollama_primary_key,
    _template_kwargs_unsupported,
    list_models,
    reset_endpoint_caches,
    reset_ollama_keys,
)

# Re-exported for backward compatibility: task 2.3 step 2 moved the
# response/text classifiers (planning, acknowledgment, nudge and meta
# commentary detectors, the streaming unifier, the continuation stitcher,
# and the in-turn repetition span) into response_analysis.py.
from .response_analysis import (  # noqa: F401
    _ABS_PATH_RE,
    _ACK_CONTINUATION_PROMPT,
    _ACK_MAX_CHARS,
    _ACK_PHRASES,
    _CONSEQUENTIAL_SHELL_CHARS,
    _CONTENT_FREE_MAX_CHARS,
    _CONTINUATION_AFTER_NUDGE_PROMPT,
    _CONTINUATION_TASK_MAX_CHARS,
    _FILE_TOOLS,
    _FILLER_WORDS,
    _FINAL_CONTINUATION_PROMPT,
    _HANDBACK_PHRASES,
    _LONG_REPEAT_UNIT,
    _MECHANICS_RE,
    _METADATA_PHRASES,
    _META_MAX_CHARS,
    _META_PHRASES,
    _MIN_REPEAT_CHARS,
    _MIN_REPEAT_COPIES,
    _MIN_REPEAT_UNIT,
    _NOOP_COMMANDS,
    _NO_ERRORS_RE,
    _NO_THINK_ACT_PROMPT,
    _NO_THINK_RETRY_PROMPT,
    _OVERLAP_PROBE,
    _PENDING_WORK_PHRASES,
    _PLANNING_COLON_MAX_CHARS,
    _PLANNING_LEADINS,
    _PLANNING_LEAD_MAX_CHARS,
    _PLANNING_PREFIXES,
    _RECONSTRUCTION_PHRASES,
    _REPEAT_RECOVERY_PROMPT,
    _REPEAT_WINDOW,
    _REPETITION_CONTINUATION_PROMPT,
    _SHELL_TASK_HINTS,
    _SHELL_TOOLS,
    _SHORT_REPEAT_COPIES,
    _STATUS_WORDS,
    _UUID_RE,
    _build_planning_continuation_prompt,
    _build_tool_example,
    _collapse_ws,
    _content_residue,
    _copies_required,
    _extract_final_response,
    _is_acknowledgment_response,
    _is_answering_a_nudge,
    _is_content_free_response,
    _is_meta_commentary_response,
    _is_noop_tool_call,
    _is_planning_response,
    _is_reasoning_only,
    _overlap_len,
    _repetition_span,
    _signals_pending_work,
    _stitch_continuation,
    _strip_planning_leadin,
    _unify_streaming_result,
)

# Re-exported for backward compatibility: task 2.3 step 2 moved the
# sentence-level loop detection, the trims, and the dropped-answer
# recovery into trimming.py.
from .trimming import (  # noqa: F401
    _SENT_LOOP_MIN_SENTENCES,
    _looks_incomplete,
    _output_unaccounted,
    _recover_dropped_answer,
    _sentence_loop_span,
    _split_sentences,
    _trim_repetition,
    _trim_sentence_loop,
)

# Re-exported for backward compatibility: task 2.3 step 2 moved the
# one-model-call machinery (_TurnResult, the three per-provider request
# builders, and _ModelCaller with its retry loop) into model_caller.py.
from .model_caller import (  # noqa: F401
    _cached_tokens_of,
    _ModelCaller,
    _TurnResult,
    _build_chat_completions_request,
    _build_ollama_request,
    _build_responses_request,
)

# Re-exported for backward compatibility: task 2.3 step 2 moved context
# compaction and answer verification (_compact_context, _FactChecker,
# _wiki_tool_available) into verifier.py.
from .verifier import (  # noqa: F401
    _FactChecker,
    _compact_context,
    _wiki_tool_available,
)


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

    # Subagents (docs/SUBAGENTS.md).  Built before the harness, which takes
    # the runner.  ``agent_depth`` is this run's nesting level: 0 for a
    # top-level run, 1 for a child of one.  The runner is a closure over this
    # call's own wiring, handed to the harness, which offers spawn_subagent
    # only while the ceiling allows another layer below — so a child cannot
    # spawn grandchildren, and a harness without a runner never offers the
    # tool at all.  One semaphore bounds the fan-out per run; a child gets
    # its own, so the parent's is not consumed by the children's calls.
    agent_depth = max(0, int(kwargs.get("agent_depth", 0) or 0))
    subagent_runner = None
    subagent_semaphore = None
    if tools and agent_depth < MAX_SUBAGENT_DEPTH:
        _subagent_model = kwargs.get("subagent_model", None)

        async def _subagent_runner(prompt, child_kwargs=None):
            child_kwargs = dict(child_kwargs or {})
            if child_kwargs.get("model") is None and _subagent_model:
                child_kwargs["model"] = _subagent_model
            # The child inherits this run's model rather than leaving it for
            # chat() to resolve.  ``model`` is the id the parent's own request
            # already used, so it is known to be served by this host; passing
            # None sent every child through the auto-detect path, which on an
            # Ollama cloud host can answer with a different (often larger and
            # slower) model than the parent is running -- and a child that
            # picks a slow model is a child that reaches its timeout while the
            # parent's own turns never did.
            return await chat(
                host=host,
                host_key=host_key,
                endpoint_name=endpoint_name,
                model=child_kwargs.get("model") or model,
                instruction=prompt,
                tool_registry=tool_registry,
                timeout=timeout,
                think=think,
                data_path=data_path,
                session_id=session_id,
                chat_ui=None,  # a silent run: no one is watching the child
                harness_tools=True,
                agent_depth=child_kwargs.get("agent_depth", agent_depth + 1),
                max_turns=child_kwargs.get("max_turns", None),
                max_context_tokens=max_context_tokens,
                num_ctx=num_ctx,
                # The child's own spawn budget, so a grandchild (where the
                # depth ceiling allows one) is not silently held to the
                # parent's tool timeout either.
                subagent_timeout=kwargs.get("subagent_timeout", DEFAULT_SUBAGENT_TIMEOUT),
                verbose=False,
            )

        subagent_runner = _subagent_runner
        subagent_semaphore = asyncio.Semaphore(
            max(1, int(kwargs.get("max_concurrent_subagents", MAX_CONCURRENT_SUBAGENTS)))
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
        # A subagent's budget, kept apart from the tool timeout on purpose: a
        # child is a whole nested run, and the run's ``timeout`` (often unset,
        # and 120s when it is not) is a per-request figure.  ``None`` lets the
        # harness apply DEFAULT_SUBAGENT_TIMEOUT; a config that names
        # ``subagent_timeout`` overrides it.
        subagent_timeout=_as_float(
            kwargs.get("subagent_timeout", DEFAULT_SUBAGENT_TIMEOUT),
            DEFAULT_SUBAGENT_TIMEOUT,
        ),
        approval_resolver=_harness_approval,
        config_data=kwargs.get("config_data") or None,
        subagent_runner=subagent_runner,
        agent_depth=agent_depth,
        subagent_semaphore=subagent_semaphore,
        on_subagent_counts=(
            chat_ui.set_subagent_counts
            if chat_ui is not None and hasattr(chat_ui, "set_subagent_counts")
            else None
        ),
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
    # A subagent run inherits this run's turn ceiling unless the spawn asked
    # for its own (the max_turns argument).  A child without one runs to the
    # same unbounded loop the parent does — bounded by the repeat guards, not
    # by a count — so a deep task delegated to a child cannot die earlier than
    # the same task run inline would.
    _inherited_max_turns = kwargs.get("max_turns", None)
    if _inherited_max_turns is not None and MAX_CHAT_ITERATIONS < 0:
        MAX_CHAT_ITERATIONS = int(_inherited_max_turns)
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
