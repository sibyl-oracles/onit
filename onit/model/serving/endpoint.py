"""Endpoint detection, clients, and per-endpoint metadata.

Which provider a host points at, the normalized base URLs, API-key
resolution and Ollama key rotation, the SDK clients, and the caches that
remember a model id / context window / thinking capability between calls.
Split out of chat.py in task 2.3 step 2; chat.py re-exports every moved
name, and the caches remain module-level so identity and lifetime are the
same as before.
"""
import asyncio
import importlib
import logging
import os
import re
import time
import types
import uuid

import httpx
from typing import Optional

from openai import AsyncOpenAI

from .balancer import is_ollama_host as _balancer_is_ollama_host
from .balancer import is_local_ollama_port


logger = logging.getLogger(__name__)

# Ollama's own error type, aliased so a refusal can be told apart from a
# transient failure on that path.  It is not an OpenAIError: without this
# import every Ollama error fell into the generic except Exception in
# _ModelCaller.call_turn, and the retry re-sent the identical payload.
try:
    from ollama import AsyncClient as OllamaAsyncClient
    from ollama import ResponseError as OllamaResponseError

    OLLAMA_SDK_AVAILABLE = True
except ImportError:
    OllamaAsyncClient = None
    OLLAMA_SDK_AVAILABLE = False
    OllamaResponseError = None



# The OpenAI SDK vendors a forked HTTP stack: recent releases ship ``httpx2``
# and ``httpcore2`` instead of depending on ``httpx`` directly, and the fork's
# exception classes are distinct types — ``httpx2.ReadTimeout`` is not
# ``httpx.ReadTimeout`` (different MRO, ``is`` comparison False).  The SDK's
# streaming iterator also lets transport errors escape *unwrapped*: a read
# timeout mid-stream surfaces as the raw fork exception, never as
# with no way to recover.
CONNECT_TIMEOUT = 30.0
STREAM_STALL_TIMEOUT = 300.0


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
