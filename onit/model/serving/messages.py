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

Message shaping for the serving layer.

Everything that turns the loop's history into the per-provider payload, and
everything that reads the model's reply back out of whatever shape the host
put it in, lives here: history assembly with the prefix-cache contract, the
Ollama adaptation, the Responses-API projection, think-tag handling, and the
reasoning-field readers.  Extracted from chat.py so the request/response
normalization is one inspectable file; chat.py re-exports every name.
"""

import json
import re
from typing import Any

try:
    from ollama import Image as _ollama_Image
except ImportError:  # pragma: no cover - ollama optional at import time
    _ollama_Image = None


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


def _ollama_image(payload: str):
    """Wrap a base64 payload in the image type this client expects."""
    if _ollama_Image is not None:
        return _ollama_Image(value=payload)
    return payload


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
        if isinstance(msg, dict) and msg.get("role") == "tool":
            # The Ollama client's Message model has ``tool_name`` and no
            # ``name``/``tool_call_id`` fields, so it silently drops both
            # on a tool message (pydantic ignores unknown keys).  Servers
            # that validate tool messages then reject the request with
            # 500 "tool message has no name or call ID".  Rename here, at
            # the one place every Ollama request passes through.
            new_tool = {k: v for k, v in msg.items()
                        if k not in ("name", "tool_call_id")}
            if msg.get("name"):
                new_tool["tool_name"] = msg["name"]
            if isinstance(new_tool.get("content"), list):
                # Reuse the part-flattening below by falling through to
                # the generic path for the content, keeping tool_name.
                text_parts, images = [], []
                for part in new_tool["content"]:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(_strip_rich_markup(part.get("text", "")))
                    elif isinstance(part, dict) and part.get("type") == "image_url":
                        url = (part.get("image_url") or {}).get("url", "")
                        payload = url.split("base64,", 1)[1] if "base64," in url else url
                        if payload:
                            images.append(payload)
                    else:
                        text_parts.append(_strip_rich_markup(str(part)))
                new_tool["content"] = "\n".join(text_parts)
                if images:
                    new_tool["images"] = [_ollama_image(p) for p in images]
            elif isinstance(new_tool.get("content"), str):
                new_tool["content"] = _strip_rich_markup(new_tool["content"])
            adapted.append(new_tool)
            continue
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


def _message_content(message) -> str:
    """Read the content of a history message, dict or SDK object alike."""
    if isinstance(message, dict):
        return message.get("content") or ""
    return getattr(message, "content", None) or ""
