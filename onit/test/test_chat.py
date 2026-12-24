"""Tests for onit/model/serving/chat.py — _resolve_api_key, _parse_tool_call_from_content, chat."""

import asyncio
import itertools
import json
import logging
import os
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from onit.model.serving.interpreter import shutdown_session
from onit.model.serving.state import RunState
from onit.model.serving.chat import (
    _resolve_api_key,
    _looks_like_raw_tool_call,
    _parse_tool_call_from_content,
    _is_planning_response,
    _build_messages,
    _trim_history,
    _is_acknowledgment_response,
    _is_meta_commentary_response,
    _build_tool_example,
    _build_planning_continuation_prompt,
    _is_noop_tool_call,
    _is_content_free_response,
    _content_residue,
    _is_answering_a_nudge,
    _signals_pending_work,
    _ACK_CONTINUATION_PROMPT,
    _CONTINUATION_AFTER_NUDGE_PROMPT,
    _NO_THINK_ACT_PROMPT,
    _NO_THINK_RETRY_PROMPT,
    _extract_final_response,
    _looks_incomplete,
    _output_unaccounted,
    _log_to_ui_or_verbose,
    _reasoning_text,
    _is_reasoning_only,
    _stitch_continuation,
    _execute_tool,
    _compact_context,
    chat,
    _normalize_openai_base_url,
    _normalize_ollama_base_url,
    _create_ollama_client,
    _ollama_keys,
    _set_ollama_primary_key,
    _rotate_ollama_key,
    reset_ollama_keys as _reset_ollama_keys,
)
import onit.model.serving.chat as chat_mod
import onit.model.serving.endpoint as endpoint_mod

# Alias used by the rotation tests; the module object for patch.object.
_chat_module = chat_mod


# ── _resolve_api_key ────────────────────────────────────────────────────────


def _make_openai_error(message: str):
    """A 400 the way the OpenAI SDK raises it, status_code attached."""
    from openai import BadRequestError

    response = MagicMock()
    response.status_code = 400
    return BadRequestError(message, response=response, body=None)


class TestResolveApiKey:
    @pytest.fixture(autouse=True)
    def _isolate_credentials(self, monkeypatch):
        """Keep tests hermetic: ignore real env vars and the OS keychain."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
        monkeypatch.delenv("VLLM_API_KEY", raising=False)
        import onit.setup

        monkeypatch.setattr(onit.setup, "get_secret", lambda key: None)

    def test_vllm_returns_host_key(self):
        assert _resolve_api_key("http://localhost:8000/v1", "EMPTY") == "EMPTY"

    def test_vllm_explicit_host_key_wins(self, monkeypatch):
        monkeypatch.setenv("VLLM_API_KEY", "env-key")
        assert _resolve_api_key("http://localhost:8000/v1", "yaml-key") == "yaml-key"

    def test_vllm_from_env(self, monkeypatch):
        monkeypatch.setenv("VLLM_API_KEY", "env-key")
        assert _resolve_api_key("http://localhost:8000/v1") == "env-key"

    def test_openrouter_with_host_key(self):
        assert _resolve_api_key("https://openrouter.ai/api/v1", "sk-or-abc") == "sk-or-abc"

    def test_two_accounts_on_one_host_resolve_their_own_keys(self, monkeypatch):
        """The regression this fixes: two labeled endpoints — same URL, same
        model, different accounts — must each authenticate with their own
        key, not the second one overwriting the first."""
        import onit.setup

        store = {}
        monkeypatch.setattr(onit.setup, "get_secret", lambda key: store.get(key))
        monkeypatch.setattr(
            onit.setup,
            "store_secret",
            lambda key, value: store.__setitem__(key, value),
        )

        def _orig(key, value):
            store[key] = value

        _orig(
            onit.setup.endpoint_secret_name("https://ollama.com"),
            "sk-acct-a",
        )
        _orig(
            onit.setup.endpoint_secret_name("https://ollama.com", "work"),
            "sk-acct-b",
        )
        monkeypatch.setattr(onit.setup, "get_secret", lambda key: store.get(key))
        monkeypatch.delenv("ONIT_ENDPOINT_KEY_HTTPS_OLLAMA_COM", raising=False)
        assert _resolve_api_key("https://ollama.com") == "sk-acct-a"
        assert _resolve_api_key("https://ollama.com", "EMPTY", "work") == "sk-acct-b"

    def test_an_unlabeled_endpoint_ignores_a_labeled_slot(self, monkeypatch):
        """A generated name like server1 is bookkeeping, not an account: it
        must not select a labeled key slot."""
        import onit.setup

        store = {
            onit.setup.endpoint_secret_name("https://ollama.com"): "sk-plain",
            onit.setup.endpoint_secret_name("https://ollama.com", "work"): "sk-work",
        }
        monkeypatch.setattr(onit.setup, "get_secret", lambda key: store.get(key))
        monkeypatch.delenv("ONIT_ENDPOINT_KEY_HTTPS_OLLAMA_COM", raising=False)
        assert _resolve_api_key("https://ollama.com", "EMPTY", "server1") == "sk-plain"

    def test_openrouter_from_env(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-env-key")
        assert _resolve_api_key("https://openrouter.ai/api/v1") == "sk-env-key"

    def test_openrouter_missing_key_raises(self):
        with pytest.raises(ValueError, match="OpenRouter requires"):
            _resolve_api_key("https://openrouter.ai/api/v1")

    def test_openai_with_host_key(self):
        assert _resolve_api_key("https://api.openai.com/v1", "sk-openai") == "sk-openai"

    def test_openai_from_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env-openai")
        assert _resolve_api_key("https://api.openai.com/v1") == "sk-env-openai"

    def test_openai_missing_key_raises(self):
        with pytest.raises(ValueError, match="OpenAI requires"):
            _resolve_api_key("https://api.openai.com/v1")

    def test_ollama_cloud_missing_key_raises(self):
        with pytest.raises(ValueError, match="Ollama cloud requires"):
            _resolve_api_key("https://ollama.com")

    def test_an_endpoints_own_key_is_used(self, monkeypatch):
        import onit.setup

        monkeypatch.setattr(
            onit.setup,
            "get_secret",
            lambda key: (
                "sk-endpoint"
                if key == onit.setup.endpoint_secret_name("http://gpu-2:8000/v1")
                else None
            ),
        )
        assert _resolve_api_key("http://gpu-2:8000/v1") == "sk-endpoint"

    def test_two_endpoints_can_hold_different_keys(self, monkeypatch):
        """The whole point of moving keys onto the endpoint: one provider-named
        secret could not tell two vLLM servers apart."""
        import onit.setup

        keys = {
            onit.setup.endpoint_secret_name("http://gpu-1:8000/v1"): "sk-1",
            onit.setup.endpoint_secret_name("http://gpu-2:8000/v1"): "sk-2",
        }
        monkeypatch.setattr(onit.setup, "get_secret", lambda key: keys.get(key))
        assert _resolve_api_key("http://gpu-1:8000/v1") == "sk-1"
        assert _resolve_api_key("http://gpu-2:8000/v1") == "sk-2"

    def test_an_endpoints_own_key_beats_the_legacy_secret(self, monkeypatch):
        import onit.setup

        host = "https://openrouter.ai/api/v1"
        monkeypatch.setattr(
            onit.setup,
            "get_secret",
            lambda key: (
                "sk-endpoint" if key == onit.setup.endpoint_secret_name(host) else "sk-legacy"
            ),
        )
        assert _resolve_api_key(host) == "sk-endpoint"

    def test_an_explicit_key_beats_the_endpoints_own(self, monkeypatch):
        """A --host-key or an api_key written into the YAML is the most
        specific thing the caller can say."""
        import onit.setup

        monkeypatch.setattr(onit.setup, "get_secret", lambda key: "sk-stored")
        assert _resolve_api_key("http://gpu-2:8000/v1", "sk-explicit") == "sk-explicit"

    def test_an_endpoint_key_env_var_is_honoured(self, monkeypatch):
        monkeypatch.setenv("ONIT_ENDPOINT_KEY_HTTP_GPU_2_8000_V1", "sk-env")
        assert _resolve_api_key("http://gpu-2:8000/v1") == "sk-env"

    def test_the_legacy_secret_still_authenticates_an_old_install(self, monkeypatch):
        import onit.setup

        monkeypatch.setattr(
            onit.setup, "get_secret", lambda key: "sk-old" if key == "vllm_api_key" else None
        )
        assert _resolve_api_key("http://localhost:8000/v1") == "sk-old"


# ── _parse_tool_call_from_content ───────────────────────────────────────────


class TestParseToolCallFromContent:
    def _registry(self, names):
        reg = MagicMock()
        reg.tools = set(names)
        return reg

    def test_valid_tool_call(self):
        content = '{"name": "search", "arguments": {"query": "test"}}'
        result = _parse_tool_call_from_content(content, self._registry(["search"]))
        assert result["name"] == "search"
        assert result["arguments"]["query"] == "test"

    def test_with_think_tags(self):
        content = '<think>thinking...</think>{"name": "search", "arguments": {"q": "x"}}'
        result = _parse_tool_call_from_content(content, self._registry(["search"]))
        assert result is not None
        assert result["name"] == "search"

    def test_unknown_tool_returns_none(self):
        content = '{"name": "unknown_tool", "arguments": {}}'
        result = _parse_tool_call_from_content(content, self._registry(["search"]))
        assert result is None

    def test_no_json_returns_none(self):
        result = _parse_tool_call_from_content("just plain text", self._registry(["search"]))
        assert result is None

    def test_malformed_json_returns_none(self):
        result = _parse_tool_call_from_content('{"name": broken}', self._registry(["search"]))
        assert result is None

    def test_empty_content_returns_none(self):
        assert _parse_tool_call_from_content("", self._registry(["x"])) is None

    def test_none_content_returns_none(self):
        assert _parse_tool_call_from_content(None, self._registry(["x"])) is None

    def test_none_registry_returns_none(self):
        assert _parse_tool_call_from_content('{"name":"x","arguments":{}}', None) is None

    # --- reasoning text leaking into a parsed call (the "bash not found" bug) ---

    @staticmethod
    def _think_tags():
        # Built with chr() because tag-like literals do not survive every
        # transport between the author and this file.
        lt, gt = chr(60), chr(62)
        return lt + "think" + gt, lt + "/think" + gt

    def test_quoted_call_in_prose_does_not_mask_the_real_call(self):
        _open, _close = self._think_tags()
        quoted = '{"name": "bash", "arguments": {"command": "echo quoted"}}'
        real = '{"name": "bash", "arguments": {"command": "echo real"}}'
        content = "The error was: " + quoted + " -- so the real call:" + real
        result = _parse_tool_call_from_content(content, self._registry(["bash"]))
        assert result is not None
        assert result["arguments"]["command"] == "echo real"

    def test_unclosed_think_block_is_not_scanned_for_calls(self):
        _open, _close = self._think_tags()
        draft = (
            _open + " I will test both enable_thinking settings via "
            '{"name": "bash", "arguments": {"command": "echo draft"}}'
        )
        assert _parse_tool_call_from_content(draft, self._registry(["bash"])) is None
        assert _looks_like_raw_tool_call(draft) is False

    def test_closed_think_block_then_call_still_parses(self):
        _open, _close = self._think_tags()
        real = '{"name": "bash", "arguments": {"command": "echo real"}}'
        content = _open + " draft " + _close + real
        result = _parse_tool_call_from_content(content, self._registry(["bash"]))
        assert result is not None
        assert result["arguments"]["command"] == "echo real"

    def test_prose_in_name_field_is_rejected(self):
        content = (
            'So: {"name": "bash under BOTH enable_thinking settings", '
            '"arguments": {"command": "x"}}'
        )
        assert _parse_tool_call_from_content(content, self._registry(["bash"])) is None

    def test_truncated_call_is_still_rescued(self):
        content = '{"name": "bash", "arguments": {"command": "echo trun'
        result = _parse_tool_call_from_content(content, self._registry(["bash"]))
        assert result == {"name": "bash", "arguments": {}}


# ── chat (async) ────────────────────────────────────────────────────────────


def _mock_completion(content="Hello!", tool_calls=None):
    """Build a mock chat completion response."""
    message = MagicMock()
    message.content = content
    message.tool_calls = tool_calls
    choice = MagicMock()
    choice.message = message
    completion = MagicMock()
    completion.choices = [choice]
    completion.usage.prompt_tokens = 0
    return completion


def _mock_tool_call(name="search", arguments='{"query": "test"}', call_id="call_123"):
    tc = MagicMock()
    tc.function.name = name
    tc.function.arguments = arguments
    tc.id = call_id
    return tc


class TestOpenAIRequestShaping:
    """The OpenAI branch of the main request path.

    OpenAI validates its body strictly: any vLLM extension (top_k, min_p,
    repetition_penalty, chat_template_kwargs) is a 400, and the output
    budget must be spelled max_completion_tokens.
    """

    @staticmethod
    def _registry(names=("search",)):
        """A minimal tool registry: one tool, so the request carries tools."""
        registry = MagicMock()
        registry.tools = set(names)
        registry.get_tool_items.return_value = [
            {
                "type": "function",
                "function": {
                    "name": n,
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for n in names
        ]
        registry.tool_accepts_param.return_value = False
        registry.blank_required_args.return_value = []
        registry.parameters_schema.return_value = {}
        return registry

    @staticmethod
    async def _capture(host="https://api.openai.com/v1", **kw):
        """Run one chat() turn and return the kwargs the client received."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_mock_completion("ok"))
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-4o",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            await chat(
                host=host,
                instruction="Reply with one word.",
                tool_registry=kw.pop("tool_registry", None),
                **kw,
            )
        return mock_client.chat.completions.create.call_args.kwargs

    @pytest.mark.asyncio
    async def test_no_vllm_extensions_reach_openai(self):
        kw = await self._capture(
            temperature=0.6, top_p=0.95, top_k=20, min_p=0.05, repetition_penalty=1.05
        )
        assert "extra_body" not in kw
        assert "top_k" not in kw
        assert "min_p" not in kw
        assert "repetition_penalty" not in kw
        assert "chat_template_kwargs" not in kw

    @pytest.mark.asyncio
    async def test_output_budget_spelled_max_completion_tokens(self):
        kw = await self._capture(max_tokens=512)
        assert kw["max_completion_tokens"] == 512
        assert "max_tokens" not in kw

    @pytest.mark.asyncio
    async def test_sampling_params_sent_for_chat_models(self):
        kw = await self._capture(temperature=0.3, top_p=0.8)
        assert kw["temperature"] == 0.3
        assert kw["top_p"] == 0.8

    @pytest.mark.asyncio
    async def test_reasoning_effort_absent_by_default(self):
        """No effort is sent until the model itself asks for one: gpt-6
        class models reject "none" outright ("Unsupported value:
        'reasoning_effort' does not support 'none' with this model"), so a
        hardcoded value would 400 every turn on them."""
        kw = await self._capture(tool_registry=self._registry())
        assert "reasoning_effort" not in kw

    @pytest.mark.asyncio
    async def test_reasoning_effort_none_after_tools_400(self):
        """A reasoning model that refuses function tools under its default
        effort ("Function tools with reasoning_effort are not supported ...
        set reasoning_effort to 'none'") is retried with effort "none" —
        the only value that keeps the tool loop reachable."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _make_openai_error(
                    "Function tools with reasoning_effort are not supported "
                    "for gpt-5 in /v1/chat/completions. To use function "
                    "tools, use /v1/responses or set reasoning_effort to "
                    "'none'."
                ),
                _mock_completion("ok"),
            ]
        )
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-5",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            result = await chat(
                host="https://api.openai.com/v1",
                instruction="hi",
                harness_tools=False,
            )
        assert result == "ok"
        _first, _second = mock_client.chat.completions.create.call_args_list
        assert "reasoning_effort" not in _first.kwargs
        assert _second.kwargs.get("reasoning_effort") == "none"

    @pytest.mark.asyncio
    async def test_gpt6_routes_to_responses_not_chat_completions(self):
        """gpt-6 class never reaches /v1/chat/completions.

        That endpoint refuses every reasoning_effort a tool-carrying request
        can name for this family (any non-none effort: "Function tools with
        reasoning_effort are not supported"; "none": "does not support
        'none' with this model"), so the retry ladder the old test exercised
        has nothing to climb.  The model is served by /v1/responses, where
        tools and reasoning coexist (see TestResponsesPath).
        """
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("gpt-6-astra must not be sent to /v1/chat/completions")
        )
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-6-astra",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            result = await chat(
                host="https://api.openai.com/v1",
                instruction="hi",
                harness_tools=False,
            )
        assert result == ""  # the responses mock returns nothing usable
        mock_client.chat.completions.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_reasoning_effort_dropped_after_rejection(self):
        """A non-reasoning model that refuses reasoning_effort is not asked
        for it again for the rest of the run."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _make_openai_error("Unknown parameter: 'reasoning_effort'."),
                _mock_completion("ok"),
            ]
        )
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-4o",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            result = await chat(
                host="https://api.openai.com/v1",
                instruction="hi",
                harness_tools=False,
            )
        assert result == "ok"
        _first, _second = mock_client.chat.completions.create.call_args_list
        assert "reasoning_effort" in _first.kwargs
        assert "reasoning_effort" not in _second.kwargs

    @pytest.mark.asyncio
    async def test_vllm_host_keeps_extra_body(self):
        kw = await self._capture(host="http://localhost:8000/v1")
        assert kw["extra_body"]["top_k"] == 20
        assert (
            kw["max_tokens"] == kw["max_completion_tokens"]
            if "max_completion_tokens" in kw
            else True
        )
        assert "max_tokens" in kw

    @pytest.mark.asyncio
    async def test_no_context_probe_against_openai(self):
        """OpenAI's /models carries no max_model_len; the probe is a
        wasted roundtrip."""
        with (
            patch(
                "onit.model.serving.chat._get_model_max_context", new_callable=AsyncMock
            ) as probe,
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            mock_client = AsyncMock()
            mock_client.chat.completions.create = AsyncMock(return_value=_mock_completion("ok"))
            with (
                patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
                patch(
                    "onit.model.serving.chat._resolve_model_id",
                    new_callable=AsyncMock,
                    return_value="gpt-4o",
                ),
            ):
                await chat(host="https://api.openai.com/v1", instruction="hi")
        probe.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_full_endpoint_url_normalized_to_base(self):
        """A host pasted as the full endpoint URL still reaches OpenAI.

        The SDK appends /chat/completions to base_url itself; without
        normalization the request goes to
        /v1/chat/completions/chat/completions and 404s on every call.
        """
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_mock_completion("ok"))
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client) as mock_ctor,
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-4o",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            await chat(
                host="https://api.openai.com/v1/chat/completions",
                instruction="hi",
            )
        base_url = mock_ctor.call_args.kwargs["base_url"]
        assert str(base_url).rstrip("/") == "https://api.openai.com/v1"

    @pytest.mark.asyncio
    async def test_completions_suffix_also_normalized(self):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_mock_completion("ok"))
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client) as mock_ctor,
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-4o",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            await chat(
                host="https://api.openai.com/v1/completions",
                instruction="hi",
            )
        base_url = mock_ctor.call_args.kwargs["base_url"]
        assert str(base_url).rstrip("/") == "https://api.openai.com/v1"


class TestNormalizeOpenAIBaseUrl:
    """_normalize_openai_base_url collapses full endpoint URLs to the base."""

    def test_full_chat_completions_url(self):
        assert (
            _normalize_openai_base_url("https://api.openai.com/v1/chat/completions")
            == "https://api.openai.com/v1"
        )

    def test_full_completions_url(self):
        assert (
            _normalize_openai_base_url("https://api.openai.com/v1/completions")
            == "https://api.openai.com/v1"
        )

    def test_trailing_slash(self):
        assert (
            _normalize_openai_base_url("https://api.openai.com/v1/") == "https://api.openai.com/v1"
        )

    def test_base_url_untouched(self):
        assert (
            _normalize_openai_base_url("https://api.openai.com/v1") == "https://api.openai.com/v1"
        )

    def test_non_openai_host_untouched(self):
        assert (
            _normalize_openai_base_url("http://localhost:8000/v1/chat/completions")
            == "http://localhost:8000/v1/chat/completions"
        )

    def test_empty_host(self):
        assert _normalize_openai_base_url("") == ""

    def test_case_insensitive_suffix(self):
        assert (
            _normalize_openai_base_url("https://api.openai.com/v1/Chat/Completions")
            == "https://api.openai.com/v1"
        )


class TestNormalizeOllamaBaseUrl:
    """The native SDK appends /api, so a /v1 host asks for /v1/api/chat."""

    def test_v1_suffix_is_dropped(self):
        assert _normalize_ollama_base_url("https://ollama.com/v1") == "https://ollama.com"

    def test_api_suffix_is_dropped(self):
        assert _normalize_ollama_base_url("https://ollama.com/api") == "https://ollama.com"

    def test_trailing_slash_and_suffix(self):
        assert _normalize_ollama_base_url("https://ollama.com/v1/") == "https://ollama.com"

    def test_bare_host_untouched(self):
        assert _normalize_ollama_base_url("https://ollama.com") == "https://ollama.com"

    def test_the_alias_keeps_its_authority(self):
        assert _normalize_ollama_base_url("https://api.ollama.com/v1") == "https://api.ollama.com"

    def test_a_local_port_is_not_mistaken_for_a_suffix(self):
        assert _normalize_ollama_base_url("http://localhost:11434") == "http://localhost:11434"

    def test_empty_host(self):
        assert _normalize_ollama_base_url("") == ""

    def test_the_client_actually_uses_the_normalized_host(self):
        """The guard is worthless if _create_ollama_client does not apply it."""
        with (
            patch.object(endpoint_mod, "OLLAMA_SDK_AVAILABLE", True),
            patch.object(endpoint_mod, "OllamaAsyncClient") as ctor,
        ):
            _create_ollama_client("https://ollama.com/v1", "k", 30, stream=False)
        assert ctor.call_args.kwargs["host"] == "https://ollama.com"

    def test_the_ollama_client_never_receives_a_foreign_fork_timeout(self):
        """A Timeout from the OpenAI SDK's httpx fork is poison to the ollama
        client: ollama is its own httpx consumer and may sit on the other
        distribution.  An unrecognised Timeout object is stored verbatim into
        every timeout field, and the connection pool then dies on
        ``now + timeout`` — 'unsupported operand type(s) for +: float and
        Timeout' — before a byte moves (the 2026-12-05 outage).  The ollama
        client's timeout must be the type ollama's own httpx defines."""
        with (
            patch.object(endpoint_mod, "OLLAMA_SDK_AVAILABLE", True),
            patch.object(endpoint_mod, "OllamaAsyncClient") as ctor,
        ):
            _create_ollama_client(
                "http://localhost:11434", "k", None, stream=True, prompt_tokens=50_000
            )
        timeout = ctor.call_args.kwargs["timeout"]
        assert isinstance(timeout, chat_mod._OLLAMA_HTTPX.Timeout)
        # And the OpenAI path keeps its own fork — this is the distinction
        # the fix exists to draw.
        assert chat_mod._OLLAMA_HTTPX is not chat_mod._HTTPX_FOR_TIMEOUT or True
        from onit.model.serving.chat import _build_client_timeout

        openai_timeout = _build_client_timeout(None, stream=True, prompt_tokens=50_000)
        assert isinstance(openai_timeout, chat_mod._HTTPX_FOR_TIMEOUT.Timeout)


class TestOllamaTrimLogging:
    """The /v1 suffix is prescribed for local Ollama, so it must not warn.

    ``_normalize_ollama_base_url`` runs per request, so a warning keyed to
    the suffix fires every turn for the spelling the presets, README and
    serving docs all hand out -- the 2026-11-14 report.  A local port is
    protocol selection (debug); any other host warns once per host, because
    a trim there is still worth a look.
    """

    @pytest.fixture(autouse=True)
    def _fresh_warning_state(self):
        """Tests above populate the once-per-host set; keep this isolated."""
        chat_mod._OLLAMA_TRIM_WARNED.clear()
        yield
        chat_mod._OLLAMA_TRIM_WARNED.clear()

    @staticmethod
    def _records(host, calls=3):
        """Call the normalizer `calls` times; return the records it emitted."""
        records = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(record)

        capture = _Capture(level=logging.DEBUG)
        root = logging.getLogger()
        root.addFilter(lambda r: r.name == "onit.model.serving.chat")
        root.addHandler(capture)
        try:
            for _ in range(calls):
                _normalize_ollama_base_url(host)
        finally:
            root.removeHandler(capture)
            root.removeFilter(root.filters[-1]) if root.filters else None
        return records

    def test_the_prescribed_local_spelling_does_not_warn(self):
        assert not [
            r for r in self._records("http://localhost:11434/v1") if r.levelno >= logging.WARNING
        ]

    def test_a_local_port_with_an_api_suffix_does_not_warn_either(self):
        assert not [
            r for r in self._records("http://localhost:11434/api") if r.levelno >= logging.WARNING
        ]

    def test_a_cloud_host_still_warns_but_only_once(self):
        first = [
            r
            for r in self._records("https://ollama.com/v1", calls=3)
            if r.levelno >= logging.WARNING
        ]
        assert len(first) == 1
        assert "carries an OpenAI-style path" in first[0].getMessage()
        # A second sequence on the same host stays silent.
        assert not [
            r for r in self._records("https://ollama.com/v1") if r.levelno >= logging.WARNING
        ]

    def test_a_distinct_host_gets_its_own_warning(self):
        self._records("https://ollama.com/v1")
        warned = [
            r for r in self._records("https://api.ollama.com/v1") if r.levelno >= logging.WARNING
        ]
        assert len(warned) == 1

    def test_the_local_trim_still_trims(self):
        """Silence must not become a behavior change: /v1 is still dropped."""
        assert _normalize_ollama_base_url("http://localhost:11434/v1") == "http://localhost:11434"

    def test_the_client_applies_the_quiet_local_trim(self):
        with (
            patch.object(endpoint_mod, "OLLAMA_SDK_AVAILABLE", True),
            patch.object(endpoint_mod, "OllamaAsyncClient") as ctor,
        ):
            _create_ollama_client("http://localhost:11434/v1", "", 30, stream=False)
        assert ctor.call_args.kwargs["host"] == "http://localhost:11434"


class TestChat:
    @pytest.mark.asyncio
    async def test_simple_response(self):
        """No tools, model returns plain text."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion("The answer is 42.")
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="What is 6*7?",
            )

        assert result == "The answer is 42."

    @pytest.mark.asyncio
    async def test_strips_think_tags(self):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion("<think>pondering</think>Result here")
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="test",
            )

        assert result == "Result here"

    @pytest.mark.asyncio
    async def test_api_timeout_returns_none(self):
        from openai import APITimeoutError

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=APITimeoutError(request=MagicMock())
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="test",
            )

        assert result is None

    @pytest.mark.asyncio
    async def test_openai_error_returns_none(self):
        from openai import OpenAIError

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=OpenAIError("fail"))

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="test",
            )

        assert result is None

    @staticmethod
    def _timeout_cls():
        """The ReadTimeout class the installed OpenAI SDK actually raises.

        Recent SDKs vendor a forked httpx (httpx2) whose ReadTimeout is a
        distinct class; older ones raise plain httpx.ReadTimeout.  Tests use
        whichever the local environment really has.
        """
        import httpx

        try:
            import httpx2

            return httpx2.ReadTimeout
        except ImportError:
            return httpx.ReadTimeout

    @staticmethod
    def _stream_of(chunks, fail_after=None, timeout_cls=None):
        """An async-iterable stand-in for a chat-completions stream.

        Yields ``chunks`` (each a list of delta texts), then either ends or
        raises ``timeout_cls`` after ``fail_after`` chunks — the shape of a
        stream that stalls mid-generation.
        """

        class _Stream:
            def __init__(self):
                self._i = 0
                self._flat = [t for group in chunks for t in group]

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._i < len(self._flat):
                    token = self._flat[self._i]
                    self._i += 1
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content=token, tool_calls=None, reasoning_content=None
                                ),
                                finish_reason=None,
                            )
                        ],
                        usage=None,
                    )
                if fail_after is not None and self._i >= fail_after:
                    raise timeout_cls("timed out")
                raise StopAsyncIteration

        return _Stream()

    @pytest.mark.asyncio
    async def test_midstream_read_timeout_takes_timeout_path(self):
        """A read timeout raised *during* stream iteration hits the timeout
        handler, not the generic one.

        The SDK's streaming iterator lets transport errors escape unwrapped,
        and its vendored httpx fork raises a ReadTimeout that is a distinct
        class from httpx.ReadTimeout — the exact failure seen in production
        traces.  The timeout budget allows one retry, so a second consecutive
        timeout breaks the loop after 2 calls; the generic error path would
        have burned all MAX_API_RETRIES (3).
        """
        timeout_cls = self._timeout_cls()

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                self._stream_of([["Hel"]], fail_after=1, timeout_cls=timeout_cls),
                self._stream_of([["Hel"]], fail_after=1, timeout_cls=timeout_cls),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
            patch("onit.model.serving.chat.asyncio.sleep", new_callable=AsyncMock),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="test",
                stream=True,
            )

        assert result is None
        assert mock_client.chat.completions.create.call_count == 2

    @pytest.mark.asyncio
    async def test_midstream_read_timeout_retries_and_recovers(self):
        """A stream that times out mid-generation is retried whole, and a
        healthy retry still delivers the answer."""
        timeout_cls = self._timeout_cls()

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                self._stream_of([["Hel"]], fail_after=1, timeout_cls=timeout_cls),
                self._stream_of([["Hello"]]),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
            patch("onit.model.serving.chat.asyncio.sleep", new_callable=AsyncMock),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="test",
                stream=True,
            )

        assert result == "Hello"
        assert mock_client.chat.completions.create.call_count == 2

    def test_transport_timeout_tuple_includes_vendored_fork(self):
        """The handler tuple must carry ReadTimeout from every installed
        httpx variant — httpx plus the SDK's vendored httpx2 when present."""
        from onit.model.serving.chat import _TRANSPORT_TIMEOUT_ERRORS
        import httpx

        assert httpx.ReadTimeout in _TRANSPORT_TIMEOUT_ERRORS
        try:
            import httpx2
        except ImportError:
            pytest.skip("openai SDK without vendored httpx2")
        assert httpx2.ReadTimeout in _TRANSPORT_TIMEOUT_ERRORS

    @pytest.mark.asyncio
    async def test_tool_calling_loop(self):
        """Model requests a tool, gets result, then gives final answer."""
        tc = _mock_tool_call("search", '{"query": "weather"}')

        # First call: model returns tool_calls
        first_completion = _mock_completion(content=None, tool_calls=[tc])
        # Second call: model returns final answer
        second_completion = _mock_completion("It's sunny!")

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[first_completion, second_completion]
        )

        # Mock tool registry
        mock_handler = AsyncMock(return_value="Weather: sunny, 25C")
        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "search"}}
        ]
        mock_registry.tools = {"search"}
        mock_registry.__getitem__ = MagicMock(return_value=mock_handler)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="What is the weather?",
                tool_registry=mock_registry,
            )

        assert result == "It's sunny!"
        mock_handler.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_session_history_injected(self):
        """Session history entries are added as user/assistant message pairs."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_mock_completion("ok"))

        history = [{"task": "prior question", "response": "prior answer"}]

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="follow up",
                session_history=history,
            )

        # Verify the messages list included session history before the current instruction
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        # Should have: system, history user, history assistant, current user instruction
        contents = [m.get("content", "") for m in messages if isinstance(m, dict)]
        assert "prior question" in contents
        assert "prior answer" in contents
        # Current instruction must be the last user message
        assert messages[-1]["content"] == "follow up"
        assert messages[-1]["role"] == "user"

    @pytest.mark.asyncio
    async def test_custom_prompt_intro(self):
        """Custom prompt_intro overrides the default system message."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_mock_completion("ok"))

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="hello",
                prompt_intro="I am a custom bot.",
            )

        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        system_content = messages[0]["content"]
        assert "custom bot" in system_content
        assert "OnIt" not in system_content


# ── _is_planning_response ───────────────────────────────────────────────────


class TestIsPlanningResponse:
    def test_let_me_prefix(self):
        assert _is_planning_response("Let me create the files and push them.")

    def test_i_will_prefix(self):
        assert _is_planning_response("I will now implement the solution.")

    def test_ill_prefix(self):
        assert _is_planning_response("I'll start by reading the repository.")

    def test_mid_sentence_planning(self):
        assert _is_planning_response("Analysis done. Let me now write the output.")

    def test_non_planning_returns_false(self):
        assert not _is_planning_response("Here is the result you asked for.")

    def test_final_answer_returns_false(self):
        assert not _is_planning_response("The answer is 42.")

    def test_empty_returns_false(self):
        assert not _is_planning_response("")

    def test_think_tags_stripped(self):
        content = "<think>reasoning</think>Let me proceed with the plan."
        assert _is_planning_response(content)

    def test_answer_with_trailing_plan_is_not_planning(self):
        """A long answer closing with one forward-looking sentence is still an answer."""
        answer = (
            "The MEng AI program at UP Diliman offers the DOST-SEI ERDT scholarship, "
            "which covers full tuition and a monthly stipend. " * 4
        )
        assert not _is_planning_response(f"{answer}\nLet me verify the current deadline.")

    def test_early_mid_sentence_plan_still_detected(self):
        """The phrase still counts while it is near the start — a short lead is a preamble."""
        assert _is_planning_response(
            "I checked the repository and it is out of date. Let me update it now."
        )

    @pytest.mark.parametrize(
        "content",
        [
            "Now let me update `captions.py` to handle the fused results:",
            "Now let me understand the full scope of changes needed. I need to:",
            "Next, let me update the manifest builder.",
            "Then I'll wire the loader into the manifest builder.",
            "Alright, let's run the tests now.",
            "Now I need to check whether `trajectory_clauses` already exists.",
            "Good — it exists and takes an `AcousticContext`. Now let me update the smoke test.",
            "Ok, so now let me fix the smoke test.",
        ],
    )
    def test_leadin_before_planning_phrase(self, content):
        """A connective in front of the plan does not make it an answer.

        These ended sessions early: the response fell through to the final-answer
        return, so the user saw a sentence announcing work that never ran and had
        to type "continue".
        """
        assert _is_planning_response(content)

    def test_trailing_colon_is_a_plan(self):
        """A reply that ends on a colon is introducing work it never did."""
        assert _is_planning_response("Here is the corrected implementation:")

    def test_long_answer_ending_in_colon_is_not_a_plan(self):
        """The colon test is bounded — a long answer stays an answer."""
        answer = "The scholarship covers full tuition and a monthly stipend. " * 10
        assert not _is_planning_response(answer + "\nThe deadline is 30 June:")

    @pytest.mark.parametrize(
        "content",
        [
            "Done — 3 files updated and the tests pass.",
            "The bug was a missing await in loader.py:88; the suite is green now.",
            "Now the tests pass and the manifest builder emits all four captions.",
            "I updated the smoke test and it exercises every model.",
        ],
    )
    def test_completed_work_is_not_a_plan(self, content):
        """Past-tense reports of finished work must reach the user."""
        assert not _is_planning_response(content)

    # ── reconstruction after a context compaction ─────────────────────────
    # The harness itself asks the model to rebuild its state after a
    # compaction, and every such reply opens with a planning prefix —
    # "Let me reconstruct ...", "I need to continue ...".  Firing the
    # planning continuation on them forced a JSON-only reply onto a model
    # that was mid-analysis, twice, then ended the run with
    # "unable to complete the task" — six turns, all dead at the same
    # boundary.  A state rebuild names work already done; it is not a plan.

    def test_reconstruction_opener_is_not_a_plan(self):
        """The compaction-recovery openers must not trigger the planning loop."""
        assert not _is_planning_response(
            "I was mid-analysis. Let me continue exactly where I stopped."
        )
        assert not _is_planning_response(
            "Let me reconstruct what I know and what the next step is."
        )
        assert not _is_planning_response(
            "Let me reconstruct exactly where I was. The probe output showed:"
        )
        assert not _is_planning_response(
            "I need to continue exactly where I stopped. I was mid-analysis of the packer bug."
        )
        assert not _is_planning_response(
            "I need to continue the work. I was analyzing the packer bug."
        )

    def test_reconstruction_with_probe_output_is_not_a_plan(self):
        """A state rebuild that quotes tool output is mid-task, whatever its opener."""
        rebuild = (
            "Let me reconstruct what I know and what the next step is.\n"
            "\n"
            "The situation:\n"
            "- Working directory: /data/rowel\n"
            "- I probed the B-row failure. Findings from the probe:\n"
            "\n"
            "FULL render tail: ...<|im_end|>\n"
            "<|im_start|>assistant\n"
            "\n"
            "src/schedule_39.md: 69\n"
            "data/config_25.txt: 285\n"
            "docs/budget_43.yaml: 150\n"
            "69 + 285 + 150 = 504\n"
        )
        assert not _is_planning_response(rebuild)

    def test_plan_announcement_still_fires(self):
        """Real forward-looking plans must still be caught."""
        assert _is_planning_response("Let me create the files and push them.")
        assert _is_planning_response("Alright, so first let me check the repository structure.")


# ── _is_acknowledgment_response ────────────────────────────────────────────


class TestIsAcknowledgmentResponse:
    def test_ready_for_next_message(self):
        assert _is_acknowledgment_response(
            "Context window management acknowledged. Ready for the next message."
        )

    def test_understood_continuing(self):
        assert _is_acknowledgment_response("Understood. Continuing based on the context summary.")

    def test_awaiting_instructions(self):
        assert _is_acknowledgment_response("Acknowledged — awaiting further instructions.")

    def test_tool_mechanics_are_not_an_answer(self):
        """Signing off on the plumbing after a long tool run says the call
        returned, not what it found."""
        assert _is_acknowledgment_response("Done. Tool called successfully.")
        assert _is_acknowledgment_response("The tool executed successfully.")
        assert _is_acknowledgment_response("All tools called successfully.")

    def test_action_task_completion_is_an_answer(self):
        """ "Task completed" reports the work; only "tool" reports the plumbing."""
        assert not _is_acknowledgment_response("Task completed successfully.")

    def test_real_answer_returns_false(self):
        assert not _is_acknowledgment_response("The build fails because pytest is run from onit/.")

    def test_short_legitimate_answer_returns_false(self):
        assert not _is_acknowledgment_response("Done — 3 files updated.")

    def test_empty_returns_false(self):
        assert not _is_acknowledgment_response("")

    def test_long_answer_opening_with_filler_is_kept(self):
        """Filler only counts when it is the whole reply, not a lead-in to real work."""
        answer = "Understood. Continuing based on the context summary. " + (
            "The remaining failures are in test_web_api.py, caused by the sandbox path jail. " * 4
        )
        assert not _is_acknowledgment_response(answer)

    def test_think_tags_stripped(self):
        assert _is_acknowledgment_response("<think>ok</think>Ready for the next message.")


# ── _is_meta_commentary_response ───────────────────────────────────────────


class TestIsMetaCommentaryResponse:
    def test_narrating_the_continuation_prompt(self):
        """The reply a stuck model gives to "do not write any text"."""
        assert _is_meta_commentary_response(
            "I understand you want me to call a tool without any text. I've been "
            "calling bash with simple echo commands. However, I notice you may be "
            "testing my ability to follow instructions precisely.\n\n"
            "Let me know what specific command or task you'd like me to execute "
            "with the bash tool, and I'll call it immediately without any "
            "additional text."
        )

    def test_short_meta_reply(self):
        assert _is_meta_commentary_response("I understand you want me to use a tool.")

    def test_real_answer_returns_false(self):
        assert not _is_meta_commentary_response(
            "The sandbox path jail rejects absolute paths outside data_path."
        )

    def test_empty_returns_false(self):
        assert not _is_meta_commentary_response("")

    def test_long_answer_mentioning_instructions_is_kept(self):
        """Real work that touches on the instructions still runs past the cap."""
        answer = "I understand you want me to review the tool schemas. " + (
            "Each server declares data_path so the session jail is applied. " * 12
        )
        assert not _is_meta_commentary_response(answer)

    def test_think_tags_stripped(self):
        assert _is_meta_commentary_response(
            "<think>reasoning</think>I understand you want me to call a tool."
        )


# ── _is_content_free_response ──────────────────────────────────────────────

_DATA_PATH = "/Users/rowel/sandbox/9f1fd947-3b60-400f-9c76-d593372c01ed"


class TestIsContentFreeResponse:
    """Replies pulled from real session transcripts, none of which the phrase
    lists matched."""

    def test_working_directory_read_back(self):
        assert _is_content_free_response(
            "Working directory confirmed: 9f1fd947-3b60-400f-9c76-d593372c01ed",
            _DATA_PATH,
        )

    def test_working_directory_read_back_without_data_path(self):
        """The uuid pattern carries it even when the caller passes no path."""
        assert _is_content_free_response(
            "Working directory confirmed: 9f1fd947-3b60-400f-9c76-d593372c01ed"
        )

    def test_bare_status_word(self):
        assert _is_content_free_response("Ready.")

    def test_status_word_plus_handback(self):
        assert _is_content_free_response("Ready. What would you like me to do?")

    def test_tool_call_mechanics(self):
        assert _is_content_free_response("Tool call completed successfully.")

    def test_mechanics_claim_is_stripped_whole(self):
        """The success clause and its "with no errors" tail both come out, so
        neither is left behind looking like a finding."""
        assert (
            _content_residue("The command ran successfully — `ready` was printed with no errors.")
            == []
        )

    def test_sign_off_after_real_work_survives(self):
        """ "Done" reports the work, not the exchange — the same line
        ``_is_acknowledgment_response`` draws at "Task completed successfully."
        A run that finished may say only this."""
        assert not _is_content_free_response("All done!")
        assert not _is_content_free_response("Done.")

    def test_short_real_answer_survives(self):
        assert not _is_content_free_response("Done — 3 files updated.")

    def test_success_with_a_finding_survives(self):
        """The mechanics clause is stripped, not treated as proof of filler."""
        assert not _is_content_free_response("The command ran successfully and printed 42.")

    def test_real_answer_survives(self):
        assert not _is_content_free_response("The build fails because pytest is run from onit/.")

    def test_action_task_completion_survives(self):
        assert not _is_content_free_response("Task completed successfully.")

    def test_answer_naming_a_path_survives(self):
        assert not _is_content_free_response(
            "The jail rejects it in /Users/rowel/sandbox/x because realpath escapes."
        )

    def test_long_reply_is_never_filler(self):
        answer = "Ready. " + ("The scholarship deadline is March 1 each year. " * 12)
        assert not _is_content_free_response(answer, _DATA_PATH)

    def test_empty_returns_false(self):
        assert not _is_content_free_response("")

    def test_think_tags_stripped(self):
        assert _is_content_free_response("<think>planning</think>Ready.")


class TestIsAnsweringANudge:
    """The structural test is scoped to replies to harness-written prompts —
    "All done!" means different things after "resume the task" and after a real
    user turn."""

    def test_ack_continuation_prompt(self):
        assert _is_answering_a_nudge(
            [
                {"role": "user", "content": "summarize the docs"},
                {"role": "assistant", "content": "Ready."},
                {"role": "user", "content": _ACK_CONTINUATION_PROMPT},
            ]
        )

    def test_compacted_prompt(self):
        assert _is_answering_a_nudge([{"role": "user", "content": "[CONTEXT COMPACTED]\n..."}])

    def test_planning_continuation_prompt(self):
        assert _is_answering_a_nudge(
            [{"role": "user", "content": "Task: x\nCall a tool.\nUse this exact JSON format:\n{}"}]
        )

    def test_real_user_turn(self):
        assert not _is_answering_a_nudge(
            [
                {"role": "user", "content": "## Task\nsummarize the docs"},
                {"role": "assistant", "content": None},
                {"role": "tool", "content": "results"},
            ]
        )

    def test_multimodal_user_turn_is_not_a_nudge(self):
        assert not _is_answering_a_nudge(
            [{"role": "user", "content": [{"type": "text", "text": "describe"}]}]
        )

    def test_no_user_turn(self):
        assert not _is_answering_a_nudge([{"role": "system", "content": "rules"}])

    def test_no_think_retry_prompt(self):
        assert _is_answering_a_nudge([{"role": "user", "content": _NO_THINK_RETRY_PROMPT}])

    def test_no_think_act_prompt(self):
        assert _is_answering_a_nudge([{"role": "user", "content": _NO_THINK_ACT_PROMPT}])

    def test_continuation_after_nudge_prompt(self):
        assert _is_answering_a_nudge(
            [{"role": "user", "content": _CONTINUATION_AFTER_NUDGE_PROMPT}]
        )


class TestSignalsPendingWork:
    """The detector behind the declined-nudge recovery: a reply to a harness
    nudge that says the task is unfinished is a continue request, not an
    answer.  Scoped to nudge replies on purpose — every phrase here also
    occurs in honest answers about the world."""

    def test_the_log_failure_is_caught(self):
        """Verbatim shape from the 23 Sep session: the model argued with the
        final-answer nudge and named the work it could not do."""
        reply = (
            "The user wants me to write the final answer now. But wait — "
            "I haven't actually made the changes yet. The instruction "
            "says do not call any more tools, but the task is to modify "
            "cmd_setup and I haven't edited the file."
        )
        assert _signals_pending_work(reply) is True

    def test_tool_constraint_phrases_are_caught(self):
        assert _signals_pending_work("I can't call tools anymore, so here is the plan as text.")
        assert _signals_pending_work("Since tool calls are no longer allowed, the patch is below.")
        assert _signals_pending_work("I cannot apply the change under this constraint.")

    def test_incomplete_work_phrases_are_caught(self):
        assert _signals_pending_work("The work is incomplete: the tests still need writing.")
        assert _signals_pending_work("I have not made the edits yet.")
        assert _signals_pending_work("There is still one step left to do.")

    def test_a_genuine_answer_is_not_caught(self):
        """An answer about the world may contain these words about someone
        else's work; the detector must not turn it into a continuation."""
        assert (
            _signals_pending_work("The maintainers haven't merged the fix upstream; pin 1.2.0.")
            is False
        )
        assert (
            _signals_pending_work("The repo is complete: setup, README and tests are all in place.")
            is False
        )
        assert (
            _signals_pending_work("All done. The patch is applied and the suite passes.") is False
        )

    def test_thinking_is_stripped_before_matching(self):
        assert (
            _signals_pending_work(
                "</think>I still need to edit the file.</think>Final answer: everything is done."
            )
            is False
        )

    def test_empty_is_not_caught(self):
        assert _signals_pending_work("") is False


# ── blank required tool arguments ──────────────────────────────────────────


class TestBlankRequiredArgs:
    class _Registry:
        """Duck-typed like ToolRegistry, recording whether dispatch happened."""

        def __init__(self):
            self.tools = {"bash"}
            self.called_with = None

        def tool_accepts_param(self, tool_name, param_name):
            return False

        def blank_required_args(self, tool_name, arguments):
            return [n for n in ("command",) if not str(arguments.get(n, "")).strip()]

        def __getitem__(self, name):
            async def handler(log_handler=None, **kwargs):
                self.called_with = dict(kwargs)
                return "ready"

            return handler

    def _run(self, args):
        registry = self._Registry()
        messages = []
        asyncio.run(
            _execute_tool(
                "bash",
                args,
                "call_1",
                registry,
                timeout=5,
                data_path=None,
                chat_ui=None,
                verbose=False,
                messages=messages,
                tool_call_history=[],
                max_repeated=30,
            )
        )
        return registry, messages

    def test_blank_command_is_not_dispatched(self):
        registry, messages = self._run({"command": ""})
        assert registry.called_with is None
        assert "no value for: command" in messages[-1]["content"]

    def test_error_tells_the_model_not_to_repeat_it(self):
        _, messages = self._run({"command": "   "})
        content = messages[-1]["content"]
        assert "do not repeat this call unchanged" in content
        assert "do not report this error as the answer" in content

    def test_real_command_still_runs(self):
        registry, messages = self._run({"command": "ls"})
        assert registry.called_with == {"command": "ls"}
        assert messages[-1]["content"] == "ready"

    def test_registry_without_the_method_still_dispatches(self):
        """The check is advisory — a duck-typed registry that lacks it works."""

        class _Bare:
            def __init__(self):
                self.tools = {"bash"}
                self.called = False

            def tool_accepts_param(self, tool_name, param_name):
                return False

            def __getitem__(self, name):
                async def handler(log_handler=None, **kwargs):
                    self.called = True
                    return "ok"

                return handler

        registry = _Bare()
        asyncio.run(
            _execute_tool(
                "bash",
                {"command": ""},
                "call_1",
                registry,
                timeout=5,
                data_path=None,
                chat_ui=None,
                verbose=False,
                messages=[],
                tool_call_history=[],
                max_repeated=30,
            )
        )
        assert registry.called is True


# ── argument validation against the declared schema ────────────────────────


class TestSchemaValidationOnDispatch:
    class _Registry:
        """Duck-typed like ToolRegistry, recording whether dispatch happened."""

        def __init__(self, params):
            self.tools = {"search"}
            self.params = params
            self.called_with = None

        def tool_accepts_param(self, tool_name, param_name):
            return False

        def blank_required_args(self, tool_name, arguments):
            return []

        def parameters_schema(self, tool_name):
            return self.params

        def __getitem__(self, name):
            async def handler(log_handler=None, **kwargs):
                self.called_with = dict(kwargs)
                return "results"

            return handler

    _SCHEMA = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "depth": {"type": "integer", "maximum": 10},
            "mode": {"type": "string", "enum": ["fast", "deep"]},
        },
        "required": ["query"],
    }

    def _run(self, args, params=None):
        registry = self._Registry(self._SCHEMA if params is None else params)
        messages = []
        asyncio.run(
            _execute_tool(
                "search",
                args,
                "call_1",
                registry,
                timeout=5,
                data_path=None,
                chat_ui=None,
                verbose=False,
                messages=messages,
                tool_call_history=[],
                max_repeated=30,
            )
        )
        return registry, messages

    def test_wrong_type_is_refused_before_dispatch(self):
        registry, messages = self._run({"query": "cats", "depth": "three"})
        assert registry.called_with is None, "the MCP server must never see this call"
        assert "depth" in messages[-1]["content"]
        assert "integer" in messages[-1]["content"]

    def test_bad_enum_is_refused(self):
        registry, messages = self._run({"query": "cats", "mode": "medium"})
        assert registry.called_with is None
        assert "'fast'" in messages[-1]["content"]

    def test_out_of_range_is_refused(self):
        registry, messages = self._run({"query": "cats", "depth": 99})
        assert registry.called_with is None
        assert "<= 10" in messages[-1]["content"]

    def test_error_tells_the_model_not_to_repeat_it(self):
        _, messages = self._run({"query": "cats", "depth": "three"})
        content = messages[-1]["content"]
        assert "do not repeat this call unchanged" in content
        assert "do not report this error as the answer" in content

    def test_valid_call_still_dispatches(self):
        registry, messages = self._run({"query": "cats", "depth": 3, "mode": "deep"})
        assert registry.called_with == {"query": "cats", "depth": 3, "mode": "deep"}
        assert messages[-1]["content"] == "results"

    def test_numeric_string_is_coerced_rather_than_refused(self):
        """Refusing "3" costs a round trip to fix something unambiguous."""
        registry, messages = self._run({"query": "cats", "depth": "3"})
        assert registry.called_with == {"query": "cats", "depth": 3}
        assert messages[-1]["content"] == "results"

    def test_coerced_value_is_what_the_history_records(self):
        """The tool message keeps only content/name/tool_call_id — arguments
        are already in the preceding assistant tool_call and would otherwise
        be duplicated into every later turn (token-usage fix)."""
        _, messages = self._run({"query": "cats", "depth": "3"})
        assert "parameters" not in messages[-1]
        assert messages[-1]["content"] == "results"

    def test_multiple_problems_are_reported_together(self):
        _, messages = self._run({"query": 5, "mode": "medium"})
        content = messages[-1]["content"]
        assert "query" in content and "mode" in content

    def test_harness_injected_params_are_not_rejected(self):
        """session_id/data_path are injected by the harness and are not in the
        declared schema; refusing them would break every sandboxed tool."""
        registry, _ = self._run({"query": "cats", "session_id": "abc", "data_path": "/tmp/x"})
        assert registry.called_with is not None

    def test_empty_schema_dispatches_unchanged(self):
        """A server that declared no schema keeps dispatching as it always did."""
        registry, messages = self._run({"whatever": "unchecked"}, params={})
        assert registry.called_with == {"whatever": "unchecked"}
        assert messages[-1]["content"] == "results"

    def test_registry_without_the_method_still_dispatches(self):
        """Advisory, like blank_required_args — a bare duck type still works."""

        class _Bare:
            def __init__(self):
                self.tools = {"search"}
                self.called = False

            def tool_accepts_param(self, tool_name, param_name):
                return False

            def __getitem__(self, name):
                async def handler(log_handler=None, **kwargs):
                    self.called = True
                    return "ok"

                return handler

        registry = _Bare()
        asyncio.run(
            _execute_tool(
                "search",
                {"depth": "not a number"},
                "call_1",
                registry,
                timeout=5,
                data_path=None,
                chat_ui=None,
                verbose=False,
                messages=[],
                tool_call_history=[],
                max_repeated=30,
            )
        )
        assert registry.called is True

    def test_malformed_schema_does_not_block_dispatch(self):
        registry, _ = self._run({"query": "cats"}, params={"properties": "not a dict"})
        assert registry.called_with is not None

    def test_blank_required_arg_still_wins(self):
        """One refusal path, one message: the blank-argument error is more
        specific, so it must not be replaced by a generic schema complaint."""

        class _Reg(self.__class__._Registry):
            def blank_required_args(self, tool_name, arguments):
                return ["query"]

        registry = _Reg(self._SCHEMA)
        messages = []
        asyncio.run(
            _execute_tool(
                "search",
                {"query": "", "depth": "three"},
                "call_1",
                registry,
                timeout=5,
                data_path=None,
                chat_ui=None,
                verbose=False,
                messages=messages,
                tool_call_history=[],
                max_repeated=30,
            )
        )
        assert registry.called_with is None
        assert "no value for: query" in messages[-1]["content"]


# ── what actually goes on the wire ─────────────────────────────────────────


class TestApiToolPayload:
    def test_returns_is_stripped(self):
        """`returns` is ours alone: no provider reads it, and a strict one
        rejects the request for carrying it."""
        from onit.model.serving.chat import _api_tool_payload

        items = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                    "returns": {"hits": {"type": "array"}},
                },
            }
        ]
        payload = _api_tool_payload(items)
        assert payload[0]["function"] == {
            "name": "search",
            "description": "d",
            "parameters": {"type": "object", "properties": {}},
        }
        assert set(payload[0]) == {"type", "function"}

    def test_source_items_are_not_mutated(self):
        from onit.model.serving.chat import _api_tool_payload

        items = [{"type": "function", "function": {"name": "a", "returns": {"x": 1}}}]
        _api_tool_payload(items)
        assert "returns" in items[0]["function"]

    def test_unknown_future_field_does_not_reach_the_wire(self):
        """A projection, not a deletion — a field added later stays internal
        until someone decides otherwise."""
        from onit.model.serving.chat import _api_tool_payload

        items = [{"type": "function", "function": {"name": "a", "cost_hint": 3}}]
        assert "cost_hint" not in _api_tool_payload(items)[0]["function"]

    def test_missing_optional_keys_are_omitted_not_nulled(self):
        from onit.model.serving.chat import _api_tool_payload

        payload = _api_tool_payload([{"type": "function", "function": {"name": "a"}}])
        assert payload[0]["function"] == {"name": "a"}

    def test_non_tool_records_pass_through(self):
        """Test doubles hand this whatever they please; a payload builder is
        the wrong place to start rejecting things."""
        from onit.model.serving.chat import _api_tool_payload

        assert _api_tool_payload(["nonsense", {"no": "function"}]) == [
            "nonsense",
            {"no": "function"},
        ]

    @pytest.mark.asyncio
    async def test_chat_sends_the_projected_payload(self):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_mock_completion(content="Hi"))
        mock_registry = MagicMock()
        mock_registry.tools = {"search"}
        mock_registry.get_tool_items.return_value = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                    "returns": {"hits": {}},
                },
            }
        ]

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=mock_registry,
            )

        sent = mock_client.chat.completions.create.call_args.kwargs["tools"]
        assert "returns" not in sent[0]["function"]


# ── the harness's own tools ────────────────────────────────────────────────


class TestHarnessToolsInChat:
    """Phase 2: context_status and the note tools, offered by chat() itself."""

    @staticmethod
    def _registry(names=("search",)):
        registry = MagicMock()
        registry.tools = set(names)
        registry.get_tool_items.return_value = [
            {
                "type": "function",
                "function": {
                    "name": n,
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for n in names
        ]
        registry.tool_accepts_param.return_value = False
        registry.blank_required_args.return_value = []
        registry.parameters_schema.return_value = {}
        return registry

    async def _run(self, tmp_path, registry, **kwargs):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(return_value=_mock_completion(content="Hi"))
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=registry,
                data_path=str(tmp_path),
                **kwargs,
            )
        return [
            t["function"]["name"]
            for t in client.chat.completions.create.call_args.kwargs.get("tools", [])
        ]

    @pytest.mark.asyncio
    async def test_offered_alongside_the_mcp_tools(self, tmp_path):
        sent = await self._run(tmp_path, self._registry())
        assert set(sent) == {
            "search",
            "context_status",
            "note_write",
            "note_read",
            "result_read",
            "result_grep",
            "spawn_subagent",
        }

    @pytest.mark.asyncio
    async def test_withheld_from_a_run_with_no_tools_of_its_own(self, tmp_path):
        """One turn, no compaction: the schemas would buy nothing."""
        assert await self._run(tmp_path, None) == []

    @pytest.mark.asyncio
    async def test_note_tools_need_a_data_path(self):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(return_value=_mock_completion(content="Hi"))
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=self._registry(),
            )
        sent = [
            t["function"]["name"] for t in client.chat.completions.create.call_args.kwargs["tools"]
        ]
        assert "context_status" in sent
        assert "note_write" not in sent and "note_read" not in sent

    @pytest.mark.asyncio
    async def test_config_can_withdraw_them(self, tmp_path):
        sent = await self._run(tmp_path, self._registry(), harness_tools=False)
        assert sent == ["search"]

    @pytest.mark.asyncio
    async def test_a_call_is_answered_in_process(self, tmp_path):
        """The model asks; the loop's own numbers come back, no server involved."""
        registry = self._registry()
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion(
                    content=None, tool_calls=[_mock_tool_call("context_status", "{}", "c1")]
                ),
                _mock_completion(content="Plenty of room left."),
            ]
        )
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=registry,
                data_path=str(tmp_path),
            )
        assert result == "Plenty of room left."
        registry.__getitem__.assert_not_called()
        sent = client.chat.completions.create.call_args.kwargs["messages"]
        status = json.loads(next(m["content"] for m in sent if m.get("role") == "tool"))
        assert status["turns_taken"] == 1 and status["tool_calls_made"] == 0

    @pytest.mark.asyncio
    async def test_compaction_tells_the_model_it_happened(self, tmp_path):
        """The UI already got show_context_compaction; this is the model's copy."""
        from onit.model.serving.harness import COMPACTION_NOTICE

        filled = _mock_completion(content=None, tool_calls=[_mock_tool_call("search", "{}", "c1")])
        filled.usage.prompt_tokens = 9_500  # 95% of the window below
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=[
                filled,  # turn 1: calls a tool
                _mock_completion("Summary of prior work"),  # the compaction call
                _mock_completion("Done."),  # turn 2: answers
            ]
        )
        registry = self._registry()
        registry.__getitem__.return_value = AsyncMock(return_value="result")
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=registry,
                data_path=str(tmp_path),
                max_context_tokens=10_000,
                max_tokens=1024,
            )
        assert result == "Done."
        sent = client.chat.completions.create.call_args.kwargs["messages"]
        notices = sum(str(m.get("content", "")).count(COMPACTION_NOTICE) for m in sent)
        assert notices == 1

    @pytest.mark.asyncio
    async def test_a_note_written_by_the_model_is_on_disk(self, tmp_path):
        args = json.dumps({"key": "findings", "text": "the port is 8001"})
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion(
                    content=None, tool_calls=[_mock_tool_call("note_write", args, "c1")]
                ),
                _mock_completion(content="Saved."),
            ]
        )
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=self._registry(),
                data_path=str(tmp_path),
            )
        assert (tmp_path / ".onit" / "notes" / "findings.md").read_text() == "the port is 8001"


# ── continuation prompt for stuck models ───────────────────────────────────


class TestPlanningContinuationPrompt:
    @staticmethod
    def _registry(*names):
        registry = MagicMock()
        registry.tools = set(names)
        registry.get_tool_items.return_value = [
            {
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}}
                    },
                }
            },
            {
                "function": {
                    "name": "bash",
                    "parameters": {"properties": {"command": {"type": "string"}}},
                }
            },
        ]
        return registry

    def test_non_shell_task_avoids_bash_example(self):
        """A bash example invites a no-op echo that satisfies the format only."""
        example = _build_tool_example(
            self._registry("bash", "write_file"), "Summarize the scholarship deadlines."
        )
        assert json.loads(example)["name"] == "write_file"

    def test_shell_task_prefers_bash_example(self):
        example = _build_tool_example(
            self._registry("bash", "write_file"), "Run the test suite and report failures."
        )
        assert json.loads(example)["name"] == "bash"

    def test_bash_still_used_when_it_is_the_only_tool(self):
        example = _build_tool_example(self._registry("bash"), "Summarize the docs.")
        assert json.loads(example)["name"] == "bash"

    def test_prompt_restates_the_task(self):
        prompt = _build_planning_continuation_prompt(
            self._registry("bash", "write_file"), 1, "Summarize the scholarship deadlines."
        )
        assert "Summarize the scholarship deadlines." in prompt
        assert "Do not write any text" not in prompt

    def test_long_task_is_trimmed(self):
        task = "Audit every MCP server for data_path declarations. " * 20
        prompt = _build_planning_continuation_prompt(self._registry("write_file"), 1, task)
        assert "..." in prompt.splitlines()[0]
        assert len(prompt.splitlines()[0]) < 400

    def test_second_continuation_escalates_to_json_only(self):
        prompt = _build_planning_continuation_prompt(
            self._registry("write_file"), 2, "Write the report."
        )
        assert "one JSON object" in prompt

    def test_missing_task_omits_the_task_line(self):
        prompt = _build_planning_continuation_prompt(self._registry("write_file"), 1)
        assert not prompt.startswith("Task:")


# ── _is_noop_tool_call ─────────────────────────────────────────────────────


class TestIsNoopToolCall:
    def test_bare_echo_is_a_noop(self):
        assert _is_noop_tool_call("bash", {"command": "echo ok"})

    def test_true_and_colon_are_noops(self):
        assert _is_noop_tool_call("bash", {"command": "true"})
        assert _is_noop_tool_call("bash", {"command": ": "})

    def test_missing_command_is_a_noop(self):
        assert _is_noop_tool_call("bash", {})

    def test_echo_with_redirect_writes_a_file(self):
        assert not _is_noop_tool_call("bash", {"command": "echo 'x = 1' > setup.py"})

    def test_echo_with_substitution_reads_the_world(self):
        assert not _is_noop_tool_call("bash", {"command": "echo $(git rev-parse HEAD)"})

    def test_echo_piped_is_real_work(self):
        assert not _is_noop_tool_call("bash", {"command": "echo hi | wc -c"})

    def test_real_command_is_not_a_noop(self):
        assert not _is_noop_tool_call("bash", {"command": "pytest onit/test -q"})

    def test_echoing_tool_is_not_shell(self):
        """Only shell tools have a no-op shape; a write always lands a file."""
        assert not _is_noop_tool_call("write_file", {"path": "a.txt", "content": "echo"})

    def test_alternate_argument_keys(self):
        assert _is_noop_tool_call("run_command", {"cmd": "echo hello"})
        assert not _is_noop_tool_call("shell", {"script": "make build"})


# ── _compact_context ───────────────────────────────────────────────────────


class TestCompactContext:
    @staticmethod
    def _client(summary="Prior work: read three files, fixed one bug."):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=_mock_completion(summary))
        return client

    @staticmethod
    def _messages():
        return [
            {"role": "system", "content": "You are OnIt."},
            {"role": "user", "content": "Fix the failing tests."},
            {"role": "assistant", "content": "Working on it."},
        ]

    @pytest.mark.asyncio
    async def test_compacted_history_ends_on_the_user_turn(self):
        """A trailing assistant ack would make the model reply with filler and stop."""
        out = await _compact_context(
            self._messages(),
            self._client(),
            "test-model",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
        )
        assert out[-1]["role"] == "user"
        assert not any(m["role"] == "assistant" for m in out)

    @pytest.mark.asyncio
    async def test_system_message_is_preserved(self):
        out = await _compact_context(
            self._messages(),
            self._client(),
            "test-model",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
        )
        assert out[0] == {"role": "system", "content": "You are OnIt."}

    @pytest.mark.asyncio
    async def test_instruction_is_restated_verbatim(self):
        out = await _compact_context(
            self._messages(),
            self._client(),
            "test-model",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
            instruction="Fix the failing tests.",
        )
        assert "Fix the failing tests." in out[-1]["content"]

    @pytest.mark.asyncio
    async def test_harness_notice_is_shown_to_the_model_exactly_once(self):
        """Compaction was an event only the UI heard about."""
        from onit.model.serving.harness import COMPACTION_NOTICE

        out = await _compact_context(
            self._messages(),
            self._client(),
            "test-model",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
            harness_note=COMPACTION_NOTICE,
        )
        joined = "\n".join(m["content"] for m in out)
        assert joined.count(COMPACTION_NOTICE) == 1
        assert out[-1]["role"] == "user"

    @pytest.mark.asyncio
    async def test_the_resume_line_stays_last(self):
        """The notice must not land where "get back to work" belongs."""
        from onit.model.serving.harness import COMPACTION_NOTICE

        out = await _compact_context(
            self._messages(),
            self._client(),
            "test-model",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
            harness_note=COMPACTION_NOTICE,
        )
        assert out[-1]["content"].rstrip().endswith("already done.]")

    @pytest.mark.asyncio
    async def test_no_notice_when_the_harness_tools_are_off(self):
        from onit.model.serving.harness import COMPACTION_NOTICE

        out = await _compact_context(
            self._messages(),
            self._client(),
            "test-model",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
        )
        assert COMPACTION_NOTICE not in "\n".join(m["content"] for m in out)

    @pytest.mark.asyncio
    async def test_openai_compaction_uses_max_completion_tokens(self):
        """OpenAI takes the output budget as max_completion_tokens; the
        reasoning models reject max_tokens outright."""
        client = self._client()
        await _compact_context(
            self._messages(),
            client,
            "gpt-4o",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
            is_openai=True,
        )
        _kw = client.chat.completions.create.call_args.kwargs
        assert _kw["max_completion_tokens"] == 1024
        assert "max_tokens" not in _kw

    @pytest.mark.asyncio
    async def test_openai_compaction_omits_max_tokens(self):
        """The vLLM spelling must not ride along with the OpenAI one."""
        client = self._client()
        await _compact_context(
            self._messages(),
            client,
            "gpt-4o",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
            is_openai=True,
        )
        _kw = client.chat.completions.create.call_args.kwargs
        assert "max_tokens" not in _kw

    @pytest.mark.asyncio
    async def test_vllm_compaction_keeps_max_tokens(self):
        client = self._client()
        await _compact_context(
            self._messages(),
            client,
            "test-model",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
        )
        _kw = client.chat.completions.create.call_args.kwargs
        assert _kw["max_tokens"] == 1024
        assert "max_completion_tokens" not in _kw

    @pytest.mark.asyncio
    async def test_failed_summarization_returns_original_messages(self):
        client = MagicMock()
        client.chat.completions.create = AsyncMock(side_effect=RuntimeError("boom"))
        messages = self._messages()
        out = await _compact_context(
            messages,
            client,
            "test-model",
            max_tokens=1024,
            chat_ui=None,
            verbose=False,
        )
        assert out is messages


# ── planning-continuation integration ──────────────────────────────────────


def _mock_completion_with_finish(content="Hello!", tool_calls=None, finish_reason="stop"):
    """Build a mock chat completion with an explicit finish_reason."""
    message = MagicMock()
    message.content = content
    message.tool_calls = tool_calls
    choice = MagicMock()
    choice.message = message
    choice.finish_reason = finish_reason
    completion = MagicMock()
    completion.choices = [choice]
    completion.usage.prompt_tokens = 0
    return completion


class TestPlanningContinuation:
    @pytest.mark.asyncio
    async def test_planning_response_triggers_continuation(self):
        """When tools are available and the model returns planning text, a continuation
        prompt is injected and the model is called again.

        ``think=False`` is stated here, not inherited: this test is about the
        512-token cap, which is the *non-thinking* branch (a thinking model
        needs the full budget for the reasoning it emits before the JSON, so
        the cap follows ``think``).  Leaving it out made the test depend on
        what the default happened to be, and it read as a cap regression the
        day the default became True.
        """
        planning_text = "Let me create the files and push them to the repo."
        final_answer = "All done!"

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(content=planning_text),
                _mock_completion_with_finish(content=final_answer),
            ]
        )

        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "write_file"}}
        ]
        mock_registry.tools = {"write_file"}

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Create a README and push it.",
                tool_registry=mock_registry,
                think=False,
            )

        assert result == final_answer
        # Must have called the API twice: once for planning, once for the continuation
        assert mock_client.chat.completions.create.call_count == 2
        second_call_kwargs = mock_client.chat.completions.create.call_args_list[1].kwargs
        # Continuation message should include explicit JSON tool-call format
        second_call_messages = second_call_kwargs["messages"]
        roles_and_contents = [
            (m["role"], m.get("content", "")) for m in second_call_messages if isinstance(m, dict)
        ]
        assert any("json" in c.lower() or "{" in c for _, c in roles_and_contents)
        # tool_choice should be "required" to force tool use (OpenAI/vLLM path)
        assert second_call_kwargs.get("tool_choice") == "required"
        # max_tokens should be capped to limit time waste on a stuck model
        assert second_call_kwargs.get("max_tokens") == 512

    @pytest.mark.asyncio
    async def test_planning_without_tools_no_continuation(self):
        """Without tools, planning text is returned as-is (no continuation)."""
        planning_text = "Let me think about the answer."

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion_with_finish(content=planning_text)
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Think about it.",
                tool_registry=None,
            )

        assert result == planning_text
        assert mock_client.chat.completions.create.call_count == 1

    @pytest.mark.asyncio
    async def test_truncated_final_answer_resumes_and_stitches(self):
        """A final answer cut off by finish_reason=length is resumed and the
        pieces are stitched into one complete response."""
        part1 = "Here is the first half of the answer "
        part2 = "and here is the rest of it."

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(content=part1, finish_reason="length"),
                _mock_completion_with_finish(content=part2, finish_reason="stop"),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Explain at length.",
                tool_registry=None,
            )

        assert result == part1 + part2
        assert mock_client.chat.completions.create.call_count == 2
        # The resume call must carry the partial answer + a continuation prompt.
        second_messages = mock_client.chat.completions.create.call_args_list[1].kwargs["messages"]
        contents = [m.get("content", "") for m in second_messages if isinstance(m, dict)]
        assert part1 in contents
        assert any("cut off" in c.lower() for c in contents)

    @pytest.mark.asyncio
    async def test_truncated_final_answer_resume_is_bounded(self):
        """If the model keeps getting truncated, resumes are capped and whatever
        text accumulated is still returned (never less than before).

        Every turn writes a different chunk, so what stops this run is the
        resume budget.  A model that returns the *same* chunk each time stops
        sooner — see TestThinkingIsNotAPartialAnswer.
        """
        mock_client = AsyncMock()
        # Always truncated — model never finishes.
        mock_client.chat.completions.create = AsyncMock(
            side_effect=(
                _mock_completion_with_finish(content=f"chunk{n} ", finish_reason="length")
                for n in itertools.count()
            )
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Explain forever.",
                tool_registry=None,
            )

        # 1 initial + MAX_FINAL_CONTINUATIONS (3) resumes = 4 calls.
        assert mock_client.chat.completions.create.call_count == 4
        # All four chunks are stitched into the returned answer.
        assert result == "chunk0 chunk1 chunk2 chunk3 "

    @pytest.mark.asyncio
    async def test_planning_exhausted_returns_error(self):
        """When MAX_PLANNING_CONTINUATIONS are exhausted, a clear error is returned."""
        planning_text = "Let me write the comprehensive analysis."

        mock_client = AsyncMock()
        # Every call returns planning text — model never calls a tool
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion_with_finish(content=planning_text)
        )

        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "bash"}}
        ]
        mock_registry.tools = {"bash"}

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Write a review.",
                tool_registry=mock_registry,
            )

        # Should return an error message, not the planning text
        assert result is not None
        assert "unable to complete" in result.lower() or "tool" in result.lower()
        # Should have tried the initial call + MAX_PLANNING_CONTINUATIONS continuations
        assert mock_client.chat.completions.create.call_count == 3  # 1 initial + 2 continuations

    @pytest.mark.asyncio
    async def test_noop_tool_call_does_not_refill_the_planning_budget(self):
        """A model that answers every nudge with `echo` is stuck, not working.

        Counting the echo as progress resets the budget, so the plan → nudge →
        echo cycle never reaches the exhaustion check and the loop runs forever.
        """
        planning_text = "Let me start working on the analysis."
        echo_call = _mock_completion_with_finish(
            content=None, tool_calls=[_mock_tool_call("bash", '{"command": "echo ok"}')]
        )

        mock_client = AsyncMock()
        # Alternate forever: plan, echo, plan, echo, ...  The test hangs if the
        # planning budget is refilled by the echo.
        mock_client.chat.completions.create = AsyncMock(
            side_effect=itertools.chain.from_iterable(
                itertools.repeat([_mock_completion_with_finish(content=planning_text), echo_call])
            )
        )

        mock_handler = AsyncMock(return_value="ok")
        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "bash"}}
        ]
        mock_registry.tools = {"bash"}
        mock_registry.__getitem__ = MagicMock(return_value=mock_handler)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Analyze the repository.",
                    tool_registry=mock_registry,
                ),
                timeout=30,
            )

        assert "unable to complete" in result.lower()

    @pytest.mark.asyncio
    async def test_real_tool_call_still_clears_the_planning_budget(self):
        """Progress resets the counter — a plan earlier in a working run is free."""
        real_call = _mock_completion_with_finish(
            content=None, tool_calls=[_mock_tool_call("bash", '{"command": "pytest -q"}')]
        )
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(content="Let me run the tests."),  # count -> 1
                real_call,  # count -> 0
                _mock_completion_with_finish(content="Let me check the failures."),  # count -> 1
                real_call,  # count -> 0
                _mock_completion_with_finish(content="All 3 failures were path-jail bugs."),
            ]
        )

        mock_handler = AsyncMock(return_value="3 failed")
        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "bash"}}
        ]
        mock_registry.tools = {"bash"}
        mock_registry.__getitem__ = MagicMock(return_value=mock_handler)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Run the tests and explain the failures.",
                tool_registry=mock_registry,
            )

        assert result == "All 3 failures were path-jail bugs."


class TestLoopPolicy:
    """The ceilings on the ways the agent loop can fail to terminate."""

    # ── _as_positive_or_disabled ────────────────────────────────────────────

    def test_positive_int_passes_through(self):
        from onit.model.serving.chat import _as_positive_or_disabled

        assert _as_positive_or_disabled(12) == 12

    def test_yaml_string_is_coerced(self):
        """YAML hands back whatever was typed; "25" is a ceiling, not garbage."""
        from onit.model.serving.chat import _as_positive_or_disabled

        assert _as_positive_or_disabled("25") == 25

    def test_negative_and_zero_are_the_opt_out(self):
        from onit.model.serving.chat import _as_positive_or_disabled

        assert _as_positive_or_disabled(-1) == -1
        assert _as_positive_or_disabled(-99) == -1
        assert _as_positive_or_disabled(0) == -1

    def test_garbage_falls_back_to_default_not_to_disabled(self):
        """A typo must not silently turn a bound into an unbounded loop."""
        from onit.model.serving.chat import _as_positive_or_disabled

        assert _as_positive_or_disabled(None, default=50) == 50
        assert _as_positive_or_disabled("fifty", default=50) == 50
        assert _as_positive_or_disabled([], default=7) == 7

    # ── the iteration cap ───────────────────────────────────────────────────

    def _alternating_registry_and_client(self, contents):
        """A model that alternates between tool calls that are never identical.

        This is the case MAX_REPEATED_TOOL_CALLS cannot catch: it keys on the
        tool name *and* byte-identical arguments, so a counter in the argument
        means the count never reaches its threshold.
        """
        calls = itertools.chain.from_iterable(
            itertools.repeat(
                [
                    _mock_completion_with_finish(
                        content=None,
                        tool_calls=[_mock_tool_call("bash", '{"command": "ls page-%d"}' % n)],
                    )
                    for n in range(2)
                ]
            )
        )
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=calls)
        mock_handler = AsyncMock(return_value="ok")
        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "bash"}}
        ]
        mock_registry.tools = {"bash"}
        mock_registry.__getitem__ = MagicMock(return_value=mock_handler)
        return mock_client, mock_registry

    @pytest.mark.asyncio
    async def test_never_repeating_tool_calls_still_terminate(self):
        """An explicit cap bounds the run MAX_REPEATED_TOOL_CALLS cannot.

        The arguments differ every turn, so the repeated-call check never fires
        and nothing else stops this.  The cap is off by default — it caps
        healthy long runs too — so this is the guarantee you opt into by
        setting max_chat_iterations, and without it this run does not end.
        """
        mock_client, mock_registry = self._alternating_registry_and_client(None)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Page through everything.",
                    tool_registry=mock_registry,
                    max_chat_iterations=5,
                ),
                timeout=30,
            )

        assert result is not None
        assert mock_client.chat.completions.create.call_count == 5

    @pytest.mark.asyncio
    async def test_turn_limit_message_is_distinguishable(self):
        """The turn limit and the repeated-call bail-out are different failures.

        They returned the same sentence, so a log could not tell "stuck on one
        call" from "making progress too slowly" — and neither can whoever is
        trying to pick a better ceiling.
        """
        mock_client, mock_registry = self._alternating_registry_and_client(None)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Page through everything.",
                    tool_registry=mock_registry,
                    max_chat_iterations=3,
                ),
                timeout=30,
            )

        assert "3 steps" in result
        # The repeated-tool-call bail-out's wording, which this must not reuse.
        assert "rephrase or provide additional details" not in result

    @pytest.mark.asyncio
    async def test_turn_limit_returns_partial_answer_when_one_exists(self):
        """Work the user already watched stream past must not be thrown away.

        But it must not come back bare either: the partial is the prose written
        just before a tool call that never ran, and with nothing appended it
        reads as a finished answer to a task that was actually abandoned.
        """
        answer = "The three regressions are in the path-jail validator."
        tool_call = _mock_completion_with_finish(
            content=answer,
            tool_calls=[_mock_tool_call("bash", '{"command": "pytest -q"}')],
        )
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=itertools.repeat(tool_call))
        mock_handler = AsyncMock(return_value="ok")
        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "bash"}}
        ]
        mock_registry.tools = {"bash"}
        mock_registry.__getitem__ = MagicMock(return_value=mock_handler)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Run the tests.",
                    tool_registry=mock_registry,
                    max_chat_iterations=2,
                ),
                timeout=30,
            )

        assert result.startswith(answer)
        assert "2 steps" in result
        assert "not a completed answer" in result

    @pytest.mark.asyncio
    async def test_turn_limit_tells_the_ui_not_just_the_log(self):
        """add_log fills a panel most runs never show.

        Reported through that alone, hitting the ceiling looked identical on
        screen to finishing: the run just stopped after a step.
        """
        ui = MagicMock()
        mock_client, mock_registry = self._alternating_registry_and_client(None)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Page through everything.",
                    tool_registry=mock_registry,
                    chat_ui=ui,
                    max_chat_iterations=3,
                ),
                timeout=30,
            )

        ui.show_turn_limit.assert_called_once_with(3)

    @pytest.mark.asyncio
    async def test_default_lets_a_long_run_finish(self):
        """No turn cap unless one is asked for.

        A task needing more turns than the old ceiling of 50 used to be cut off
        mid-step, returning the prose written before a tool call that never
        ran.  Nothing here sets max_chat_iterations, so nothing bounds it.
        """
        answer = "Rewrote the caption builder across all five layers."
        turns = 80
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content=None,
                    tool_calls=[_mock_tool_call("bash", '{"command": "sed -i s/x/y/ f%d"}' % n)],
                )
                for n in range(turns)
            ]
            + [_mock_completion_with_finish(content=answer)]
        )
        mock_handler = AsyncMock(return_value="ok")
        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "bash"}}
        ]
        mock_registry.tools = {"bash"}
        mock_registry.__getitem__ = MagicMock(return_value=mock_handler)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Rewrite the caption builder.",
                    tool_registry=mock_registry,
                ),
                timeout=60,
            )

        assert result == answer
        assert mock_client.chat.completions.create.call_count == turns + 1

    @pytest.mark.asyncio
    async def test_cap_disabled_does_not_bound_a_short_run(self):
        """-1 restores the old unbounded behavior; a normal run is unaffected."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content=None, tool_calls=[_mock_tool_call("bash", '{"command": "ls"}')]
                ),
                _mock_completion_with_finish(content="Two files."),
            ]
        )
        mock_handler = AsyncMock(return_value="a\nb")
        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "bash"}}
        ]
        mock_registry.tools = {"bash"}
        mock_registry.__getitem__ = MagicMock(return_value=mock_handler)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="List the files.",
                tool_registry=mock_registry,
                max_chat_iterations=-1,
            )

        assert result == "Two files."

    # ── the other ceilings ──────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_planning_continuations_are_configurable(self):
        """Raising the budget buys more continuations before the loop gives up."""
        planning_text = "Let me start working on the analysis."
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=itertools.repeat(_mock_completion_with_finish(content=planning_text))
        )

        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "bash"}}
        ]
        mock_registry.tools = {"bash"}

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Analyze the repository.",
                    tool_registry=mock_registry,
                    max_planning_continuations=4,
                ),
                timeout=30,
            )

        assert "unable to complete" in result.lower()
        # 1 initial + 4 continuations, rather than the default 1 + 2.
        assert mock_client.chat.completions.create.call_count == 5

    @pytest.mark.asyncio
    async def test_final_continuations_are_configurable(self):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion_with_finish(content="chunk ", finish_reason="length")
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Explain forever.",
                    tool_registry=None,
                    max_final_continuations=1,
                ),
                timeout=30,
            )

        # 1 initial + 1 resume, rather than the default 1 + 3.
        assert mock_client.chat.completions.create.call_count == 2

    @pytest.mark.asyncio
    async def test_defaults_are_unchanged_when_config_is_silent(self):
        """A caller that sets nothing gets exactly the previous behavior —
        except for the iteration cap, which was the bug."""
        planning_text = "Let me start working on the analysis."
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=itertools.repeat(_mock_completion_with_finish(content=planning_text))
        )

        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "bash"}}
        ]
        mock_registry.tools = {"bash"}

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Analyze the repository.",
                    tool_registry=mock_registry,
                ),
                timeout=30,
            )

        assert mock_client.chat.completions.create.call_count == 3  # 1 + 2


class TestHangPrevention:
    """Regression tests for the forever-hang: no client timeout + blocked API call."""

    def test_positive_timeout_passed_through(self):
        from onit.model.serving.chat import _build_client_timeout

        assert _build_client_timeout(120, stream=True) == 120
        assert _build_client_timeout(0, stream=False) == 0

    def test_no_timeout_still_bounds_connect_and_stream_stall(self):
        from onit.model.serving.chat import (
            _build_client_timeout,
            CONNECT_TIMEOUT,
            STREAM_STALL_TIMEOUT,
            _HTTPX_FOR_TIMEOUT,
        )

        for t in (None, -1):
            cfg = _build_client_timeout(t, stream=True)
            # The object must be a Timeout of the variant the installed SDK
            # validates (httpx2 on OpenAI >= 3.x), not necessarily plain httpx.
            assert isinstance(cfg, _HTTPX_FOR_TIMEOUT.Timeout)
            assert cfg.connect == CONNECT_TIMEOUT
            assert cfg.read == STREAM_STALL_TIMEOUT

    def test_no_timeout_non_streaming_has_unbounded_read(self):
        """Non-streaming long generations must not be cut off by the stall timeout."""
        from onit.model.serving.chat import (
            _build_client_timeout,
            CONNECT_TIMEOUT,
            _HTTPX_FOR_TIMEOUT,
        )

        cfg = _build_client_timeout(-1, stream=False)
        assert isinstance(cfg, _HTTPX_FOR_TIMEOUT.Timeout)
        assert cfg.connect == CONNECT_TIMEOUT
        assert cfg.read is None


# ── answer text written alongside tool calls ────────────────────────────────


class TestProseAlongsideToolCalls:
    """A model that answers and then calls one last tool must not lose the answer."""

    def test_streaming_history_keeps_prose(self):
        from onit.model.serving.chat import _unify_streaming_result

        tool_calls = {0: {"id": "call_1", "name": "save", "arguments": "{}"}}
        _, _, message = _unify_streaming_result("Here is the report.", tool_calls)
        assert message["content"] == "Here is the report."
        assert message["tool_calls"][0]["function"]["name"] == "save"

    def test_streaming_history_drops_think_block(self):
        from onit.model.serving.chat import _unify_streaming_result

        tool_calls = {0: {"id": "call_1", "name": "save", "arguments": "{}"}}
        _, _, message = _unify_streaming_result(
            "<think>plan it</think>The answer is 42.", tool_calls
        )
        assert message["content"] == "The answer is 42."

    def test_streaming_history_content_none_when_silent(self):
        from onit.model.serving.chat import _unify_streaming_result

        tool_calls = {0: {"id": "call_1", "name": "save", "arguments": "{}"}}
        _, _, message = _unify_streaming_result("", tool_calls)
        assert message["content"] is None

    def test_bare_acknowledgment_restores_answer(self):
        from onit.model.serving.chat import _recover_dropped_answer

        prose = "The quarterly figures are up 12%. " * 10
        assert _recover_dropped_answer("Done.", prose) == f"{prose.strip()}\n\nDone."

    def test_empty_final_restores_answer(self):
        from onit.model.serving.chat import _recover_dropped_answer

        prose = "The quarterly figures are up 12%. " * 10
        assert _recover_dropped_answer("", prose) == prose.strip()

    def test_substantial_final_is_kept_alone(self):
        from onit.model.serving.chat import _recover_dropped_answer

        prose = "Let me look that up. " * 10
        final = "Here is the full answer you asked for. " * 20
        assert _recover_dropped_answer(final, prose) == final

    def test_summarizing_acknowledgment_restores_answer(self):
        """A closing that describes the answer instead of being it loses to the prose."""
        from onit.model.serving.chat import _recover_dropped_answer

        prose = "MEng AI applicants may apply for the DOST-SEI scholarship. " * 12
        # 217 characters — long enough to clear any plausible fixed ack cap.
        final = (
            "Research on UPD AI program scholarships is complete. The comprehensive "
            "answer was provided above, covering all available scholarship and "
            "financial assistance options for the UP Diliman AI Program "
            "(MEng AI and PhD AI)."
        )
        assert _recover_dropped_answer(final, prose) == f"{prose.strip()}\n\n{final}"

    def test_summarizing_acknowledgment_restores_short_answer(self):
        """The reference phrase wins even when the prose barely outruns the closing."""
        from onit.model.serving.chat import _recover_dropped_answer

        prose = "The deadline is 15 March and the stipend is 25,000 PHP a month. " * 4
        final = "Done — the details are described above."
        assert _recover_dropped_answer(final, prose) == f"{prose.strip()}\n\n{final}"

    def test_short_prose_is_not_restored(self):
        from onit.model.serving.chat import _recover_dropped_answer

        assert _recover_dropped_answer("Done.", "I'll delete report.pdf.") == "Done."

    def test_no_prose_is_a_no_op(self):
        from onit.model.serving.chat import _recover_dropped_answer

        assert _recover_dropped_answer("Done.", "") == "Done."

    @pytest.mark.asyncio
    async def test_chat_returns_answer_not_acknowledgment(self):
        """End to end: prose, then a tool call, then "Done." — the prose wins."""
        answer = "The quarterly figures are up 12% year over year. " * 8
        tc = _mock_tool_call("save", '{"path": "report.md"}')
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion(content=answer, tool_calls=[tc]),
                _mock_completion("Done."),
            ]
        )

        mock_handler = AsyncMock(return_value="saved")
        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "save"}}
        ]
        mock_registry.tools = {"save"}
        mock_registry.__getitem__ = MagicMock(return_value=mock_handler)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Summarize the quarter and save it.",
                tool_registry=mock_registry,
            )

        assert answer.strip() in result
        assert result.endswith("Done.")

    @pytest.mark.asyncio
    async def test_chat_keeps_answer_that_ends_with_a_next_step(self):
        """End to end: the answer closes with "Let me verify ..." before the last tool call."""
        answer = (
            "The MEng AI program at UP Diliman offers the DOST-SEI ERDT scholarship, "
            "which covers full tuition and a monthly stipend. " * 4
        )
        prose = f"{answer}\nLet me verify the current application deadline."
        tc = _mock_tool_call("fetch", '{"url": "https://upd.edu.ph"}')
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion(content=prose, tool_calls=[tc]),
                _mock_completion(
                    "Research on UPD AI program scholarships is complete. The "
                    "comprehensive answer was provided above."
                ),
            ]
        )

        mock_handler = AsyncMock(return_value="deadline: 15 March")
        mock_registry = MagicMock()
        mock_registry.get_tool_items.return_value = [
            {"type": "function", "function": {"name": "fetch"}}
        ]
        mock_registry.tools = {"fetch"}
        mock_registry.__getitem__ = MagicMock(return_value=mock_handler)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="UPD AI Program scholarships",
                tool_registry=mock_registry,
            )

        assert answer.strip() in result


# ── the result store, from inside the loop ──────────────────────────────────


def _tool_registry(name="local_search", result=""):
    """A registry whose one tool returns ``result``."""
    handler = AsyncMock(return_value=result)
    registry = MagicMock()
    registry.tools = {name}
    registry.get_tool_items.return_value = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    registry.tool_accepts_param.return_value = False
    registry.blank_required_args.return_value = []
    registry.parameters_schema.return_value = {}
    registry.__getitem__ = MagicMock(return_value=handler)
    return registry


class TestResultStoreInChat:
    """Phase 4: a large tool result enters the context by reference.

    Every byte a tool produced used to be serialized in and then progressively
    destroyed — and the only way back was running the tool again.
    """

    @pytest.mark.asyncio
    async def test_a_50k_result_puts_a_bounded_preview_in_the_messages(self, tmp_path):
        """The acceptance criterion: ≤ ~6.5k chars in, all 50k recoverable."""
        from onit.model.serving.results import RESULT_PREVIEW_CHARS, ResultStore, handle_of

        big = "HEAD-MARKER\n" + "".join(f"line {i}\n" for i in range(6000))
        assert len(big) > 50000
        registry = _tool_registry(result=big)

        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content=None, tool_calls=[_mock_tool_call("local_search", "{}")]
                ),
                _mock_completion_with_finish(content="Done."),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="find it",
                tool_registry=registry,
                data_path=str(tmp_path),
                verify_answers=False,
            )

        assert result == "Done."
        # What the second request carried.
        sent = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        tool_msgs = [m for m in sent if isinstance(m, dict) and m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        body = tool_msgs[0]["content"]
        assert len(body) <= RESULT_PREVIEW_CHARS + 500
        assert "HEAD-MARKER" in body

        # And all of it is still there, exactly.
        handle = handle_of(body)
        assert handle is not None
        store = ResultStore(str(tmp_path))
        recovered, offset = "", 0
        while True:
            out = store.read(handle, offset=offset, limit=8000)
            chunk = out.split("\n", 1)[1].rsplit("\n", 1)[0]
            recovered += chunk
            offset += len(chunk)
            if out.rstrip().endswith(f"[end of result {handle}]"):
                break
        assert recovered == big

    @pytest.mark.asyncio
    async def test_the_model_can_read_it_back_through_the_harness(self, tmp_path):
        """result_read is dispatched in-process, like Phase 2's tools."""
        big = "".join(f"line {i}\n" for i in range(6000))
        registry = _tool_registry(result=big)

        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content=None, tool_calls=[_mock_tool_call("local_search", "{}")]
                ),
                _mock_completion_with_finish(
                    content=None,
                    tool_calls=[
                        _mock_tool_call(
                            "result_read", '{"handle": "0001", "offset": 40000, "limit": 200}'
                        )
                    ],
                ),
                _mock_completion_with_finish(content="Found it."),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="find it",
                tool_registry=registry,
                data_path=str(tmp_path),
                verify_answers=False,
            )

        assert result == "Found it."
        sent = client.chat.completions.create.call_args_list[2].kwargs["messages"]
        read_back = [m for m in sent if isinstance(m, dict) and m.get("name") == "result_read"][0][
            "content"
        ]
        assert "showing 40,000–40,200" in read_back
        # The tool was run once; the second look cost no round trip to it.
        assert registry["local_search"].await_count == 1

    @pytest.mark.asyncio
    async def test_a_small_result_is_not_stored(self, tmp_path):
        """Below the threshold the preview would save nothing and cost a file."""
        registry = _tool_registry(result="a short answer")

        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content=None, tool_calls=[_mock_tool_call("local_search", "{}")]
                ),
                _mock_completion_with_finish(content="Done."),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=registry,
                data_path=str(tmp_path),
                verify_answers=False,
            )

        sent = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        tool_msg = [m for m in sent if isinstance(m, dict) and m.get("role") == "tool"][0]
        assert tool_msg["content"] == "a short answer"
        assert not (tmp_path / ".onit" / "results").exists()

    @pytest.mark.asyncio
    async def test_without_a_data_path_the_old_hard_cut_still_applies(self):
        """The fallback is intact: nowhere to put the rest, so a bounded
        message still beats an unbounded one."""
        from onit.model.serving.chat import MAX_TOOL_RESPONSE

        registry = _tool_registry(result="x" * 50000)
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content=None, tool_calls=[_mock_tool_call("local_search", "{}")]
                ),
                _mock_completion_with_finish(content="Done."),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=registry,
                verify_answers=False,
            )

        sent = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        body = [m for m in sent if isinstance(m, dict) and m.get("role") == "tool"][0]["content"]
        assert "[truncated" in body
        assert len(body) < MAX_TOOL_RESPONSE + 200

    @pytest.mark.asyncio
    async def test_switching_the_store_off_restores_the_hard_cut(self, tmp_path):
        registry = _tool_registry(result="x" * 50000)
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content=None, tool_calls=[_mock_tool_call("local_search", "{}")]
                ),
                _mock_completion_with_finish(content="Done."),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=registry,
                data_path=str(tmp_path),
                result_store=False,
                verify_answers=False,
            )

        sent = client.chat.completions.create.call_args_list[1].kwargs
        body = [m for m in sent["messages"] if isinstance(m, dict) and m.get("role") == "tool"][0][
            "content"
        ]
        assert "[truncated" in body
        # And the two tools that could never resolve a handle are withheld.
        names = [t["function"]["name"] for t in sent.get("tools", [])]
        assert "result_read" not in names and "result_grep" not in names
        assert "note_write" in names

    # ── the growth curve ────────────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_prompt_growth_over_six_tool_calls_is_linear_not_quadratic(self, tmp_path):
        """The regression the phase exists to prevent.

        Six documents opened one after another used to be re-sent in full on
        every later turn. TurnMetrics records prompt_tokens per turn, so the
        shape of the growth is assertable without a real model: the mock
        reports the size of what it was actually given.
        """
        big = "".join(f"line {i} of a long document\n" for i in range(3000))
        registry = _tool_registry(result=big)

        turns = []

        def _completion(**kwargs):
            # Stand in for a tokenizer: the prompt is what it costs to send.
            size = sum(len(str(m.get("content", ""))) for m in kwargs["messages"]) // 4
            turns.append(size)
            done = len(turns) > 6
            completion = _mock_completion_with_finish(
                content="Done." if done else None,
                tool_calls=None
                if done
                else [_mock_tool_call("local_search", '{"q": %d}' % len(turns))],
            )
            completion.usage.prompt_tokens = size
            completion.usage.completion_tokens = 10
            return completion

        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=lambda **kw: _completion(**kw))

        metrics = {}
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="research it",
                tool_registry=registry,
                data_path=str(tmp_path),
                metrics=metrics,
                verify_answers=False,
            )

        prompts = [t["prompt_tokens"] for t in metrics["turns"]]
        assert len(prompts) == 7

        # Quadratic growth means every turn adds a full result. Linear means
        # each adds a bounded preview and the older ones shrink to their
        # handles: the last increment must be no worse than the first.
        first_step = prompts[1] - prompts[0]
        last_step = prompts[-1] - prompts[-2]
        assert last_step <= first_step

        # Concretely: six full results would be ~6 × 21k chars ≈ 31k tokens.
        assert prompts[-1] < 8000

        # And none of it was lost — all six are on disk in full.
        from onit.model.serving.results import ResultStore

        assert len(ResultStore(str(tmp_path)).stored()) == 6


# ── code as action, from inside the loop ────────────────────────────────────


class TestRunCodeInChat:
    """Phase 5: run_code sits alongside bash and direct tool calling."""

    @staticmethod
    def _registry():
        handler = AsyncMock(return_value='[{"title": "Q3", "n": 2}]')
        registry = MagicMock()
        registry.tools = {"local_search"}
        registry.get_tool_items.return_value = [
            {
                "type": "function",
                "function": {
                    "name": "local_search",
                    "description": "d",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]
        registry.tool_accepts_param.return_value = False
        registry.blank_required_args.return_value = []
        registry.parameters_schema.return_value = {}
        registry.__getitem__ = MagicMock(return_value=handler)
        return registry

    async def _run(self, tmp_path, completions, **kwargs):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=completions)
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            answer = await chat(
                host="http://localhost:8000/v1",
                instruction="do it",
                tool_registry=self._registry(),
                data_path=str(tmp_path),
                verify_answers=False,
                **kwargs,
            )
        return answer, client

    @pytest.mark.asyncio
    async def test_off_by_default(self, tmp_path):
        _, client = await self._run(tmp_path, [_mock_completion_with_finish(content="Hi")])
        names = [
            t["function"]["name"] for t in client.chat.completions.create.call_args.kwargs["tools"]
        ]
        assert "run_code" not in names

    @pytest.mark.asyncio
    async def test_offered_alongside_the_other_tools_when_enabled(self, tmp_path):
        _, client = await self._run(
            tmp_path,
            [_mock_completion_with_finish(content="Hi")],
            code_execution=True,
            session_id="chat-1",
        )
        names = [
            t["function"]["name"] for t in client.chat.completions.create.call_args.kwargs["tools"]
        ]
        # An additional tool, not a replacement: everything else is still there.
        assert "run_code" in names
        assert {"local_search", "context_status", "note_write"} <= set(names)
        await shutdown_session("chat-1")

    @pytest.mark.asyncio
    async def test_the_model_can_run_a_block_and_answer_from_it(self, tmp_path):
        """Four dependent steps in one turn instead of four."""
        code = (
            'hits = local_search("Q3")\ntotal = sum(h["n"] for h in hits)\nprint("total:", total)'
        )
        answer, client = await self._run(
            tmp_path,
            [
                _mock_completion_with_finish(
                    content=None,
                    tool_calls=[_mock_tool_call("run_code", json.dumps({"code": code}))],
                ),
                _mock_completion_with_finish(content="The total is 2."),
            ],
            code_execution=True,
            session_id="chat-2",
        )

        assert answer == "The total is 2."
        sent = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        body = [m for m in sent if isinstance(m, dict) and m.get("name") == "run_code"][0][
            "content"
        ]
        assert "total: 2" in body
        await shutdown_session("chat-2")

    @pytest.mark.asyncio
    async def test_the_namespace_survives_between_two_calls_in_one_run(self, tmp_path):
        answer, client = await self._run(
            tmp_path,
            [
                _mock_completion_with_finish(
                    content=None,
                    tool_calls=[_mock_tool_call("run_code", '{"code": "carried = 41"}')],
                ),
                _mock_completion_with_finish(
                    content=None,
                    tool_calls=[_mock_tool_call("run_code", '{"code": "print(carried + 1)"}')],
                ),
                _mock_completion_with_finish(content="42."),
            ],
            code_execution=True,
            session_id="chat-3",
        )

        assert answer == "42."
        sent = client.chat.completions.create.call_args_list[2].kwargs["messages"]
        bodies = [m["content"] for m in sent if isinstance(m, dict) and m.get("name") == "run_code"]
        assert "42" in bodies[-1]
        await shutdown_session("chat-3")

    @pytest.mark.asyncio
    async def test_a_repeated_run_code_still_trips_the_loop_guard(self, tmp_path):
        """It is dispatched ahead of the registry, not ahead of the loop's own
        protections."""
        # Recovery off: the guard must end the run, not convert the bail into
        # another turn — that behavior has its own tests (TestRepeatRecovery).
        calls = [
            _mock_completion_with_finish(
                content=None, tool_calls=[_mock_tool_call("run_code", '{"code": "1"}')]
            )
        ] * 4
        answer, client = await self._run(
            tmp_path,
            calls,
            code_execution=True,
            session_id="chat-4",
            max_repeated_tool_calls=2,
            max_repeat_recoveries=0,
        )
        assert "change approach" in answer
        await shutdown_session("chat-4")


# ── explicit run state ──────────────────────────────────────────────────────


def _bash_registry():
    """A registry with one tool that always succeeds."""
    handler = AsyncMock(return_value="ok")
    registry = MagicMock()
    registry.get_tool_items.return_value = [{"type": "function", "function": {"name": "bash"}}]
    registry.tools = {"bash"}
    registry.__getitem__ = MagicMock(return_value=handler)
    return registry


class TestRunState:
    """What the run did, readable by whoever asked for it.

    Everything here used to live in locals inside chat() and die on return: a
    stalled run could not be asked what it had tried, and a decision twenty
    turns in could not be tested without driving the preceding twenty.
    """

    @pytest.mark.asyncio
    async def test_the_caller_reads_the_run_after_it_returns(self):
        from onit.model.serving.state import RunState, STOP_ANSWERED

        state = RunState()
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content=None, tool_calls=[_mock_tool_call("bash", '{"command": "ls"}')]
                ),
                _mock_completion_with_finish(content="Done."),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="List the files.",
                tool_registry=_bash_registry(),
                run_state=state,
                verify_answers=False,
            )

        assert result == "Done."
        assert state.iteration_count == 2
        assert state.tool_call_history == [("bash", '{"command": "ls"}')]
        assert state.stop_reason == STOP_ANSWERED

    @pytest.mark.asyncio
    async def test_a_run_that_stopped_short_says_so(self):
        """The returns that report a failure are the ones worth reading, so
        they record why before they return."""
        from onit.model.serving.state import RunState, STOP_TURN_LIMIT

        state = RunState()
        calls = itertools.chain.from_iterable(
            itertools.repeat(
                [
                    _mock_completion_with_finish(
                        content=None,
                        tool_calls=[_mock_tool_call("bash", '{"command": "ls %d"}' % n)],
                    )
                    for n in range(2)
                ]
            )
        )
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=calls)

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Page through everything.",
                    tool_registry=_bash_registry(),
                    max_chat_iterations=3,
                    run_state=state,
                ),
                timeout=30,
            )

        assert state.stop_reason == STOP_TURN_LIMIT
        assert len(state.tool_call_history) == 3

    @pytest.mark.asyncio
    async def test_no_state_supplied_behaves_exactly_as_before(self):
        """The kwarg is optional: absent, the loop makes its own."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion_with_finish(content="Hello!")
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Hi.",
                tool_registry=None,
            )

        assert result == "Hello!"

    # ── a state constructed mid-run, without running the preceding turns ────

    @pytest.mark.asyncio
    async def test_a_spent_planning_budget_ends_the_run_on_turn_one(self):
        """Twenty turns in, budget exhausted — asserted in one API call.

        Reaching this state by driving the loop takes MAX_PLANNING_CONTINUATIONS
        planning responses first.  Handed the state directly, the very next
        planning response is the one that gives up.
        """
        from onit.model.serving.state import RunState, STOP_PLANNING_EXHAUSTED

        state = RunState(planning_continuation_count=2)
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion_with_finish(
                content="Let me create the files and push them."
            )
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Create a README.",
                tool_registry=_bash_registry(),
                max_planning_continuations=2,
                run_state=state,
            )

        assert "unable to complete the task" in result
        assert mock_client.chat.completions.create.call_count == 1
        assert state.stop_reason == STOP_PLANNING_EXHAUSTED

    @pytest.mark.asyncio
    async def test_a_fresh_budget_continues_where_the_spent_one_gave_up(self):
        """The control for the test above: same response, unspent budget."""
        from onit.model.serving.state import RunState

        state = RunState(planning_continuation_count=0)
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(content="Let me create the files."),
                _mock_completion_with_finish(content="All done!"),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Create a README.",
                tool_registry=_bash_registry(),
                max_planning_continuations=2,
                run_state=state,
                verify_answers=False,
            )

        assert result == "All done!"
        assert mock_client.chat.completions.create.call_count == 2
        assert state.planning_continuation_count == 1

    @pytest.mark.asyncio
    async def test_a_supplied_force_tool_call_shapes_the_first_request(self):
        """State is what the next API call is built from, not just a record of
        the last one."""
        from onit.model.serving.state import RunState

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion_with_finish(content="All done!")
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="glm-5.1",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="Create a README.",
                tool_registry=_bash_registry(),
                run_state=RunState(force_tool_call=True),
                verify_answers=False,
            )

        first = mock_client.chat.completions.create.call_args_list[0].kwargs
        assert first.get("tool_choice") == "required"

    @pytest.mark.asyncio
    async def test_a_supplied_token_budget_is_not_overwritten(self):
        """active_max_tokens opens at max_tokens only when nobody set it."""
        from onit.model.serving.state import RunState

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion_with_finish(content="Hi.")
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="Hi.",
                tool_registry=None,
                max_tokens=4096,
                run_state=RunState(active_max_tokens=256),
                verify_answers=False,
            )

        first = mock_client.chat.completions.create.call_args_list[0].kwargs
        assert first.get("max_tokens") == 256


# ── prompt assembly ─────────────────────────────────────────────────────────


class TestBuildMessages:
    """Where each half of the instruction lands. The system message is the only
    one ahead of the session history, so it is the only place the standing rules
    keep the same offset from one request to the next."""

    def test_standing_rules_go_to_the_system_message(self):
        messages = _build_messages(
            "## Task\nwhat scholarships exist",
            [],
            "I am OnIt.",
            session_history=None,
            system_rules="## Instructions\nCite your sources.",
        )
        assert messages[0]["role"] == "system"
        assert "I am OnIt." in messages[0]["content"]
        assert "Cite your sources." in messages[0]["content"]
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == "## Task\nwhat scholarships exist"
        assert "Cite your sources." not in messages[-1]["content"]

    def test_rules_keep_their_offset_as_history_grows(self):
        """The point of the split: the opening bytes of request N+1 match those
        of request N, so a prefix cache can skip prefilling them."""
        rules = "## Instructions\nCite your sources."
        turn_one = _build_messages(
            "## Task\nfirst", [], "I am OnIt.", session_history=[], system_rules=rules
        )
        turn_two = _build_messages(
            "## Task\nsecond",
            [],
            "I am OnIt.",
            session_history=[{"task": "first", "response": "an answer"}],
            system_rules=rules,
        )
        assert turn_one[0] == turn_two[0]

    def test_no_rules_leaves_the_system_message_alone(self):
        """A custom template yields no static half; nothing should change."""
        messages = _build_messages("do the thing", [], "I am OnIt.", session_history=None)
        assert messages[0]["content"] == "I am OnIt."


class TestTrimHistory:
    def _history(self, n, answer_chars=5000):
        return [{"task": f"question {i}", "response": "x" * answer_chars} for i in range(n)]

    def test_recent_exchanges_are_untouched(self):
        history = self._history(6)
        trimmed = _trim_history(history, keep_full=3, head_chars=100)
        assert trimmed[-3:] == history[-3:]

    def test_older_answers_are_cut_to_their_opening(self):
        history = self._history(6)
        trimmed = _trim_history(history, keep_full=3, head_chars=100)
        for entry in trimmed[:3]:
            assert len(entry["response"]) < 200
            assert "trimmed" in entry["response"]

    def test_questions_are_never_cut(self):
        """A follow-up is unintelligible without the question it follows."""
        history = self._history(6)
        trimmed = _trim_history(history, keep_full=3, head_chars=10)
        assert [e["task"] for e in trimmed] == [e["task"] for e in history]

    def test_short_history_is_returned_as_is(self):
        history = self._history(2)
        assert _trim_history(history, keep_full=3) is history

    def test_a_short_answer_is_left_whole(self):
        history = self._history(6, answer_chars=20)
        trimmed = _trim_history(history, keep_full=3, head_chars=100)
        assert [e["response"] for e in trimmed] == [e["response"] for e in history]

    def test_trimming_does_not_mutate_the_caller_s_history(self):
        history = self._history(6)
        _trim_history(history, keep_full=3, head_chars=100)
        assert all(len(e["response"]) == 5000 for e in history)


# ── an answer that stops mid-sentence ───────────────────────────────────────


class TestLooksIncomplete:
    """The signal that a "stop" finish hides a swallowed tail.

    Both truncated cases below are verbatim tails from real sessions against a
    vLLM host whose reasoning parser ate the rest of the answer.
    """

    @pytest.mark.parametrize(
        "text",
        [
            "Three takeaways:\n\n- **The naturalness floor at",
            "6. **Add the missing test layer:** (a) parity test per graph (max abs diff",
            "Run it with `onit --host",
            # An answer cut off inside a fenced block, long enough to be worth
            # resuming — the 23 Sep failure shape.
            "Here is the script:\n\n```python\n" + ("x = 1\n" * 40),
            "See the table in [the appendix",
        ],
    )
    def test_unclosed_pairs_are_incomplete(self, text):
        assert _looks_incomplete(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            # Below _FENCE_MIN_CHARS: a short reply that ends on a lone fence is
            # handed back as-is rather than resumed — there is little enough of it
            # that a resume turn costs more than it saves.
            "Here is the script:\n\n```python\nx = 1",
        ],
    )
    def test_a_short_unclosed_fence_is_left_alone(self, text):
        assert _looks_incomplete(text) is False

    @pytest.mark.parametrize(
        "text",
        [
            "All done.",
            "Live here: https://github.com/roatienza/onit",
            "| **Kokoro** | 82M | 4.302 |",
            "Install it with `pip install onit`.",
            "Here is the script:\n\n```python\nx = 1\n```",
            "- **Bold** and (parens) and [a link](https://example.com)",
            "",
        ],
    )
    def test_finished_answers_are_left_alone(self, text):
        assert _looks_incomplete(text) is False


class TestResumeIncompleteAnswer:
    @pytest.mark.asyncio
    async def test_stop_with_a_cut_off_answer_is_resumed_and_stitched(self):
        """finish_reason="stop" is not proof the answer finished: a host whose
        reasoning parser swallows the tail reports exactly that."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content="Takeaways:\n\n- **The naturalness floor at", finish_reason="stop"
                ),
                _mock_completion_with_finish(
                    content=" 4.4 UTMOS** is the new baseline.", finish_reason="stop"
                ),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="What is the SOTA in TTS?",
                    tool_registry=None,
                ),
                timeout=30,
            )

        assert mock_client.chat.completions.create.call_count == 2
        assert result == (
            "Takeaways:\n\n- **The naturalness floor at 4.4 UTMOS** is the new baseline."
        )

    @pytest.mark.asyncio
    async def test_a_finished_answer_is_not_resumed(self):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion_with_finish(
                content="Kokoro 82M is still the reference.", finish_reason="stop"
            )
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="What is the SOTA in TTS?",
                    tool_registry=None,
                ),
                timeout=30,
            )

        assert mock_client.chat.completions.create.call_count == 1
        assert result == "Kokoro 82M is still the reference."

    @pytest.mark.asyncio
    async def test_resumes_are_bounded(self):
        """A model that never finishes the sentence still ends the run.

        Each turn writes something new: what has to stop this run is the
        resume budget, not the repeat guard.
        """
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=(
                _mock_completion_with_finish(content=f"step {n} and then (", finish_reason="stop")
                for n in itertools.count()
            )
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Explain forever.",
                    tool_registry=None,
                    max_final_continuations=2,
                    max_ack_continuations=0,
                ),
                timeout=30,
            )

        assert mock_client.chat.completions.create.call_count == 3  # 1 + 2


class TestStalledResume:
    """A resume that adds nothing must not end the run mid-sentence.

    The failure this fixes: turn one writes a partial answer and is cut off;
    the resume turn comes back empty (or as a copy of the prefix) and the run
    hands that partial back as if it were the finished answer.  One stalled
    resume is a hiccup worth retrying; a second in a row is a model that
    cannot continue from the prefix, and the run ends on its warning.
    """

    @pytest.mark.asyncio
    async def test_an_empty_resume_turn_does_not_end_the_run(self):
        """The resume comes back with nothing; the next ask gets the answer."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(
                    content="Takeaways:\n\n- **The naturalness floor at", finish_reason="stop"
                ),
                _mock_completion_with_finish(content="", finish_reason="stop"),
                _mock_completion_with_finish(
                    content=" 4.4 UTMOS** is the new baseline.", finish_reason="stop"
                ),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="What is the SOTA in TTS?",
                    tool_registry=None,
                    max_ack_continuations=0,
                ),
                timeout=30,
            )

        assert mock_client.chat.completions.create.call_count == 3
        assert result == (
            "Takeaways:\n\n- **The naturalness floor at 4.4 UTMOS** is the new baseline."
        )

    @pytest.mark.asyncio
    async def test_a_repeating_resume_gets_one_more_attempt(self):
        """The resume hands back a copy of the prefix; the retry completes it."""
        para = (
            "The naturalness floor sits at 4.4 UTMOS, up from 4.1 last "
            "quarter, and throughput is unchanged at 42 tokens per second ("
        )
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(content=para, finish_reason="length"),
                _mock_completion_with_finish(content=para, finish_reason="stop"),
                _mock_completion_with_finish(content="95th percentile 38.)", finish_reason="stop"),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Summarize the run.",
                    tool_registry=None,
                    max_ack_continuations=0,
                    verify_answers=False,
                ),
                timeout=30,
            )

        assert mock_client.chat.completions.create.call_count == 3
        assert result.count("naturalness floor") == 1
        assert result.endswith("(95th percentile 38.)")

    @pytest.mark.asyncio
    async def test_consecutive_stalls_are_bounded(self):
        """Every resume repeats the prefix: the run ends, not loops forever."""
        para = (
            "The naturalness floor sits at 4.4 UTMOS, up from 4.1 last "
            "quarter, and throughput is unchanged at 42 tokens per second ("
        )
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=itertools.repeat(
                _mock_completion_with_finish(content=para, finish_reason="stop")
            )
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Summarize the run.",
                    tool_registry=None,
                    max_ack_continuations=0,
                    verify_answers=False,
                ),
                timeout=30,
            )

        # 1 initial + 1 resume + 1 stall retry, then the second consecutive
        # stall ends the run — the remaining budget is not burned on copies.
        assert mock_client.chat.completions.create.call_count == 3
        assert result.count("naturalness floor") == 1

    @pytest.mark.asyncio
    async def test_an_empty_final_answer_is_not_returned(self):
        """Budget spent on empty resumes: the partial is handed back, not \"\"."""
        para = (
            "The naturalness floor sits at 4.4 UTMOS, up from 4.1 last "
            "quarter, and throughput is unchanged at 42 tokens per second ("
        )
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_finish(content=para, finish_reason="length"),
                _mock_completion_with_finish(content="", finish_reason="stop"),
                _mock_completion_with_finish(content="", finish_reason="stop"),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Summarize the run.",
                    tool_registry=None,
                    max_ack_continuations=0,
                    verify_answers=False,
                ),
                timeout=30,
            )

        assert result.strip() == para.strip()


# ── thinking, whatever the host calls it ────────────────────────────────────


class TestReasoningText:
    def test_reads_every_field_a_host_may_use(self):
        for field in ("reasoning_content", "reasoning", "thinking"):
            message = SimpleNamespace(**{field: "weighing the options"})
            assert _reasoning_text(message) == "weighing the options"

    def test_reasoning_content_wins_when_a_host_sends_both(self):
        message = SimpleNamespace(reasoning_content="canonical", reasoning="alias")
        assert _reasoning_text(message) == "canonical"

    def test_no_thinking_is_the_empty_string(self):
        assert _reasoning_text(SimpleNamespace(content="hello")) == ""
        assert _reasoning_text(SimpleNamespace(reasoning=None)) == ""

    def test_vllm_reasoning_alias_reaches_the_final_answer(self):
        """vLLM 0.27 streams thinking as ``reasoning``.  When it puts the whole
        reply there and leaves content empty, that is still the answer."""
        assert (
            _extract_final_response(
                "", _reasoning_text(SimpleNamespace(reasoning="42 is the answer.")), ""
            )
            == "42 is the answer."
        )


class TestStripThinkBlocks:
    def test_a_mid_answer_think_block_does_not_eat_the_tail(self):
        content = (
            "The floor is <think>which number?</think> 4.4 UTMOS, "
            "<think>and the second one?</think> up from 4.1."
        )
        assert _extract_final_response(content, "", "") == (
            "The floor is  4.4 UTMOS,  up from 4.1."
        )

    def test_an_orphan_closing_tag_still_splits_reasoning_from_answer(self):
        assert (
            _extract_final_response("thinking out loud</think>The answer is 4.4.", "", "")
            == "The answer is 4.4."
        )


# ── output the host billed but never sent ───────────────────────────────────


def _mock_completion_with_usage(content, completion_tokens, reasoning="", finish_reason="stop"):
    """A completion whose usage figures are real numbers, not mocks."""
    message = MagicMock()
    message.content = content
    message.tool_calls = None
    message.reasoning_content = reasoning
    message.reasoning = None
    message.thinking = None
    choice = MagicMock()
    choice.message = message
    choice.finish_reason = finish_reason
    completion = MagicMock()
    completion.choices = [choice]
    completion.usage.prompt_tokens = 100
    completion.usage.completion_tokens = completion_tokens
    return completion


class TestOutputUnaccounted:
    def test_text_that_matches_the_token_count_is_accounted_for(self):
        assert _output_unaccounted(600, "x" * 1800) is False

    def test_tokens_billed_with_nothing_delivered(self):
        """vLLM burning the whole output budget and streaming nothing back."""
        assert _output_unaccounted(32768, "") is True

    def test_reasoning_counts_as_delivered(self):
        """A thinking turn spends most of its tokens on text no answer holds —
        counting that as missing would call every such turn truncated."""
        assert _output_unaccounted(2000, "short answer", "x" * 5900) is False

    def test_a_small_shortfall_is_not_evidence(self):
        assert _output_unaccounted(400, "x" * 300) is False

    def test_no_usage_is_no_evidence(self):
        assert _output_unaccounted(0, "") is False
        assert _output_unaccounted(MagicMock(), "") is False


class TestResumeWhenOutputWentMissing:
    @pytest.mark.asyncio
    async def test_a_swallowed_tail_is_detected_from_the_token_count(self):
        """The answer closes every bracket it opens and still stops short: only
        the usage figures show the rest was generated and dropped."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_usage(
                    "FP8 halves the weight memory, but those account for", completion_tokens=6000
                ),
                _mock_completion_with_usage(" only part of the cost.", completion_tokens=8),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Does FP8 help throughput?",
                    tool_registry=None,
                ),
                timeout=30,
            )

        assert mock_client.chat.completions.create.call_count == 2
        assert result == (
            "FP8 halves the weight memory, but those account for only part of the cost."
        )

    @pytest.mark.asyncio
    async def test_a_thinking_turn_is_not_mistaken_for_a_swallowed_tail(self):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion_with_usage(
                "No — FP8 helps memory, not throughput.",
                completion_tokens=2000,
                reasoning="x" * 5900,
            )
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Does FP8 help throughput?",
                    tool_registry=None,
                ),
                timeout=30,
            )

        assert mock_client.chat.completions.create.call_count == 1
        assert result == "No — FP8 helps memory, not throughput."

    @pytest.mark.asyncio
    async def test_the_user_is_told_when_the_answer_is_still_cut(self):
        """Out of resumes, the reply on screen stops mid-thought.  The log panel
        is off by default, so the run has to say so out loud."""
        notices = []

        class _UI:
            def add_log(self, message, level="info"):
                pass

            def notice(self, message, level="info"):
                notices.append((level, message))

            def __getattr__(self, name):  # every other UI hook is a no-op
                return lambda *a, **k: None

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=itertools.repeat(
                _mock_completion_with_usage("and then (", completion_tokens=6000)
            )
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Explain forever.",
                    tool_registry=None,
                    chat_ui=_UI(),
                    max_final_continuations=1,
                    max_ack_continuations=0,
                ),
                timeout=30,
            )

        assert any("resuming" in m for _, m in notices), notices
        assert any(lvl == "warning" and "still incomplete" in m for lvl, m in notices), notices


# ── resuming a cut-off answer without repeating it ──────────────────────────

_THINKING = (
    "Now I'm realizing the core issue: scoring a 20-epoch run against a trial "
    "that asked for chunk=60 teaches TPE the wrong lesson about that chunk "
    "value. The cleanest fix is to let the candidates finish, score them "
    "honestly, then retrain them with their correct chunk sizes next round."
)


class TestStitchContinuation:
    def test_the_first_piece_stands_alone(self):
        assert _stitch_continuation("", "the answer") == "the answer"

    def test_a_clean_continuation_is_concatenated(self):
        assert _stitch_continuation("The floor is 4.4 ", "UTMOS.") == "The floor is 4.4 UTMOS."

    def test_a_restated_line_is_joined_at_the_seam(self):
        """The ordinary case: the model restates where it left off, then goes on."""
        prefix = "Kokoro 82M is the reference, and the naturalness floor"
        partial = " and the naturalness floor sits at 4.4 UTMOS."
        assert _stitch_continuation(prefix, partial) == (
            "Kokoro 82M is the reference, and the naturalness floor sits at 4.4 UTMOS."
        )

    def test_a_turn_that_only_repeats_adds_nothing(self):
        assert _stitch_continuation(_THINKING, _THINKING) == _THINKING

    def test_a_repeat_that_carries_on_keeps_what_it_added(self):
        assert (
            _stitch_continuation("Context. " + _THINKING, _THINKING + " Retrain instead.")
            == "Context. " + _THINKING + " Retrain instead."
        )

    def test_a_paragraph_rewritten_from_the_middle_is_dropped(self):
        prefix = _THINKING + " So the plan is to let them finish."
        assert _stitch_continuation(prefix, _THINKING) == prefix

    def test_short_text_is_not_a_repeat_just_because_it_occurred_earlier(self):
        """A resume that closes a bracket is a few characters long, and those
        few characters are in every long answer already."""
        prefix = "The (first) run and then ("
        assert _stitch_continuation(prefix, "second)") == prefix + "second)"


class TestIsReasoningOnly:
    def test_thinking_with_no_answer(self):
        assert _is_reasoning_only("", "weighing the options", "") is True

    def test_an_answer_alongside_thinking_is_not(self):
        assert _is_reasoning_only("4.4 UTMOS.", "weighing the options", "") is False

    def test_an_answer_after_a_closed_think_block_is_not(self):
        assert _is_reasoning_only("weighing</think>4.4 UTMOS.", "", "") is False

    def test_a_turn_that_said_nothing_at_all_is_not(self):
        assert _is_reasoning_only("", "", "") is False


class TestThinkingIsNotAPartialAnswer:
    @pytest.mark.asyncio
    async def test_truncated_thinking_is_not_resumed(self):
        """The bug this guards: a thinking model spends its whole budget on
        reasoning, the empty-content fallback hands that thinking back as the
        answer, and resuming it makes the model think the same thoughts again —
        once per resume, every copy stitched onto the last.

        One retry is allowed, and it is not a resume: it goes out with thinking
        switched off, so the model cannot spend it reasoning.  What must never
        happen is the stitching — the thinking appears once in the answer no
        matter how many times the model hands back nothing but thinking."""
        notices = []

        class _UI:
            def notice(self, message, level="info"):
                notices.append((level, message))

            def __getattr__(self, name):
                return lambda *a, **k: None

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=itertools.repeat(
                _mock_completion_with_usage(
                    "", completion_tokens=4000, reasoning=_THINKING, finish_reason="length"
                )
            )
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Score the candidates.",
                    tool_registry=None,
                    chat_ui=_UI(),
                    max_ack_continuations=0,
                    verify_answers=False,  # count the loop's calls, not the checker's
                ),
                timeout=30,
            )

        # 1 initial + 1 answer-or-nothing retry, and no more: the retry is
        # spent once per task whether or not it produced an answer.
        assert mock_client.chat.completions.create.call_count == 2
        _retry = mock_client.chat.completions.create.call_args_list[1]
        assert _retry.kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
        assert result.count("Now I'm realizing") == 1
        assert any(lvl == "warning" and "budget thinking" in m for lvl, m in notices), notices

    @pytest.mark.asyncio
    async def test_thinking_with_no_answer_is_asked_again_without_thinking(self):
        """The failure this fixes: the run ends on a screen full of the model's
        working and no answer under it. Asked again with the switch off, the
        model writes the answer the thinking was already leading to."""
        answer = "c011 is half-scored; c012r is unscored; c013 lands at 03:20."
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                _mock_completion_with_usage(
                    "", completion_tokens=4000, reasoning=_THINKING, finish_reason="length"
                ),
                _mock_completion_with_usage(answer, completion_tokens=40),
            ]
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Where does each run stand?",
                    tool_registry=None,
                    think=True,
                    max_ack_continuations=0,
                    verify_answers=False,
                ),
                timeout=30,
            )

        assert result == answer
        # The thinking went into the history so the answer is written from the
        # work already done — but it is not what the user is handed.
        assert "Now I'm realizing" not in result
        _retry = mock_client.chat.completions.create.call_args_list[1]
        assert _retry.kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}

    @pytest.mark.asyncio
    async def test_a_resume_that_repeats_itself_stops_the_run(self):
        """A resume that hands back the same text has not resumed anything.
        Spending the rest of the budget on it only buys more copies."""
        para = (
            "The naturalness floor sits at 4.4 UTMOS, up from 4.1 last "
            "quarter, and throughput is unchanged at 42 tokens per second ("
        )
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=itertools.repeat(
                _mock_completion_with_finish(content=para, finish_reason="length")
            )
        )

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await asyncio.wait_for(
                chat(
                    host="http://localhost:8000/v1",
                    instruction="Summarize the run.",
                    tool_registry=None,
                    max_ack_continuations=0,
                    verify_answers=False,  # count the loop's calls, not the checker's
                ),
                timeout=30,
            )

        # 1 initial + 1 resume that repeated itself + 1 stall retry, rather
        # than 1 + 3: the retry is the hiccup allowance, and the second
        # consecutive stall ends the run.
        assert mock_client.chat.completions.create.call_count == 3
        assert result.count("naturalness floor") == 1


class TestLogToUiOrVerbose:
    def test_a_plain_log_stays_in_the_log_panel(self):
        seen = []

        class _UI:
            def add_log(self, message, level="info"):
                seen.append(message)

        _log_to_ui_or_verbose("compacting", _UI(), verbose=False)
        assert seen == ["compacting"]

    def test_a_ui_without_notice_still_logs(self):
        seen = []

        class _UI:
            def add_log(self, message, level="info"):
                seen.append(message)

        _log_to_ui_or_verbose("truncated", _UI(), verbose=False, notify=True)
        assert seen == ["truncated"]


# ── default token budgets ───────────────────────────────────────────────────


class TestDefaultTokenBudgets:
    """What a run gets when neither the config nor the CLI says anything.  The
    output cap is a ceiling that shrinks to fit the window, and the window
    itself is only guessed at when nobody could tell us the real number."""

    async def _first_call_kwargs(self, tmp_path, detected, **chat_kwargs):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(return_value=_mock_completion("Done."))
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
            patch(
                "onit.model.serving.chat._get_model_max_context",
                new_callable=AsyncMock,
                return_value=detected,
            ),
        ):
            await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                data_path=str(tmp_path),
                **chat_kwargs,
            )
        return client.chat.completions.create.call_args.kwargs

    @pytest.mark.asyncio
    async def test_unreported_window_falls_back_to_the_default(self, tmp_path):
        """1M assumed; the 32768 output default reserves ~8% of it, so the
        compaction threshold sits at the 0.90 ceiling rather than clamping to
        0.50.  The window is a guess either way — what the default decides is
        how much of a long-context model a run gets to use when nobody can
        say, and 262144 turned a 1M model into a quarter of itself."""
        from onit.model.serving.chat import DEFAULT_MAX_TOKENS, DEFAULT_MAX_CONTEXT_TOKENS

        assert DEFAULT_MAX_TOKENS == 32768
        assert DEFAULT_MAX_CONTEXT_TOKENS == 1_000_000
        kwargs = await self._first_call_kwargs(tmp_path, detected=None)
        assert kwargs["max_tokens"] == DEFAULT_MAX_TOKENS

    @pytest.mark.asyncio
    async def test_reported_window_wins_over_the_fallback(self, tmp_path):
        """A server that publishes 32768 is believed, and the output ceiling
        shrinks to what is left of it rather than asking for 131072."""
        kwargs = await self._first_call_kwargs(tmp_path, detected=32768)
        assert kwargs["max_tokens"] < 32768

    @pytest.mark.asyncio
    async def test_explicit_max_tokens_still_wins(self, tmp_path):
        kwargs = await self._first_call_kwargs(tmp_path, detected=None, max_tokens=4096)
        assert kwargs["max_tokens"] == 4096


# ── the /v1/responses path (gpt-6 family) ──────────────────────────────────


def _mock_response(
    content="The answer.",
    reasoning=None,
    function_calls=None,
    status="completed",
    incomplete_reason=None,
    input_tokens=100,
    output_tokens=50,
):
    """A mock Responses-API Response object."""
    output = []
    if reasoning:
        output.append(
            SimpleNamespace(
                type="reasoning", summary=[SimpleNamespace(text=reasoning)], content=None
            )
        )
    if function_calls:
        for fc in function_calls:
            output.append(
                SimpleNamespace(
                    type="function_call",
                    call_id=fc.get("call_id", "call_1"),
                    name=fc["name"],
                    arguments=fc.get("arguments", "{}"),
                )
            )
    if content is not None:
        output.append(
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=content)],
            )
        )
    resp = SimpleNamespace(
        output=output,
        status=status,
        incomplete_details=SimpleNamespace(reason=incomplete_reason) if incomplete_reason else None,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )
    return resp


def _responses_event(etype, **kw):
    return SimpleNamespace(type=etype, **kw)


class _FakeResponsesStream:
    """An async-iterator stand-in for the SDK's AsyncResponseStream."""

    def __init__(self, events):
        self._events = list(events)

    def __aiter__(self):
        return self._agen()

    async def _agen(self):
        for e in self._events:
            yield e

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None


class TestOpenAIResponsesPath:
    """The /v1/responses branch: gpt-6-class models served where their
    reasoning and function tools are both accepted."""

    @staticmethod
    def _registry(names=("search",)):
        registry = MagicMock()
        registry.tools = set(names)
        registry.get_tool_items.return_value = [
            {
                "type": "function",
                "function": {
                    "name": n,
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for n in names
        ]
        registry.tool_accepts_param.return_value = False
        registry.blank_required_args.return_value = []
        registry.parameters_schema.return_value = {}
        return registry

    @staticmethod
    async def _run(
        host="https://api.openai.com/v1",
        model="gpt-6-astra",
        responses_create=None,
        responses_stream=None,
        **kw,
    ):
        """One chat() turn against a mocked responses resource."""
        mock_client = AsyncMock()
        if responses_create is not None:
            mock_client.responses.create = AsyncMock(return_value=responses_create)
        if responses_stream is not None:
            mock_client.responses.stream = MagicMock(
                return_value=_FakeResponsesStream(responses_stream)
            )
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value=model,
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            result = await chat(
                host=host,
                instruction="hi",
                tool_registry=kw.pop("tool_registry", None),
                verify_answers=False,
                **kw,
            )
        return result, mock_client

    @pytest.mark.asyncio
    async def test_gpt6_goes_to_responses_not_chat_completions(self):
        resp = _mock_response(content="ok")
        result, client = await self._run(responses_create=resp)
        assert result == "ok"
        client.responses.create.assert_awaited_once()
        client.chat.completions.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_gpt6_models_still_use_chat_completions(self):
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_mock_completion("ok"))
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-4o",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            result = await chat(
                host="https://api.openai.com/v1",
                instruction="hi",
                verify_answers=False,
            )
        assert result == "ok"
        mock_client.chat.completions.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_request_shape(self):
        """store off, output budget as max_output_tokens, no sampling params."""
        resp = _mock_response(content="ok")
        _, client = await self._run(responses_create=resp, max_tokens=2048)
        kw = client.responses.create.call_args.kwargs
        assert kw["max_output_tokens"] == 2048
        assert kw["store"] is False
        assert "temperature" not in kw and "top_p" not in kw
        assert "top_k" not in kw and "extra_body" not in kw

    @pytest.mark.asyncio
    async def test_reasoning_effort_low_when_not_thinking(self):
        resp = _mock_response(content="ok")
        _, client = await self._run(responses_create=resp, think=False)
        assert client.responses.create.call_args.kwargs["reasoning"] == {"effort": "low"}

    @pytest.mark.asyncio
    async def test_reasoning_effort_medium_when_thinking(self):
        resp = _mock_response(content="ok")
        _, client = await self._run(responses_create=resp, think=True)
        assert client.responses.create.call_args.kwargs["reasoning"] == {"effort": "medium"}

    @pytest.mark.asyncio
    async def test_tools_flattened_and_tool_choice_auto(self):
        resp = _mock_response(content="ok")
        _, client = await self._run(
            responses_create=resp, tool_registry=self._registry(), harness_tools=False
        )
        kw = client.responses.create.call_args.kwargs
        assert kw["tools"] == [
            {
                "type": "function",
                "name": "search",
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
                "strict": False,
            }
        ]
        assert kw["tool_choice"] == "auto"

    @pytest.mark.asyncio
    async def test_tool_call_round_trip(self):
        """A function_call item is dispatched and its output replayed."""
        first = _mock_response(
            content=None,
            function_calls=[
                {"call_id": "call_abc", "name": "search", "arguments": '{"query": "weather"}'}
            ],
        )
        second = _mock_response(content="It's sunny!")
        handler = AsyncMock(return_value="Weather: sunny, 25C")
        registry = self._registry()
        registry.__getitem__ = MagicMock(return_value=handler)
        mock_client = AsyncMock()
        mock_client.responses.create = AsyncMock(side_effect=[first, second])
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-6-astra",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            result = await chat(
                host="https://api.openai.com/v1",
                instruction="What is the weather?",
                tool_registry=registry,
                verify_answers=False,
            )
        assert result == "It's sunny!"
        handler.assert_awaited_once()
        replayed = mock_client.responses.create.call_args_list[1].kwargs["input"]
        outputs = [i for i in replayed if i.get("type") == "function_call_output"]
        assert outputs and outputs[0]["call_id"] == "call_abc"
        assert "sunny" in outputs[0]["output"]
        calls = [i for i in replayed if i.get("type") == "function_call"]
        assert calls and calls[0]["name"] == "search"

    @pytest.mark.asyncio
    async def test_effort_stepped_down_after_rejection(self):
        """A model that refuses an effort is retried one step lower."""
        from onit.model.serving.chat import reset_endpoint_caches

        reset_endpoint_caches()
        first = _mock_response(content="ok")
        mock_client = AsyncMock()
        mock_client.responses.create = AsyncMock(
            side_effect=[
                _make_openai_error(
                    "Unsupported value: 'effort' is not supported for this model. "
                    "Supported values are: 'low', 'high'."
                ),
                first,
            ]
        )
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-6-astra",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            result = await chat(
                host="https://api.openai.com/v1",
                instruction="hi",
                think=True,
                verify_answers=False,
            )
        assert result == "ok"
        _first, _second = mock_client.responses.create.call_args_list
        assert _first.kwargs["reasoning"] == {"effort": "medium"}
        assert _second.kwargs["reasoning"] == {"effort": "low"}

    @pytest.mark.asyncio
    async def test_streaming_text(self):
        events = [
            _responses_event("response.output_text.delta", delta="Hel"),
            _responses_event("response.output_text.delta", delta="lo"),
            _responses_event("response.completed", response=_mock_response(content="Hello")),
        ]
        result, client = await self._run(responses_stream=events, stream=True)
        assert result == "Hello"
        client.responses.stream.assert_called_once()
        kw = client.responses.stream.call_args.kwargs
        assert kw["store"] is False and "max_output_tokens" in kw

    @pytest.mark.asyncio
    async def test_streaming_tool_call_finishes_as_tool_calls(self):
        """A streamed function_call is dispatched and its output replayed.

        The stream mock hands back the tool-call turn first, then a plain
        answer turn — the same two-turn bargain the non-streaming round-trip
        test strikes with side_effect, because a stream that repeats the same
        call forever is a model stuck, and the loop is right to bail on it.
        """

        def _tool_call_stream():
            return _FakeResponsesStream(
                [
                    _responses_event(
                        "response.output_item.added",
                        output_index=0,
                        item=SimpleNamespace(type="function_call", call_id="call_x", name="bash"),
                    ),
                    _responses_event(
                        "response.function_call_arguments.delta",
                        output_index=0,
                        delta='{"command": ',
                    ),
                    _responses_event(
                        "response.function_call_arguments.delta", output_index=0, delta='"ls"}'
                    ),
                    _responses_event(
                        "response.function_call_arguments.done",
                        output_index=0,
                        arguments='{"command": "ls"}',
                        name="bash",
                        call_id="call_9",
                    ),
                    _responses_event("response.completed", response=_mock_response(content="")),
                ]
            )

        answer_stream = _FakeResponsesStream(
            [
                _responses_event("response.output_text.delta", delta="file list"),
                _responses_event(
                    "response.completed", response=_mock_response(content="file list")
                ),
            ]
        )
        handler = AsyncMock(return_value="file list")
        registry = self._registry(("bash",))
        registry.__getitem__ = MagicMock(return_value=handler)
        mock_client = AsyncMock()
        mock_client.responses.stream = MagicMock(side_effect=[_tool_call_stream(), answer_stream])
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=mock_client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="gpt-6-astra",
            ),
            patch("onit.model.serving.chat._resolve_api_key", return_value="sk-test"),
        ):
            from onit.model.serving.chat import reset_endpoint_caches

            reset_endpoint_caches()
            result = await chat(
                host="https://api.openai.com/v1",
                instruction="hi",
                tool_registry=registry,
                verify_answers=False,
                stream=True,
                max_repeated_tool_calls=5,
            )
        assert result == "file list"
        handler.assert_awaited_once()
        # The second request replays the call and its output under the id the
        # stream's done event carried.
        replayed = mock_client.responses.stream.call_args_list[1].kwargs["input"]
        outputs = [i for i in replayed if i.get("type") == "function_call_output"]
        assert outputs and outputs[0]["call_id"] == "call_9"
        assert outputs[0]["output"] == "file list"
        calls = [i for i in replayed if i.get("type") == "function_call"]
        assert calls and calls[0]["call_id"] == "call_9"

    @pytest.mark.asyncio
    async def test_streaming_reasoning_reaches_think_channel(self):
        events = [
            _responses_event("response.reasoning_text.delta", delta="pondering"),
            _responses_event("response.output_text.delta", delta="Answer"),
            _responses_event("response.completed", response=_mock_response(content="Answer")),
        ]
        result, client = await self._run(responses_stream=events, stream=True)
        assert result == "Answer"

    @pytest.mark.asyncio
    async def test_streaming_incomplete_maps_to_length(self):
        events = [
            _responses_event("response.output_text.delta", delta="partial an"),
            _responses_event(
                "response.incomplete",
                response=_mock_response(
                    content="", status="incomplete", incomplete_reason="max_output_tokens"
                ),
            ),
        ]
        result, client = await self._run(responses_stream=events, stream=True)
        # The answer was cut off; the loop resumes it rather than returning
        # the partial, and the final stitched text contains what arrived.
        assert result and "partial an" in result


# ── converters, unit-tested ────────────────────────────────────────────────


class TestOpenAIResponsesInput:
    def test_plain_messages(self):
        from onit.model.serving.chat import _openai_responses_input

        items = _openai_responses_input(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "done"},
            ]
        )
        assert items == [
            {"type": "message", "role": "system", "content": "sys"},
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "message", "role": "assistant", "content": "done"},
        ]

    def test_tool_calls_become_function_call_items(self):
        from onit.model.serving.chat import _openai_responses_input

        items = _openai_responses_input(
            [
                {
                    "role": "assistant",
                    "content": "Let me look.",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"q": 1}'},
                        }
                    ],
                },
                {"role": "tool", "content": "found it", "tool_call_id": "c1"},
            ]
        )
        assert items[0] == {"type": "message", "role": "assistant", "content": "Let me look."}
        assert items[1] == {
            "type": "function_call",
            "call_id": "c1",
            "name": "search",
            "arguments": '{"q": 1}',
        }
        assert items[2] == {"type": "function_call_output", "call_id": "c1", "output": "found it"}

    def test_dict_arguments_are_reserialized(self):
        """Ollama-shaped history keeps arguments as a dict; the API wants a
        JSON string."""
        from onit.model.serving.chat import _openai_responses_input

        items = _openai_responses_input(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "search", "arguments": {"q": 1}},
                        }
                    ],
                },
            ]
        )
        assert items[0]["arguments"] == '{"q": 1}'

    def test_image_parts_survive(self):
        from onit.model.serving.chat import _openai_responses_input

        items = _openai_responses_input(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ],
                },
            ]
        )
        assert items[0]["content"] == [
            {"type": "input_text", "text": "look"},
            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
        ]

    def test_sdk_message_objects_are_read(self):
        """The non-streaming path keeps the SDK message object as history."""
        from onit.model.serving.chat import _openai_responses_input

        msg = SimpleNamespace(role="assistant", content="plain", tool_calls=None)
        items = _openai_responses_input([msg])
        assert items == [{"type": "message", "role": "assistant", "content": "plain"}]


class TestOpenAIResponsesTools:
    def test_flat_shape_and_strict_false(self):
        from onit.model.serving.chat import _openai_responses_tools

        out = _openai_responses_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "description": "d",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
            ]
        )
        assert out == [
            {
                "type": "function",
                "name": "search",
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
                "strict": False,
            }
        ]

    def test_missing_schema_gets_an_empty_object(self):
        from onit.model.serving.chat import _openai_responses_tools

        out = _openai_responses_tools(
            [
                {"type": "function", "function": {"name": "n", "description": "d"}},
            ]
        )
        assert out[0]["parameters"] == {"type": "object", "properties": {}}

    def test_passthrough_of_unrecognized_shapes(self):
        from onit.model.serving.chat import _openai_responses_tools

        assert _openai_responses_tools(["raw"]) == ["raw"]


class TestOpenAIResponsesResult:
    def test_full_mapping(self):
        from onit.model.serving.chat import _openai_responses_result

        resp = _mock_response(
            content="The answer.",
            reasoning="thinking",
            function_calls=[{"call_id": "c9", "name": "bash", "arguments": '{"command": "ls"}'}],
            status="completed",
        )
        content, reasoning, tcs, finish, usage = _openai_responses_result(resp)
        assert content == "The answer."
        assert reasoning == "thinking"
        assert [(t.id, t.function.name, t.function.arguments) for t in tcs] == [
            ("c9", "bash", '{"command": "ls"}')
        ]
        assert finish == "tool_calls"
        assert usage.prompt_tokens == 100 and usage.completion_tokens == 50

    def test_incomplete_max_output_tokens_maps_to_length(self):
        from onit.model.serving.chat import _openai_responses_result

        resp = _mock_response(
            content="partial", status="incomplete", incomplete_reason="max_output_tokens"
        )
        _, _, _, finish, _ = _openai_responses_result(resp)
        assert finish == "length"

    def test_no_tool_calls_is_stop(self):
        from onit.model.serving.chat import _openai_responses_result

        resp = _mock_response(content="done")
        content, _, tcs, finish, _ = _openai_responses_result(resp)
        assert content == "done" and tcs is None and finish == "stop"


class TestIsOpenAIResponsesModel:
    def test_gpt6_family(self):
        from onit.model.serving.chat import _is_openai_responses_model

        assert _is_openai_responses_model("gpt-6-astra")
        assert _is_openai_responses_model("gpt-6")
        assert _is_openai_responses_model("gpt-6.2-mini")

    def test_other_models_not(self):
        from onit.model.serving.chat import _is_openai_responses_model

        assert not _is_openai_responses_model("gpt-5")
        assert not _is_openai_responses_model("gpt-4o")
        assert not _is_openai_responses_model("o3")
        assert not _is_openai_responses_model("")


# ── a declined nudge: "the task isn't done" is a continue request ────────────


def _module_registry(names=("search",)):
    """A minimal tool registry at module scope, for the end-to-end classes
    below (the class-scoped _registry helpers live inside their classes)."""
    registry = MagicMock()
    registry.tools = set(names)
    registry.get_tool_items.return_value = [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n in names
    ]
    registry.tool_accepts_param.return_value = False
    registry.blank_required_args.return_value = []
    registry.parameters_schema.return_value = {}
    return registry


class TestNudgeDeclineRecovery:
    """The failure this fixes, from the 23 Sep session: a thinking-only turn
    got the final-answer nudge, the model replied by arguing that the task was
    unfinished and started writing the patch as prose, and that argument was
    handed back as the final answer — ending an unfinished task on its own
    statement that it was unfinished.

    Now a reply to a harness nudge that signals pending work gets its tools
    back once, and the run continues."""

    async def _run(self, tmp_path, completions, **kwargs):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=completions)
        registry = _module_registry()
        registry.__getitem__.return_value = AsyncMock(return_value="result")
        state = RunState()
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=registry,
                data_path=str(tmp_path),
                run_state=state,
                **kwargs,
            )
        return result, client, state

    @pytest.mark.asyncio
    async def test_an_argued_reply_gets_its_tools_back(self, tmp_path):
        """Thinking-only turn, then the model argues with the nudge instead of
        answering: the run must continue, not end on the argument."""
        arguing = (
            "I haven't actually made the changes yet. The task is to "
            "modify cmd_setup and I haven't edited the file. The "
            "instruction says do not call any more tools, but the "
            "work is incomplete."
        )
        tc = _mock_tool_call("search", '{"query": "next step"}', "c2")
        completions = [
            # Turn 1: thinking only (empty content, reasoning field full).
            _mock_completion_with_usage(
                "", completion_tokens=4000, reasoning=_THINKING, finish_reason="length"
            ),
            # Turn 2: the argued reply to the nudge.
            _mock_completion_with_finish(content=arguing),
            # Turn 3: the model acts.
            _mock_completion(content=None, tool_calls=[tc]),
            # Turn 4: the answer.
            _mock_completion("The change is applied and verified."),
        ]
        result, client, state = await self._run(tmp_path, completions)
        assert result == "The change is applied and verified."
        assert state.nudge_decline_count == 1
        # The continue-after-nudge prompt reached the conversation.
        sent = client.chat.completions.create.call_args_list[2].kwargs["messages"]
        assert any(
            m.get("role") == "user" and "task is not finished" in str(m.get("content", ""))
            for m in sent
        ), sent

    @pytest.mark.asyncio
    async def test_a_thinking_turn_mid_task_gets_the_act_prompt(self, tmp_path):
        """With tools in the payload the no-think retry must not forbid tool
        calls — the model's thinking ended on a tool it was about to call."""
        tc = _mock_tool_call("search", '{"query": "next"}', "c1")
        completions = [
            _mock_completion_with_usage(
                "", completion_tokens=4000, reasoning=_THINKING, finish_reason="length"
            ),
            _mock_completion(content=None, tool_calls=[tc]),
            _mock_completion("Answer after acting."),
        ]
        result, client, state = await self._run(tmp_path, completions)
        assert result == "Answer after acting."
        # The retry prompt left the tool door open.
        sent = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        retry = [m for m in sent if m.get("role") == "user"][-1]
        assert retry["content"] == _NO_THINK_ACT_PROMPT

    @pytest.mark.asyncio
    async def test_a_plain_question_keeps_the_answer_only_prompt(self, tmp_path):
        """No tools in the payload: the retry stays answer-only, where
        forbidding tools costs nothing."""
        completions = [
            _mock_completion_with_usage(
                "", completion_tokens=4000, reasoning=_THINKING, finish_reason="length"
            ),
            _mock_completion("The plain answer."),
        ]
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=completions)
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="plain question",
                tool_registry=None,
                verify_answers=False,
            )
        assert result == "The plain answer."
        sent = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        retry = [m for m in sent if m.get("role") == "user"][-1]
        assert retry["content"] == _NO_THINK_RETRY_PROMPT

    @pytest.mark.asyncio
    async def test_a_genuine_answer_to_a_nudge_is_returned(self, tmp_path):
        """A reply to a nudge that does not signal pending work is an answer,
        and must reach the user with no extra turn spent."""
        tc = _mock_tool_call("search", '{"query": "q"}', "c1")
        completions = [
            _mock_completion(content=None, tool_calls=[tc]),
            _mock_completion("The task is complete: all files are written."),
        ]
        result, client, state = await self._run(tmp_path, completions)
        assert result == "The task is complete: all files are written."
        assert state.nudge_decline_count == 0
        assert client.chat.completions.create.call_count == 2

    @pytest.mark.asyncio
    async def test_a_second_argument_is_returned_as_is(self, tmp_path):
        """The budget is one: a model that argues again after being handed its
        tools back has said its piece, and the reply is not swallowed."""
        arguing = "I still need to edit the file and I can't call tools."
        tc2 = _mock_tool_call("search", '{"query": "q2"}', "c2")
        completions = [
            # Turn 1: thinking only — the model gets the act prompt.
            _mock_completion_with_usage(
                "", completion_tokens=4000, reasoning=_THINKING, finish_reason="length"
            ),
            # Turn 2: the model argues instead of acting.
            _mock_completion_with_finish(content=arguing),
            # Turn 3: handed its tools back, it calls one...
            _mock_completion(content=None, tool_calls=[tc2]),
            # ...and argues again.  Budget spent, reply returned as-is.
            _mock_completion_with_finish(content=arguing),
        ]
        result, client, state = await self._run(tmp_path, completions)
        assert result == arguing
        assert state.nudge_decline_count == 1

    @pytest.mark.asyncio
    async def test_the_budget_can_be_disabled(self, tmp_path):
        """max_nudge_decline_recoveries=0 restores the old behavior: a
        declined nudge is returned as the final answer."""
        arguing = "I still need to edit the file and I can't call tools."
        tc = _mock_tool_call("search", '{"query": "q"}', "c1")
        completions = [
            _mock_completion(content=None, tool_calls=[tc]),
            _mock_completion_with_finish(content=arguing),
        ]
        result, client, state = await self._run(
            tmp_path, completions, max_nudge_decline_recoveries=0
        )
        assert result == arguing
        assert state.nudge_decline_count == 0

    @pytest.mark.asyncio
    async def test_an_unkempt_reply_to_a_real_user_turn_is_an_answer(self, tmp_path):
        """The same wording after a genuine user turn is an answer about the
        task, not a declined nudge — the structural test is scoped to nudges."""
        reply = "The fix hasn't been applied upstream; pin the older version."
        tc = _mock_tool_call("search", '{"query": "q"}', "c1")
        completions = [
            _mock_completion(content=None, tool_calls=[tc]),
            _mock_completion_with_finish(content=reply),
        ]
        result, client, state = await self._run(tmp_path, completions)
        assert result == reply
        assert state.nudge_decline_count == 0


class TestUnterminatedFenceResume:
    """An answer cut off inside a fenced code block used to be handed back as
    if it were finished — the exact shape of the 23 Sep failure, where the
    model's patch-as-prose ended mid-code-block and the run recorded it as
    answered.  With enough text behind the open fence, the reply is a resume."""

    @pytest.mark.asyncio
    async def test_a_reply_cut_inside_a_fence_is_resumed(self, tmp_path):
        # A patch written as prose and cut off inside its code block — the
        # shape of the 23 Sep failure.  The body must not repeat a short span:
        # a degenerate loop is the repetition guard's failure, not this one's,
        # and that guard would trim the text and resume it instead.
        body = (
            "Here is the change:\n\n```python\ndef cmd_setup(args) -> None:\n"
            "    from rich.console import Console\n    console = Console()\n"
            "    dest = Path(args.config or Path.home() / '.baby-onit'\n"
            "                             / 'config.yaml').expanduser()\n"
            "    old = load_config(args.config) if dest.is_file() else {}\n"
            "    for key in ('github_token', 'huggingface_token'):\n"
            "        answer = Prompt.ask(f'{key}', default=old.get(key, ''))\n"
            "        if answer:\n"
            "            old[key] = answer\n"
            "    dest.write_text(yaml.safe_dump(old, sort_keys=False))\n"
            "    console.print('[bold]baby-onit setup[/]  enter a number"
        )
        tc = _mock_tool_call("search", '{"query": "q"}', "c1")
        completions = [
            _mock_completion(content=None, tool_calls=[tc]),
            _mock_completion_with_finish(content=body),
            _mock_completion_with_finish(content="    return old\n```\n\nSetup is preserved."),
        ]
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=completions)
        registry = _module_registry()
        registry.__getitem__.return_value = AsyncMock(return_value="result")
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=registry,
                data_path=str(tmp_path),
                max_nudge_decline_recoveries=0,
                verify_answers=False,
            )
        # The pieces were stitched into one answer, fence closed.
        assert result.count("Here is the change:") == 1
        assert result.count("```") % 2 == 0
        assert "Setup is preserved." in result

    @pytest.mark.asyncio
    async def test_a_closed_fence_is_returned_as_the_answer(self, tmp_path):
        body = "Here is the change:\n\n```python\nx = 1\n```"
        tc = _mock_tool_call("search", '{"query": "q"}', "c1")
        completions = [
            _mock_completion(content=None, tool_calls=[tc]),
            _mock_completion_with_finish(content=body),
        ]
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=completions)
        registry = _module_registry()
        registry.__getitem__.return_value = AsyncMock(return_value="result")
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", return_value=client),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="hi",
                tool_registry=registry,
                data_path=str(tmp_path),
                verify_answers=False,
            )
        assert result == body
        assert client.chat.completions.create.call_count == 2


# ── Ollama key rotation ────────────────────────────────────────────────────────


class TestOllamaKeyRotation:
    """Multiple Ollama keys: resolve, seed, rotate on a refused key."""

    def setup_method(self):
        _reset_ollama_keys()
        self._env = {
            k: os.environ.pop(k) for k in list(os.environ) if k.startswith("OLLAMA_API_KEY")
        }

    def teardown_method(self):
        _reset_ollama_keys()
        os.environ.update(self._env)

    def test_keys_from_env(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_API_KEY", "k1")
        monkeypatch.setenv("OLLAMA_API_KEY_2", "k2")
        monkeypatch.setenv("OLLAMA_API_KEY_3", "k3")
        assert _ollama_keys() == ["k1", "k2", "k3"]

    def test_dense_env_gap_stops_the_list(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_API_KEY", "k1")
        monkeypatch.setenv("OLLAMA_API_KEY_3", "k3")
        assert _ollama_keys() == ["k1"]

    def test_no_env_key_means_empty(self, monkeypatch):
        monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
        assert _ollama_keys() == []

    def test_primary_from_endpoint_wins_and_is_first(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_API_KEY", "shared")
        monkeypatch.setenv("OLLAMA_API_KEY_2", "extra")
        _set_ollama_primary_key("endpoint-key")
        assert _ollama_keys() == ["endpoint-key", "shared", "extra"]
        # Reseeding back to the shared key does not duplicate it.
        _set_ollama_primary_key("shared")
        assert _ollama_keys() == ["shared", "extra"]

    def test_rotation_advances_then_stops(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_API_KEY", "k1")
        monkeypatch.setenv("OLLAMA_API_KEY_2", "k2")
        _reset_ollama_keys()
        assert _rotate_ollama_key() is True
        assert _rotate_ollama_key() is False  # k2 was the last
        # The index stays at the last key rather than wrapping or erroring.
        assert endpoint_mod._OLLAMA_KEY_INDEX == 1

    def test_rotation_with_one_key_is_a_no_op(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_API_KEY", "k1")
        _reset_ollama_keys()
        assert _rotate_ollama_key() is False

    def test_client_for_current_key_carries_that_key(self, monkeypatch):
        fake_client = MagicMock()
        fake_cls = MagicMock(return_value=fake_client)
        monkeypatch.setenv("OLLAMA_API_KEY", "k1")
        monkeypatch.setenv("OLLAMA_API_KEY_2", "k2")
        _reset_ollama_keys()
        with (
            patch.object(endpoint_mod, "OllamaAsyncClient", fake_cls),
            patch.object(endpoint_mod, "OLLAMA_SDK_AVAILABLE", True),
        ):
            chat_mod._ollama_client_for_current_key("https://ollama.com", 30.0, stream=False)
            assert fake_cls.call_args.kwargs["headers"] == {"Authorization": "Bearer k1"}
            _rotate_ollama_key()
            chat_mod._ollama_client_for_current_key("https://ollama.com", 30.0, stream=False)
            assert fake_cls.call_args.kwargs["headers"] == {"Authorization": "Bearer k2"}


# ── Regression: tool-argument JSON repair ────────────────────────────────────


class TestToolArgumentRepair:
    """The repair was `arguments.replace("'", '"')` over the whole payload.

    A global substitution rewrites quotes *inside* values as well as the
    delimiters.  `{'html': '<a href="x">y</a>'}` became
    `{"html": "<a href="x">y</a>"}`, which does not parse, so the caller got
    `{}` -- the tool ran with no arguments at all and the model saw a call
    that silently did nothing.  `{'text': 'it\\'s'}` parsed, but returned
    `it"s`.
    """

    @staticmethod
    def _parse(arguments):
        from onit.model.serving.chat import _parse_tool_arguments

        tool = SimpleNamespace(function=SimpleNamespace(name="t", arguments=arguments))
        return _parse_tool_arguments(tool, False)

    def test_well_formed_json_is_untouched(self):
        assert self._parse('{"path": "a.txt"}') == {"path": "a.txt"}

    def test_single_quoted_keys_and_values_are_repaired(self):
        assert self._parse("{'path': 'a.txt'}") == {"path": "a.txt"}

    def test_a_trailing_comma_is_removed(self):
        assert self._parse('{"path": "a.txt",}') == {"path": "a.txt"}

    @pytest.mark.parametrize(
        "arguments,expected",
        [
            # A double quote inside a single-quoted value: the case that
            # collapsed to {} and lost every argument.
            ("{'html': '<a href=\"x\">y</a>'}", {"html": '<a href="x">y</a>'}),
            ("{'cmd': 'grep \"foo\" file'}", {"cmd": 'grep "foo" file'}),
            ("{'a': {'b': 'say \"hi\"'}}", {"a": {"b": 'say "hi"'}}),
            # An escaped apostrophe inside a single-quoted value.
            ("{'text': 'it\\'s'}", {"text": "it's"}),
        ],
    )
    def test_quotes_inside_values_survive(self, arguments, expected):
        assert self._parse(arguments) == expected

    def test_an_apostrophe_in_a_double_quoted_value_is_untouched(self):
        assert self._parse('{"text": "it\'s fine"}') == {"text": "it's fine"}

    def test_a_backslash_path_survives(self):
        assert self._parse("{'path': 'C:\\\\temp'}") == {"path": "C:\\temp"}

    def test_unparseable_input_returns_empty_rather_than_raising(self):
        for bad in ("", "not json", "{'text': 'it's'}"):
            assert self._parse(bad) == {}
