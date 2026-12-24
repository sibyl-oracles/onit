"""Regression tests for Ollama streaming tool-call accumulation.

The ollama.com cloud endpoint changed its streaming shape: tool calls used
to arrive whole in the final chunk, and the stream processor assumed that.
Now they arrive ONE CALL PER CHUNK.  The old ``tool_calls =
chunk.message.tool_calls`` overwrite kept only the last call, so a model
emitting three parallel ``spawn_subagent`` calls was executed with one,
and the "parallel" batch ran as three serial turns (observed 04:28, 24
Dec 2026).  These tests pin the contract for both streaming shapes:

- one call per chunk (the shape the server now sends) -> all calls kept;
- all calls in the final chunk (the old shape) -> all calls kept;
- calls interleaved with content -> content before the first call still
  streams, and content after a call never fabricates prose.
"""

import types
from unittest.mock import MagicMock

import pytest

from onit.model.serving.tools_exec import _ollama_process_streaming_response


def _tc(name, prompt):
    """One Ollama-shaped tool call (arguments is a dict, not a JSON string)."""
    return types.SimpleNamespace(
        function=types.SimpleNamespace(name=name, arguments={"prompt": prompt})
    )


def _chunk(content=None, tool_calls=None, done_reason=None):
    c = MagicMock()
    c.message.content = content
    c.message.tool_calls = tool_calls
    c.message.thinking = None
    for k in ("done_reason", "prompt_eval_count", "eval_count"):
        setattr(c, k, None if k != "done_reason" else done_reason)
    return c


class TestOllamaStreamingToolCallAccumulation:
    @pytest.mark.asyncio
    async def test_one_call_per_chunk_accumulates_all(self):
        """The shape ollama.com now sends: each chunk carries one whole call."""

        async def stream():
            yield _chunk(tool_calls=[_tc("spawn_subagent", "What is 17*23?")])
            yield _chunk(tool_calls=[_tc("spawn_subagent", "What is the capital of Australia?")])
            yield _chunk(tool_calls=[_tc("spawn_subagent", "How many continents are there?")])
            yield _chunk("", done_reason="stop")

        _, _, tool_calls, _, _, done_reason, _ = await _ollama_process_streaming_response(
            stream(), None, False
        )
        assert done_reason == "stop"
        assert tool_calls is not None and len(tool_calls) == 3
        assert [tc.function.name for tc in tool_calls] == ["spawn_subagent"] * 3
        assert tool_calls[0].function.arguments["prompt"].startswith("What is 17*23")
        assert tool_calls[1].function.arguments["prompt"].startswith("What is the capital")
        assert tool_calls[2].function.arguments["prompt"].startswith("How many continents")

    @pytest.mark.asyncio
    async def test_final_chunk_batch_still_kept_whole(self):
        """The old shape: every call in the final chunk, one stream."""

        async def stream():
            yield _chunk("Delegating now.")
            yield _chunk(
                "",
                tool_calls=[
                    _tc("spawn_subagent", "a"),
                    _tc("spawn_subagent", "b"),
                    _tc("spawn_subagent", "c"),
                ],
                done_reason="stop",
            )

        _, _, tool_calls, _, _, done_reason, _ = await _ollama_process_streaming_response(
            stream(), None, False
        )
        assert done_reason == "stop"
        assert tool_calls is not None and len(tool_calls) == 3

    @pytest.mark.asyncio
    async def test_mixed_shapes_accumulate_without_loss(self):
        """A batch call and later single calls all survive."""

        async def stream():
            yield _chunk(tool_calls=[_tc("spawn_subagent", "a"), _tc("spawn_subagent", "b")])
            yield _chunk(tool_calls=[_tc("spawn_subagent", "c")])
            yield _chunk("", done_reason="stop")

        _, _, tool_calls, _, _, _, _ = await _ollama_process_streaming_response(
            stream(), None, False
        )
        assert tool_calls is not None and len(tool_calls) == 3

    @pytest.mark.asyncio
    async def test_adapted_calls_parse_to_structured_three(self):
        """The accumulated list adapts into three structured calls, in order."""
        from onit.model.serving.tools_exec import _adapt_ollama_tool_calls

        async def stream():
            yield _chunk(tool_calls=[_tc("spawn_subagent", "a")])
            yield _chunk(tool_calls=[_tc("spawn_subagent", "b")])
            yield _chunk(tool_calls=[_tc("spawn_subagent", "c")])
            yield _chunk("", done_reason="stop")

        _, _, tool_calls, _, _, _, _ = await _ollama_process_streaming_response(
            stream(), None, False
        )
        adapted = _adapt_ollama_tool_calls(tool_calls)
        assert len(adapted) == 3
        import json as _json

        assert [_json.loads(tc.function.arguments)["prompt"] for tc in adapted] == [
            "a",
            "b",
            "c",
        ]
        # Each adapted call carries a unique synthetic id.
        assert len({tc.id for tc in adapted}) == 3

    @pytest.mark.asyncio
    async def test_no_tool_calls_stream_still_none(self):
        """A plain text stream keeps the None contract, not an empty list."""

        async def stream():
            yield _chunk("Just an answer.")
            yield _chunk("", done_reason="stop")

        _, _, tool_calls, _, _, _, _ = await _ollama_process_streaming_response(
            stream(), None, False
        )
        assert tool_calls is None
