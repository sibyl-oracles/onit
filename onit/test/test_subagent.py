"""Tests for the subagent tool (docs/SUBAGENTS.md).

Three layers, mirroring how the code itself is layered:

- Availability: who is offered ``spawn_subagent`` and who is not (depth
  ceiling, no-tools runs, disabled harness, missing runner).
- Unit: ``HarnessTools.run_subagent`` against a stub runner — argument
  validation, error shaping, timeout, cancellation, empty results, the
  semaphore bound.
- End-to-end: a real nested ``chat()`` inside ``chat()`` with mocked
  endpoints — the parent delegates, the child answers, a grandchild is
  refused, failures surface as tool messages, and two parallel calls are
  both answered.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from onit.model.serving.chat import MAX_CONCURRENT_SUBAGENTS, MAX_SUBAGENT_DEPTH, chat
from onit.model.serving.harness import HARNESS_TOOL_ITEMS, HarnessTools
from onit.model.serving.interpreter import DEFAULT_SUBAGENT_TIMEOUT, DEFAULT_TOOL_TIMEOUT

# ── helpers ────────────────────────────────────────────────────────────────────


def _registry(names=("search",)):
    """A minimal tool registry, the way the chat tests build one."""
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


def _mock_completion(content="ok", tool_calls=None):
    """One assistant turn, shaped like the OpenAI response object."""
    message = MagicMock()
    message.content = content
    message.tool_calls = tool_calls
    message.reasoning_content = None
    message.reasoning = None
    choice = MagicMock()
    choice.message = message
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    return resp


def _tool_call(name, arguments_json, call_id="call_1"):
    """One structured tool call.

    Attributes are set individually, not through ``MagicMock(name=...)`` —
    that kwarg sets the mock's repr name, and ``.function.name`` would stay
    an auto-created child mock, which every dispatch treats as a
    non-identifier (the reasoning-leak path).
    """
    call = MagicMock()
    call.id = call_id
    call.function.name = name
    call.function.arguments = arguments_json
    return call


def _mock_client(turns):
    """A client answering each create() with the next turn."""
    client = AsyncMock()
    client.chat.completions.create = AsyncMock(side_effect=list(turns))
    return client


def _names_sent(client):
    return [
        t["function"]["name"]
        for t in client.chat.completions.create.call_args.kwargs.get("tools", [])
    ]


_spawn_spec = next(i for i in HARNESS_TOOL_ITEMS if i["function"]["name"] == "spawn_subagent")


# ── schema ─────────────────────────────────────────────────────────────────────


class TestSchema:
    def test_declared_with_a_required_prompt(self):
        params = _spawn_spec["function"]["parameters"]
        assert params["required"] == ["prompt"]
        assert params["additionalProperties"] is False
        assert set(params["properties"]) == {"prompt", "model", "max_turns", "timeout"}

    def test_in_the_spec_index(self):
        import onit.model.serving.harness as h

        assert "spawn_subagent" in h._SPEC_BY_NAME


# ── availability ───────────────────────────────────────────────────────────────


class TestAvailability:
    def test_offered_with_a_data_path_and_a_runner(self, tmp_path):
        harness = HarnessTools(data_path=str(tmp_path), subagent_runner=AsyncMock())
        assert "spawn_subagent" in harness.names
        assert harness.handles("spawn_subagent")

    def test_offered_even_without_a_data_path(self):
        """The tool needs no disk: the child is a nested chat() call."""
        harness = HarnessTools(data_path="", subagent_runner=AsyncMock())
        assert "spawn_subagent" in harness.names

    def test_withheld_without_a_runner(self, tmp_path):
        """A harness built without a runner never offers the tool."""
        harness = HarnessTools(data_path=str(tmp_path))
        assert "spawn_subagent" not in harness.names
        assert not harness.handles("spawn_subagent")

    def test_withheld_when_disabled(self, tmp_path):
        harness = HarnessTools(data_path=str(tmp_path), enabled=False)
        assert "spawn_subagent" not in harness.names

    def test_tool_items_carry_the_schema(self, tmp_path):
        harness = HarnessTools(data_path=str(tmp_path), subagent_runner=AsyncMock())
        items = [i["function"]["name"] for i in harness.tool_items()]
        assert "spawn_subagent" in items

    def test_depth_ceiling_constant(self):
        assert MAX_SUBAGENT_DEPTH == 2
        assert MAX_CONCURRENT_SUBAGENTS >= 1


# ── run_subagent, against a stub runner ────────────────────────────────────────


class TestRunSubagent:
    def _harness(self, tmp_path, runner, **kw):
        return HarnessTools(data_path=str(tmp_path), subagent_runner=runner, **kw)

    @pytest.mark.asyncio
    async def test_the_report_is_wrapped_and_returned(self, tmp_path):
        runner = AsyncMock(return_value="the answer")
        result = await self._harness(tmp_path, runner).run_subagent({"prompt": "do x"})
        assert "the answer" in result
        assert result.startswith("Subagent report:")

    @pytest.mark.asyncio
    async def test_the_runner_gets_depth_plus_one(self, tmp_path):
        seen = {}

        async def runner(prompt, kwargs):
            seen.update(kwargs)
            return "ok"

        await self._harness(tmp_path, runner).run_subagent({"prompt": "p"})
        assert seen["agent_depth"] == 1

    @pytest.mark.asyncio
    async def test_model_and_max_turns_are_passed_through(self, tmp_path):
        seen = {}

        async def runner(prompt, kwargs):
            seen.update(kwargs)
            return "ok"

        harness = self._harness(tmp_path, runner)
        await harness.run_subagent({"prompt": "p", "model": "m", "max_turns": 7})
        assert seen["model"] == "m"
        assert seen["max_turns"] == 7

    @pytest.mark.asyncio
    async def test_an_empty_prompt_is_refused(self, tmp_path):
        runner = AsyncMock()
        result = await self._harness(tmp_path, runner).run_subagent({"prompt": "  "})
        assert "Error:" in result
        runner.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_empty_result_is_an_error_for_the_parent(self, tmp_path):
        runner = AsyncMock(return_value="   ")
        result = await self._harness(tmp_path, runner).run_subagent({"prompt": "p"})
        assert "Error:" in result

    @pytest.mark.asyncio
    async def test_a_non_string_result_is_an_error_for_the_parent(self, tmp_path):
        runner = AsyncMock(return_value=None)
        result = await self._harness(tmp_path, runner).run_subagent({"prompt": "p"})
        assert "Error:" in result

    @pytest.mark.asyncio
    async def test_timeout_cancels_and_reports(self, tmp_path):
        async def runner(prompt, kwargs):
            await asyncio.sleep(30)

        harness = self._harness(tmp_path, runner, subagent_timeout=0.05)
        result = await harness.run_subagent({"prompt": "p"})
        assert "timed out" in result

    @pytest.mark.asyncio
    async def test_the_tool_timeout_does_not_bound_a_subagent(self, tmp_path):
        """A child is a whole nested run, not one tool call.

        The tool timeout is a per-request figure (120s by default).  Applied
        to a subagent it cut healthy children off mid-run, which is what made
        a three-way fan-out come back "one returned, two timed out".
        """

        async def runner(prompt, kwargs):
            await asyncio.sleep(0.15)
            return "ok"

        harness = self._harness(tmp_path, runner, tool_timeout=0.05)
        assert harness.subagent_timeout == DEFAULT_SUBAGENT_TIMEOUT
        result = await harness.run_subagent({"prompt": "p"})
        assert "ok" in result
        assert "timed out" not in result

    @pytest.mark.asyncio
    async def test_the_subagent_budget_is_its_own_default(self, tmp_path):
        harness = self._harness(tmp_path, AsyncMock(return_value="ok"))
        assert harness.subagent_timeout == DEFAULT_SUBAGENT_TIMEOUT
        assert DEFAULT_SUBAGENT_TIMEOUT > DEFAULT_TOOL_TIMEOUT

    @pytest.mark.asyncio
    async def test_the_timeout_message_names_the_subagent_budget(self, tmp_path):
        async def runner(prompt, kwargs):
            await asyncio.sleep(30)

        harness = self._harness(tmp_path, runner, subagent_timeout=0.05)
        result = await harness.run_subagent({"prompt": "p"})
        assert "0s" in result or "0.05" in result or "timed out" in result

    @pytest.mark.asyncio
    async def test_a_runner_exception_is_an_error_for_the_parent(self, tmp_path):
        async def runner(prompt, kwargs):
            raise RuntimeError("no endpoint")

        result = await self._harness(tmp_path, runner).run_subagent({"prompt": "p"})
        assert "could not be run" in result

    @pytest.mark.asyncio
    async def test_cancellation_propagates(self, tmp_path):
        """The parent's turn ending must unwind the child, not be swallowed."""
        started = asyncio.Event()

        async def runner(prompt, kwargs):
            started.set()
            await asyncio.sleep(30)

        harness = self._harness(tmp_path, runner, tool_timeout=30)
        task = asyncio.ensure_future(harness.run_subagent({"prompt": "p"}))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    @pytest.mark.asyncio
    async def test_the_semaphore_bounds_the_fan_out(self, tmp_path):
        """At most N runner calls are in flight at once."""
        inflight = 0
        peak = 0
        lock = asyncio.Lock()

        async def runner(prompt, kwargs):
            nonlocal inflight, peak
            async with lock:
                inflight += 1
                peak = max(peak, inflight)
            await asyncio.sleep(0.05)
            async with lock:
                inflight -= 1
            return "ok"

        harness = self._harness(
            tmp_path, runner, tool_timeout=10, subagent_semaphore=asyncio.Semaphore(2)
        )
        results = await asyncio.gather(
            *(harness.run_subagent({"prompt": f"p{i}"}) for i in range(6))
        )
        assert all("ok" in r for r in results)
        assert peak <= 2

    @pytest.mark.asyncio
    async def test_without_a_semaphore_calls_run_unbounded(self, tmp_path):
        seen = []

        async def runner(prompt, kwargs):
            seen.append(prompt)
            return "ok"

        harness = self._harness(tmp_path, runner)
        results = await asyncio.gather(
            *(harness.run_subagent({"prompt": f"p{i}"}) for i in range(3))
        )
        assert all("ok" in r for r in results)
        assert len(seen) == 3


# ── end to end: chat() nesting chat() ──────────────────────────────────────────


class TestEndToEnd:
    """The parent model calls spawn_subagent; a real child chat() answers it."""

    @staticmethod
    def _client_for_calls(responses):
        """A client whose create() side_effect is a list of completions."""
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=list(responses))
        return client

    @pytest.mark.asyncio
    async def test_parent_delegates_and_child_answers(self, tmp_path):
        """One parent tool turn -> a child chat() run -> the report arrives
        as a tool message in the parent's history."""
        parent_client = self._client_for_calls(
            [
                # turn 1: parent calls spawn_subagent
                _mock_completion(
                    content=None,
                    tool_calls=[
                        _tool_call(
                            "spawn_subagent",
                            '{"prompt": "summarize the doc"}',
                            "call_1",
                        )
                    ],
                ),
                # turn 2: parent answers after receiving the report
                _mock_completion(content="The doc says hello."),
            ]
        )
        child_client = self._client_for_calls([_mock_completion(content="doc summary")])

        # AsyncOpenAI is constructed by chat(): the parent's run first, then
        # the child's when the runner fires.
        clients = [parent_client, child_client]

        def client_factory(*a, **kw):
            if clients:
                return clients.pop(0)
            return self._client_for_calls([_mock_completion(content="unused")])

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", side_effect=client_factory),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Summarize the doc for me.",
                tool_registry=_registry(),
                data_path=str(tmp_path),
            )

        # The parent finished on the report
        assert result == "The doc says hello."
        # The child was actually run: exactly one child turn happened
        assert child_client.chat.completions.create.call_count == 1
        # The parent's second request carried the report as a tool message
        parent_calls = parent_client.chat.completions.create.call_args_list
        tool_messages = [
            m
            for m in parent_calls[-1].kwargs.get("messages", [])
            if isinstance(m, dict) and m.get("role") == "tool"
        ]
        assert tool_messages, "the parent never received the subagent report"
        assert any("doc summary" in (m.get("content") or "") for m in tool_messages)

    @pytest.mark.asyncio
    async def test_the_child_runs_on_the_parents_model(self, tmp_path):
        """A child inherits the model id the parent's request already used.

        Left to resolve its own, a child on a cloud host can be answered with
        a different — often larger and slower — model than the parent runs,
        and a slow child is a child that reaches its timeout while the
        parent's own turns never did.
        """
        parent_client = self._client_for_calls(
            [
                _mock_completion(
                    content=None,
                    tool_calls=[_tool_call("spawn_subagent", '{"prompt": "do x"}', "call_1")],
                ),
                _mock_completion(content="done"),
            ]
        )
        child_client = self._client_for_calls([_mock_completion(content="child ok")])
        clients = [parent_client, child_client]

        def client_factory(*a, **kw):
            return (
                clients.pop(0)
                if clients
                else self._client_for_calls([_mock_completion(content="unused")])
            )

        resolve = AsyncMock(return_value="resolved-model")
        with (
            patch("onit.model.serving.chat.AsyncOpenAI", side_effect=client_factory),
            patch("onit.model.serving.chat._resolve_model_id", resolve),
        ):
            await chat(
                host="http://localhost:8000/v1",
                model="parent-model",
                instruction="delegate",
                tool_registry=_registry(),
                data_path=str(tmp_path),
            )

        # The child's own request named the parent's model, so no resolution
        # was needed for it: the one call to the resolver is the parent's.
        child_kwargs = child_client.chat.completions.create.call_args.kwargs
        assert child_kwargs["model"] == "parent-model"
        assert resolve.await_count == 0

    @pytest.mark.asyncio
    async def test_not_offered_at_the_depth_ceiling(self, tmp_path):
        """A run at MAX_SUBAGENT_DEPTH offers no spawn tool: a child cannot
        spawn a grandchild."""
        client = self._client_for_calls([_mock_completion(content="ok")])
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
                tool_registry=_registry(),
                data_path=str(tmp_path),
                agent_depth=MAX_SUBAGENT_DEPTH,
            )
        assert "spawn_subagent" not in _names_sent(client)

    @pytest.mark.asyncio
    async def test_offered_below_the_ceiling(self, tmp_path):
        client = self._client_for_calls([_mock_completion(content="ok")])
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
                tool_registry=_registry(),
                data_path=str(tmp_path),
                agent_depth=MAX_SUBAGENT_DEPTH - 1,
            )
        assert "spawn_subagent" in _names_sent(client)

    @pytest.mark.asyncio
    async def test_withheld_from_a_run_with_no_tools(self, tmp_path):
        client = self._client_for_calls([_mock_completion(content="ok")])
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
                tool_registry=None,
                data_path=str(tmp_path),
            )
        assert _names_sent(client) == []

    @pytest.mark.asyncio
    async def test_withheld_when_harness_tools_are_disabled(self, tmp_path):
        client = self._client_for_calls([_mock_completion(content="ok")])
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
                tool_registry=_registry(),
                data_path=str(tmp_path),
                harness_tools=False,
            )
        assert "spawn_subagent" not in _names_sent(client)

    @pytest.mark.asyncio
    async def test_two_parallel_calls_are_both_answered(self, tmp_path):
        """A fan-out turn: two spawn_subagent calls in one turn, both run
        concurrently and both reports land in the parent's history."""
        call_a = _tool_call("spawn_subagent", '{"prompt": "task a"}', "call_a")
        call_b = _tool_call("spawn_subagent", '{"prompt": "task b"}', "call_b")
        parent_client = self._client_for_calls(
            [
                _mock_completion(content=None, tool_calls=[call_a, call_b]),
                _mock_completion(content="both done"),
            ]
        )

        child_clients = [
            self._client_for_calls([_mock_completion(content="report a")]),
            self._client_for_calls([_mock_completion(content="report b")]),
        ]
        # Construct order: the parent's client first, then the children's as
        # each runner fires.
        clients = [parent_client] + child_clients

        def client_factory(*a, **kw):
            if clients:
                return clients.pop(0)
            return self._client_for_calls([_mock_completion(content="unused")])

        with (
            patch("onit.model.serving.chat.AsyncOpenAI", side_effect=client_factory),
            patch(
                "onit.model.serving.chat._resolve_model_id",
                new_callable=AsyncMock,
                return_value="test-model",
            ),
        ):
            result = await chat(
                host="http://localhost:8000/v1",
                instruction="Do a and b.",
                tool_registry=_registry(),
                data_path=str(tmp_path),
            )

        assert result == "both done"
        # Both child runs happened: each child answered exactly one turn.
        assert all(c.chat.completions.create.call_count == 1 for c in child_clients)
        # The parent's second request carried both reports as tool messages.
        parent_calls = parent_client.chat.completions.create.call_args_list
        tool_contents = [
            m.get("content") or ""
            for m in parent_calls[-1].kwargs.get("messages", [])
            if isinstance(m, dict) and m.get("role") == "tool"
        ]
        assert any("report a" in t for t in tool_contents)
        assert any("report b" in t for t in tool_contents)


class TestSubagentCounts:
    """The live fan-out the status footer shows (set_subagent_counts)."""

    def _harness(self, tmp_path, runner, **kw):
        return HarnessTools(data_path=str(tmp_path), subagent_runner=runner, **kw)

    @pytest.mark.asyncio
    async def test_counts_report_start_and_finish(self, tmp_path):
        seen = []

        async def runner(prompt, kwargs):
            return "ok"

        h = self._harness(tmp_path, runner, on_subagent_counts=lambda r, c: seen.append((r, c)))
        await h.run_subagent({"prompt": "p"})
        # started: 1 running, 0 done; finished: 0 running, 1 done
        assert seen == [(1, 0), (0, 1)]

    @pytest.mark.asyncio
    async def test_concurrent_batch_shows_running_then_drains(self, tmp_path):
        seen = []

        async def runner(prompt, kwargs):
            await asyncio.sleep(0.05)
            return f"done {prompt}"

        h = self._harness(tmp_path, runner, on_subagent_counts=lambda r, c: seen.append((r, c)))
        await asyncio.gather(*(h.run_subagent({"prompt": str(i)}) for i in range(3)))
        assert max(r for r, _ in seen) == 3  # peak: three at once
        assert seen[-1] == (0, 3)  # drained: none running, three done

    @pytest.mark.asyncio
    async def test_a_failing_subagent_still_decrements(self, tmp_path):
        seen = []

        async def runner(prompt, kwargs):
            raise RuntimeError("boom")

        h = self._harness(tmp_path, runner, on_subagent_counts=lambda r, c: seen.append((r, c)))
        result = await h.run_subagent({"prompt": "p"})
        assert "could not be run" in result
        assert seen[-1] == (0, 1)  # finished is published even on failure

    @pytest.mark.asyncio
    async def test_a_failing_callback_never_fails_the_tool(self, tmp_path):
        async def runner(prompt, kwargs):
            return "ok"

        def bad_callback(r, c):
            raise RuntimeError("callback boom")

        h = self._harness(tmp_path, runner, on_subagent_counts=bad_callback)
        result = await h.run_subagent({"prompt": "p"})
        assert "Subagent report:" in result

    @pytest.mark.asyncio
    async def test_no_callback_still_tracks_the_counts(self, tmp_path):
        async def runner(prompt, kwargs):
            return "ok"

        h = self._harness(tmp_path, runner)
        await h.run_subagent({"prompt": "p"})
        assert (h.subagents_running, h.subagents_completed) == (0, 1)
