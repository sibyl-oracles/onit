# Subagents

Spawn subagents: short-lived, in-process child agent runs that a parent agent
delegates a task to, waits on, and folds the result of into its own answer.

## Design

A subagent is **not** a new process, thread, or session object. It is a nested
`onit.model.serving.chat()` call, executed inside the tool-execution slot of
the parent's agentic loop. The child gets its own message list, its own tool
loop, its own compaction — everything a normal run has — and returns one
final string to the parent, which arrives as an ordinary tool result.

This rides on properties the codebase already has:

- **Harness tools ride in the same payload as MCP tools** (`chat.py`), so
  `spawn_subagent` is just one more tool from the model's side; only the
  dispatch is local (`tools_exec.py` answers `harness.handles()` calls in
  process).
- **Parallelism is free**: multiple `spawn_subagent` calls in one turn are
  gathered concurrently by the existing parallel tool dispatcher. The
  chat-completions request is sent with `parallel_tool_calls: True` — some
  OpenAI-compatible servers default it to False and force one tool call per
  turn, which would re-serialize whatever the model asked to batch.
- **Cleanup is structural**: a coroutine, not a process. When the parent's
  turn ends (or is cancelled), the child unwinds with it. No lifecycle code.

## The tool

Name: `spawn_subagent`.

| Argument  | Type   | Required | Notes                                                        |
| --------- | ------ | -------- | ------------------------------------------------------------ |
| prompt    | string | yes      | The subagent's task. Self-contained: the child does not       |
|           |        |          | see the parent's conversation.                               |
| model     | string | no       | Override the child's model (e.g. a cheaper one).              |
| max_turns | int    | no       | Cap on the child's agentic-loop iterations; when absent the   |
|           |        |          | child inherits the parent run's cap (unbounded by default).   |

Offered only when `agent_depth < MAX_SUBAGENT_DEPTH` (default 2), so
grandchildren are structurally impossible, and only when the run has other
tools of its own (harness tools follow the same rule).

## Instantiation (how the parent creates one)

1. The parent model emits a `spawn_subagent` tool call.
2. `tools_exec._execute_tool` classifies it via `harness.handles()` and
   dispatches through `HarnessTools.adispatch` — the same path
   `run_code` uses.
3. The harness builds the child tool payload and calls back into `chat()`:

```python
result = await chat(
    host=..., model=child_model,
    instruction=arguments["prompt"],
    tool_registry=parent_registry,   # same MCP tools; gated ones are denied
    chat_ui=None,                    # silent run
    data_path=data_path,             # same sandbox / trust boundary
    session_id=session_id,
    harness_tools=True,
    agent_depth=parent_depth + 1,
)
```

The returned string (or an error string) is appended as the tool message, so
the parent continues on the normal path. `spawn_subagent` calls made together
run concurrently, bounded by a semaphore (`MAX_CONCURRENT_SUBAGENTS`, default
4) so fan-out cannot saturate the endpoint.

## Safety and session-log hygiene

- **Depth guard**: the tool appears in the payload only at depth 0 (and 1);
  `chat()` passes `agent_depth` down, and the harness consults it.
- **Timeout**: the child is wrapped in `asyncio.wait_for` with the subagent
  budget — `DEFAULT_SUBAGENT_TIMEOUT` (600s), overridable per deployment with
  `serving.subagent_timeout`. It is deliberately **not** the tool timeout: a
  tool call is one round trip, a subagent is a whole nested run, and holding
  children to the 120s tool figure cut healthy runs off mid-flight (a
  three-way fan-out came back "one returned, two timed out", and the parent
  spent its next turn re-delegating). On expiry the coroutine is cancelled
  and the parent sees `Error: subagent timed out after Ns`.
- **Model inheritance**: a child runs on the model id the parent's own
  request used (`subagent_model` overrides it). Passing `None` sent every
  child through model auto-detection, which on a cloud host can answer with a
  different, slower model than the parent is running — a slow child is a
  child that reaches its timeout while the parent's turns never did.
- **No session-log writes**: the child runs with `session_path=None`, so it
  never appends to the parent's turn log, never calls
  `sessions.update_session()`, and never records a trajectory. The subagent
  is visible in the parent's history exactly once — as its tool call and
  returned result.
- **Gated tools denied**: a child runs silently (`chat_ui=None`), so it
  cannot answer an approval prompt; tools needing approval are refused for
  the child rather than auto-approved.
- **Failure isolation**: an exception inside the child is caught (the
  parallel dispatcher gathers with `return_exceptions=True`) and surfaces as
  an `Error: ...` tool message; the parent's turn continues.

## Cleanup

Structural. The subagent is an asyncio coroutine owned by the tool-execution
frame. When `chat()` returns it is done; when the parent turn is cancelled,
`asyncio.gather` propagates the cancellation into the child and its own loop
unwinds. On timeout, `asyncio.wait_for` cancels it. There is nothing to kill,
no state to reclaim, and nothing written anywhere unless a future sidecar
flag is turned on.

## Deferred

Inter-agent communication channels between agent sessions (file inboxes,
`send_to_session` / `check_inbox`, cross-session gating) are **not** part of
this. They compose on top later: subagents are synchronous and short-lived;
channels would add the async, persistent dimension. The only future-facing
requirement is that any persisted subagent record carries `session_id` and
`parent_turn` from day one.

## Testing

`onit/test/test_subagent.py` covers: the tool's availability gating (depth,
no-tools runs, `harness_tools=False`), end-to-end nesting through
`chat()` with mocked endpoints (parent -> child -> grandchild refusal),
argument validation, timeout, and error surfacing.
