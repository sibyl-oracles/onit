# OnIt 0.1.5

Release notes for v0.1.5, distilled from the **327 commits** since `v0.1.4` (2026-08-22).

## Highlights

- **Memory between sessions** — the agent remembers across runs, with a wiki gate that measures before it defaults on.
- **The learn loop** — event store, reflector, actuator, playbook, and a skill library (Loops A/B/C) fed by GAIA + SimpleQA benchmarks.
- **Native macOS SwiftUI client** — voice commands ("run it", "onit, stop"), dictation, inline audio/video playback, per-answer model/provider/token stats.
- **Local TTS via Kokoro** — a `speak` tool, web speaker toggle, and read-aloud that summarizes instead of reading everything.
- **Live resource footer** — CPU/GPU/disk I/O ticker in the TUI, width-aware, with adaptive units and a disk segment.
- **Safer bash tool** — heredoc-body checks, setuid/setgid chmod refusal, allowlist bypasses closed, session jail as a true containment test.
- **Serving defaults raised** — reasoning on by default, 1M context window, 32 768-token output budget.

## Features

- `onit --version` answers during parsing; sessions: name at start, rename, delete by row/name/id or range (`--delete 20-32`); unified `--session` flag family.
- `feat(learn)`: event store (one log, two loops), the ruler + recall path + outcome signals, the playbook (Loop B store/curator/injection), the skill library (Loop C miner/gate/server).
- `feat(macos)`: Keys & Models tab, mic-button dictation via Speech framework, streaming CPU fixes, sidecar reaped on quit.
- `feat(setup)`: per-endpoint keys, multiple accounts per host/model, multi-endpoint presets + full-endpoint smoke test (`doctor`), HF_TOKEN auth for HuggingFace endpoints, deletable secrets, shared Ollama key.
- `feat(tui)`: stats line names the session; live ticker refreshes every 2 s during a turn.
- `feat(ui)`: audio is a first-class file kind; the endpoints/keys surface a GUI needs; intermediate agent turns folded into one-line step markers.
- `feat(bench)`: default eval target = agent's vLLM serving setup; Qwen/Qwen3.8-27B pinned, first baseline; SWE-bench and LiveCodeBench removed.
- `feat(web_search)`: Tavily as optional first search tier.
- `feat(serve)`: sweep orphaned/zombie processes on task and server completion.
- `feat(metrics)`: per-task token stats line under every answer; build named in the stats line.
- `feat(chat)`: recover a repeated-call loop instead of ending the task.
- `feat(memory)`: the wiki gate — measure before default-on.

## Bug fixes

- **Bash/permissions** — heredoc bodies checked when code; two allowlist bypasses closed; permission-rule segments split on every command position; octal setuid/setgid chmod refused; session jail is containment, not prefix.
- **Chat/streaming** — mid-stream read timeouts caught (SDK's vendored httpx); truncated answers no longer end on a stalled resume; declined nudges recovered; tool-argument quotes repaired without rewriting quoted values.
- **Resource monitor** — GPUs attributed from open device FDs, child environments, and ONIT_TREE_PID markers; reparented processes handled; busy fallback narrowed to onit's devices; footer no longer guesses a card ("no GPU").
- **macOS** — SSE frame-boundary drop fixed (answers never arrived); spoken clear wipes the accumulator; recognizer no longer overwrites the draft; transcript follows the agent and stays pinned to newest line; sidecar harness reaped on quit.
- **MCP** — stdio server children no longer import the full onit stack; tools enumerated through the installed fastmcp; web search retries the flaky ddgs fallback with provider reasons.
- **Setup/doctor** — endpoints-list config and Ollama :cloud model names recognized; env-var shadowing honest in '-' deletes; keychain errors surfaced on file-storage fallback.
- **CLI** — `onit --resume` resolved `OnIt` through a lookup that never ran; soft-wrap line editing fixed; interrupted turns saved.
- **Secrets/policy** — credential shapes redacted at every on-disk write; bash output masks secret values; env pattern no longer matched dotenv filenames; refusal loops bail at 2.
- **Web/serve** — MAX_SIZE enforced on bytes received, not Content-Length; pooled MCP clients closed on live loop.
- **Packaging/deps** — psutil declared a direct dependency; pyte added to test extras; `all` extra now installs something; agent-client-protocol bounded <1.0 in bench extra.
- **Grep safety** — binary files skipped in every recursive grep (shared scan_guard); read rate capped (`pv -L`); network mounts guarded; scans time-bound; greps scoped to text by default.

## Docs & internals

- README restructured: text UI first, then web UI; setup simplified with three concrete examples.
- 38 docs commits, 15 refactors, 12 style (ruff), 13 chore, 8 test fixes, 6 perf.

**Full Changelog**: https://github.com/sibyl-oracles/onit/compare/v0.1.4...v0.1.5
