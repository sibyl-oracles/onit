"""The interface chat() expects from a UI.

This lives in ``onit/contract/`` rather than ``onit/ui/`` on purpose: it is
the one thing both sides of the harness/UI boundary are allowed to import.
The harness (``onit/onit.py``, ``onit/model/serving/chat.py``) names the
contract without importing any front end, and each front end \u2014 terminal,
web, and the native app \u2014 implements it without the harness knowing which
one it was handed.  ``onit/test/test_ui_isolation.py`` enforces that no
harness module imports ``onit.ui`` at module level.

chat() reports everything it does through one ``chat_ui`` object: streamed
tokens, tool spinners, context gauges, verification notices.  Three classes
implement it — ChatUI (the terminal), StreamingAdapter (callback-based
clients such as the web UI and A2A), and nothing (``None``, a run with no
one watching).  This Protocol names the contract so the signature in
chat.py says what it accepts instead of ``Any``, and so a new front end can
be checked against the full surface instead of discovering missing hooks at
runtime.

Two members are deliberately absent: ``notice`` and ``ask_approval``.
chat() probes both with ``getattr`` because they are genuine capabilities,
not guarantees — a UI without ``ask_approval`` simply cannot approve a
gated command, and chat() must refuse rather than crash.  Declaring them
here would promise what half the implementations cannot deliver.

``model_name`` and ``provider_name`` are attributes, not methods: chat()
writes the resolved model id and the answering endpoint's provider label
onto the UI so the interface can label answers with them.

Beyond this protocol sits a second, smaller audience: the interactive
shell in ``onit/onit.py`` reads and writes a handful of members the run
loop never touches — the transcript (``add_message``, ``messages``), the
input history and prompt (``input_history``, ``get_user_input``,
``get_user_input_async``), the stats footer (``turn_start``,
``record_run_stats``, ``format_meta``), and the per-UI facts
(``session_name``, ``data_path``, ``console``, ``execution_logs``).
``ChatShellProtocol``, below, names that surface for a front end that
plays the interactive loop — today only the terminal UI.  ``launch`` and
``notice`` remain deliberately undeclared: both are capabilities the
shell probes with ``hasattr``/``getattr``, because half the
implementations cannot deliver them.
"""

from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable


@runtime_checkable
class ChatUIProtocol(Protocol):
    """Everything chat() may call on a UI it is handed.

    Implementations: ChatUI (onit/ui/text.py), StreamingAdapter
    (onit/onit.py).  WebApiUI (onit/ui/api.py) never reaches chat() — it
    serves only the onit.py subset (add_message, add_log, tool_log,
    tool_progress, console, launch) — so it does not implement this.  One caller, agent_session,
    does pass the shell's ``self.chat_ui`` into chat(); in web mode that
    object is a StreamingAdapter, and the client_to_agent loop that would
    hand over a WebApiUI is never started in web mode, so the claim holds
    on every path that can run.
    """

    # ── streaming ────────────────────────────────────────────────────
    def stream_start(self) -> None: ...
    def stream_token(self, token: str) -> None: ...
    def stream_think_token(self, token: str) -> None: ...
    def stream_end(self, elapsed: str = "") -> None: ...
    def stream_fold(self, summary: str = "") -> None: ...

    # ── tool reporting ───────────────────────────────────────────────
    def add_tool_call(self, name: str, arguments: dict) -> None: ...
    def add_tool_result(self, name: str, result: str, truncate: int = 300) -> None: ...
    def show_tool_start(self, name: str, arguments: dict) -> None: ...
    def show_tool_done(self, name: str, result: str, success: bool = True) -> None: ...
    def start_tool_spinner(self, name: str, arguments: dict) -> None: ...
    def stop_tool_spinner(self) -> None: ...
    def start_tool_batch(self, calls: list) -> None: ...
    def end_tool_batch(self) -> None: ...
    def tool_log(self, name: str, data, level: str = "info") -> None: ...
    def tool_progress(self, name: str, elapsed_seconds: int) -> None: ...

    # ── run events ───────────────────────────────────────────────────
    def add_log(self, message: str, level: str = "info") -> None: ...
    def show_context_compaction(self, orig_msg_count: int, summary_chars: int) -> None: ...
    def show_turn_limit(self, limit: int) -> None: ...
    def verification_start(self) -> None: ...
    def verification_end(self, answer: str, note: str) -> None: ...
    def verification_correction(self, answer: str, note: str) -> None: ...

    # ── gauges and accounting ────────────────────────────────────────
    def set_metrics(self, sink: dict) -> None: ...
    def set_subagent_counts(self, running: int, completed: int) -> None: ...
    def set_token_budgets(
        self, max_output_tokens: int = 0, max_context_tokens: int = 0
    ) -> None: ...
    def set_context_usage(self, pct: float, max_tokens: int = 0) -> None: ...
    def set_turn_context(self, tools_run: int = 0) -> None: ...

    # ── attributes ───────────────────────────────────────────────────
    model_name: str
    # Short endpoint label for the stats footer, set by chat() alongside
    # model_name.  Declared here so a UI without a chat() of its own can
    # still name the provider that answered.
    provider_name: str


@runtime_checkable
class ChatShellProtocol(ChatUIProtocol, Protocol):
    """Everything the interactive shell may call on a UI it drives.

    ``onit/onit.py`` builds the front end itself and then reads and writes
    a slice of it the run loop never sees: the transcript, the input
    history and prompt, the stats footer, and the per-UI facts.  This
    protocol names that slice so the shell's expectations are written down
    \u2014 and so a front end that wants to play the interactive loop (a native
    app, a REPL) knows the full surface before it crashes on one.

    Implementations: ChatUI (onit/ui/text.py) \u2014 the only front end that
    plays the loop today.  StreamingAdapter and WebApiUI deliberately do
    not: the web path drives tasks through callbacks and SSE, not through
    a shared shell loop, and declares no shell surface.

    Still probed, not declared:
    - ``launch`` \u2014 only the web server has an event loop to hand over;
      the terminal UI is already running one.
    - ``notice`` \u2014 a run-event channel; front ends without a log panel
      have nothing to route it to.
    """

    # \u2500\u2500 transcript \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def add_message(
        self, role: Literal["user", "assistant", "system"], response: str, elapsed: str = ""
    ) -> None: ...
    @property
    def messages(self) -> Sequence[Any]: ...

    # \u2500\u2500 input \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    # Arrow-key history for the prompt; append-only from the shell's side
    # (a resumed session pre-fills it from the JSONL it just loaded).
    input_history: Sequence[str]

    def get_user_input(self) -> str: ...
    async def get_user_input_async(self) -> str: ...

    # \u2500\u2500 stats footer \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    def turn_start(self) -> None: ...
    def record_run_stats(
        self, metrics: dict | None = None, *, elapsed: float | None = None, token_rate: bool = True
    ) -> str: ...
    def format_meta(self, elapsed_secs: float, tok_s: float = 0.0) -> str: ...

    # \u2500\u2500 per-UI facts \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    # The session label for the footer, written by the shell; the data dir
    # a UI saves code files under, written when a run produced some; the
    # console the shell prints its own banners through; and the run-event
    # log a UI keeps for post-hoc error display.
    session_name: str
    data_path: str
    console: Any
    execution_logs: Sequence[Mapping[str, Any]]
