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


Text-based UI components for the application.

If the `rich` library is available, it will be used to enhance the console output.
If not, it will fall back to standard print statements.

"""

import asyncio
import getpass
import json
import os
import shutil
import sys
import time
import threading
import unicodedata

if sys.platform != "win32":
    import tty
    import termios
    import select as _select
else:
    import msvcrt
from collections import deque
from dataclasses import dataclass
from rich.console import Console, Group
from rich.panel import Panel
from rich.text import Text

from rich.theme import Theme
from rich.status import Status
from rich.rule import Rule
from rich.table import Table
from rich.box import Box
from rich.box import ROUNDED, HEAVY
from datetime import datetime
import re

# Matches complete ANSI/VT escape sequences (CSI, OSC, and simple two-char
# ones) for stripping in the screen-capture buffer.
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-_]")

from typing import Optional, Literal, Union

try:
    from onit import __version__ as ONIT_VERSION
except Exception:  # package metadata unavailable (e.g. standalone import)
    ONIT_VERSION = ""


HORIZONTAL_THICK = Box("━━━━\n    \n━━━━\n    \n    \n    \n    \n━━━━\n")

# How long the approval prompt may stand before the question is dropped.
# A little under model.serving.chat.APPROVAL_TIMEOUT (300s), which cancels
# this coroutine outright when it fires: expiring on our own terms first is
# what lets the person be told the question timed out, rather than being left
# with a prompt on screen that has quietly stopped meaning anything.
APPROVAL_TIMEOUT = 285.0


@dataclass
class Message:
    """Strongly typed message structure"""

    role: Literal["user", "assistant", "system", "tool_call", "tool_result"]
    content: str
    timestamp: str
    elapsed: str = ""
    name: str = ""


class _StampedConsole(Console):
    """A Console that remembers the instant of its last write.

    The resource ticker reads the stamp to stay off stdout for a beat
    after the UI has printed anything, so a usage repaint can never land
    in the middle of a streaming token or a tool-result line.  Subclass
    rather than wrap: every call site keeps its signature, and Rich's own
    internals (spinner, status) flow through the same hook.
    """

    def _write_buffer(self) -> None:
        ui = getattr(self, "_ui", None)
        if ui is not None:
            with ui._stdout_lock:
                ui._last_ui_write = time.monotonic()
                super()._write_buffer()
        else:
            super()._write_buffer()


class _CapturingConsole(_StampedConsole):
    """A Console that feeds everything it renders to the live-screen buffer.

    During a turn the resource ticker repaints the whole screen every couple
    of seconds.  To repaint it must know what is on it, and asking the
    terminal (DSR) means reading stdin, which blocks the turn.  So instead
    of asking, this console remembers: every render that passes through it
    is flattened to text and appended to a ring buffer of lines.  The
    buffer is the ticker's model of the screen -- an honest copy of what
    the turn printed, minus ANSI escapes, minus anything that scrolled off.

    Styling is intentionally dropped: escape codes in a re-printed tail can
    arrive split across repaints and leave the row half-styled, and the
    transcript's job during a turn is to be readable, not pretty.  The
    styled panels return at the next prompt redraw as they always have.
    """

    def _write_buffer(self) -> None:
        ui = getattr(self, "_ui", None)
        if ui is not None and ui._screen_capture_on:
            text = self._render_buffer(self._buffer[:])
            ui._screen_note(text)
        super()._write_buffer()


class ChatUI:
    """Terminal front end; one of the ChatUIProtocol implementations chat()
    reports through (see onit/contract/protocol.py)."""

    def __init__(
        self,
        theme: str = "white",
        agent_cursor: str = "OnIt",
        max_messages: int = 100,
        display_messages: int = 15,
        max_history: int = 100,
        max_logs: int = 100,
        display_logs: int = 10,
        show_logs: bool = False,
        show_intermediate: bool = False,
        banner_title: str = "OnIt Chat Interface",
    ) -> None:
        """
        Initialize ChatUI with bounded memory and configuration options.

        Args:
            theme: Color theme ("white" or "dark"/"black")
            agent_cursor: Name of the AI agent
            max_messages: Maximum number of messages to keep in memory (default: 100)
            display_messages: Number of recent messages to display (default: 15)
            max_history: Maximum number of input history items to keep (default: 100)
            max_logs: Maximum number of execution logs to keep in memory (default: 100)
            display_logs: Number of recent logs to display (default: 10)
            show_logs: Whether to show the execution logs panel (default: False)
            show_intermediate: Show every intermediate AI turn in full instead of
                folding narration into one-line step markers (default: False)
            banner_title: Title text shown in the startup banner (default: "OnIt Chat Interface")
        """
        self.banner_title = banner_title
        # Use deque for bounded memory - automatically removes old messages
        self.messages = deque(maxlen=max_messages)
        self.display_messages = display_messages
        self.agent_cursor = agent_cursor
        # Research-loop mode (docs/research-loop/RESEARCH_LOOP_PLAN.md, Loop E): set by the
        # shell when \research mode on lands.  While it is set, the prompt
        # carries the mode prefix and the goal, so the next line is never
        # typed into the wrong kind of session.
        self.research_mode = None  # onit.ui.research_mode.ResearchMode | None
        # Corrections from a fact-check that finished after its answer did.
        # Held rather than printed: see verification_correction().
        self.pending_corrections: list[str] = []
        # Input history for arrow key navigation (like bash)
        self.input_history: deque[str] = deque(maxlen=max_history)
        self.history_index = -1  # -1 means not browsing history
        # Execution logs for debugging
        self.execution_logs: deque[dict] = deque(maxlen=max_logs)
        self.display_logs = display_logs
        self.show_logs = show_logs
        self.show_intermediate = show_intermediate
        self.set_theme(theme)
        self.console = _CapturingConsole(theme=self.theme)
        self.console._ui = self  # ticker reads the last-write stamp off this
        self.status = Status(
            f"[{self.theme.styles.get('prompt', 'bold dark_blue')}] 💡 {agent_cursor}...[/]",
            spinner="dots",
            console=self.console,
        )
        self._spinner_messages = [
            "On it...",
            "Analyzing your request...",
            "Thinking...",
            "Planning...",
            "Reasoning...",
            "Searching for answers...",
            "Connecting the dots...",
            "Analyzing the details...",
            "Crunching the numbers...",
            "Almost there...",
            "Piecing it together...",
            "Diving deeper...",
            "Finalizing...",
        ]
        self._spinner_step = 0
        self._spinner_timer: Optional[threading.Timer] = None
        self._spinner_stop_event: Optional[threading.Event] = None
        self._thinking_stop_event: Optional[threading.Event] = None
        self._thinking_thread: Optional[threading.Thread] = None
        self.model_name = ""  # auto-detected model name, set by chat()
        self.provider_name = ""  # short endpoint label for the stats footer
        # The session this UI is reporting into: its name, or its short id when
        # it has none.  Set by OnIt once the session exists, because the footer
        # has to say *which* conversation the numbers belong to -- a bare
        # `onit` resumes the last one, so "which" is a question the line was
        # not answering.  Empty until then, and then the line omits the field.
        self.session_name = ""
        self.data_path = ""  # set when code files are saved to a data directory
        # Live CPU/GPU sampler: one daemon thread, snapshot read per render.
        # Started only when the footer actually renders (lazy), so a ChatUI
        # used for pure formatting does not spawn a thread.
        self._resource_monitor = None
        # Live resource ticker: a daemon thread that repaints the usage line
        # on the terminal's bottom row every couple of seconds *while a turn
        # runs*, so monitoring does not wait for the turn to end.  A scroll
        # region (DECSTBM) keeps the bottom row outside the scrolling area,
        # which is what lets it write there without disturbing streamed
        # output above.  Started at turn_start, stopped before the prompt
        # redraws; a non-tty stdout never starts it.
        self._resource_ticker_thread: "threading.Thread | None" = None
        self._resource_ticker_stop: "threading.Event | None" = None
        self._resource_ticker_lock = threading.Lock()
        self._resource_region_h = 0  # terminal height the scroll region was set for
        self._painted_lines: list[str] = []  # rows the ticker painted last tick
        self._park_row = 1  # row the ticker last parked the turn's cursor on
        self._screen_new_rows = 0  # rows the turn emitted since the last tick
        # The live screen: the turn's printed output, kept as plain lines so
        # the ticker can repaint the whole screen instead of one bottom row.
        # Captured at the single choke point every Console write flows
        # through (_CapturingConsole._write_buffer); raw writes reach it
        # through _screen_note directly.
        self._screen_capture_on = False  # on only while the ticker paints
        self._screen_lines: deque[str] = deque(maxlen=200)
        self._screen_partial = ""  # chars printed after the last newline
        # Monotonic instant of the last write the UI made to the console.
        # The ticker stays quiet for a beat after any UI output, so it can
        # never interleave with a streaming token or a tool-result line.
        self._last_ui_write = 0.0
        # Serializes raw stdout writes between the ticker and the turn's own
        # output (streaming tokens, cursor blinks, the thinking spinner), so
        # an escape sequence injected mid-write can never garble a line.
        self._stdout_lock = threading.Lock()
        self._context_pct: float = 0.0  # context window usage 0-100, updated after each LLM call
        self._context_max_tokens: int = 0  # max context window size in tokens
        self._max_output_tokens: int = 0  # max tokens one response may produce
        self._stream_header_printed = False  # lazy: header deferred until first visible token
        self._stream_pending = ""  # buffer tokens until first non-whitespace
        self._stream_think_started = False  # True while a think block is open
        self._tag_buf = ""  # buffer for partial tag detection across tokens
        self._trail_buf = ""  # buffer whitespace-only tokens to suppress trailing blank lines
        self._stream_cursor_shown = False  # blinking block cursor during streaming
        self._block_newlines = 0  # newlines emitted this streamed block = its height-1
        self._fold_pending = False  # this turn was folded; stream_end() must not persist it
        self._link_buf = ""  # buffer for detecting markdown links during streaming
        self._url_buf = ""  # URL chars swallowed in state 3, kept to restore a non-link
        self._link_state = 0  # 0=normal, 1=in label [..., 2=after ](, eating URL
        self._metrics: dict = {}  # live TurnMetrics sink; the source of tok/s
        # The last run's stats line, kept so it survives the console.clear()
        # that the prompt loop issues before every redraw.  Printed at the end
        # of a streamed turn it is transient by nature; the panel redraw is
        # the durable place, and without this the numbers were gone the moment
        # the user pressed Enter for the next task.
        self._last_run_stats: str = ""
        # What that line was built from, kept so it can be rebuilt against the
        # session as it stands when the panel is next drawn: the name arrives
        # with the first message, and the model can be changed mid-session.
        self._last_run_metrics: dict | None = None
        self._last_run_elapsed: float = 0.0
        self._last_run_token_rate: bool = True
        self._stream_start_time = 0.0  # monotonic time when streaming started
        # Monotonic time the current turn was submitted.  The web UI times a
        # turn from the request, not from the first token, so tool calls and
        # thinking are inside the number it prints; this is that same clock.
        self._turn_start_time = 0.0
        self.initialize()

    def set_theme(self, theme: str) -> None:
        """Set theme for the agent UI"""

        if "black" in theme or "dark" in theme:
            self.theme = Theme(
                {
                    "info": "bold dark_cyan",
                    "warning": "bold yellow",
                    "error": "bold red",
                    "prompt": "bold white",
                    "timestamp": "white",
                }
            )
        else:
            self.theme = Theme(
                {
                    "info": "bold dark_cyan",
                    "warning": "bold dark_green",
                    "error": "dark_orange3",
                    "prompt": "bold dark_blue",
                    "timestamp": "cyan",
                }
            )

    def format_timestamp(self):
        return datetime.now().strftime("%I:%M %p %d %b")

    def add_message(
        self, role: Literal["user", "assistant", "system"], response: str, elapsed: str = ""
    ) -> None:
        """
        Add a message to the chat history.

        Args:
            role: The role of the message sender
            response: The message content (parameter name matches chat.py usage)
            elapsed: Optional elapsed time string
        """
        try:
            msg = Message(
                role=role, content=response, timestamp=self.format_timestamp(), elapsed=elapsed
            )
            self.messages.append(msg)
        except Exception as e:
            # Fallback: still add message even if there's an error
            # This ensures messages are never lost due to type issues
            self.messages.append(
                {
                    "role": role,
                    "content": response,
                    "time": self.format_timestamp(),
                    "elapsed": elapsed,
                }
            )

    def update_last_message(self, additional_content: str) -> None:
        """
        Update the last message by appending content (useful for streaming responses).

        Args:
            additional_content: Content to append to the last message
        """
        if self.messages:
            last_msg = self.messages[-1]
            if isinstance(last_msg, Message):
                # Create new Message with updated content (dataclasses are immutable by default)
                self.messages[-1] = Message(
                    role=last_msg.role,
                    content=last_msg.content + additional_content,
                    timestamp=last_msg.timestamp,
                    elapsed=last_msg.elapsed,
                )
            else:
                # Legacy dict support
                last_msg["content"] += additional_content

    def clear_messages(self, keep_last: int = 0) -> None:
        """
        Clear messages, optionally keeping the last N messages.

        Args:
            keep_last: Number of recent messages to keep (default: 0 clears all)
        """
        if keep_last > 0:
            messages_to_keep = list(self.messages)[-keep_last:]
            self.messages.clear()
            self.messages.extend(messages_to_keep)
        else:
            self.messages.clear()

    def add_tool_call(self, name: str, arguments: dict) -> None:
        """Add a tool invocation message inline in the chat history."""
        if not self.show_logs:
            return
        self.messages.append(
            Message(
                role="tool_call",
                content=json.dumps(arguments),
                timestamp=self.format_timestamp(),
                name=name,
            )
        )

    def add_tool_result(self, name: str, result: str, truncate: int = 300) -> None:
        """Add a tool result message inline in the chat history."""
        if not self.show_logs:
            return
        display = result if len(result) <= truncate else result[:truncate] + "…"
        self.messages.append(
            Message(
                role="tool_result",
                content=display,
                timestamp=self.format_timestamp(),
                name=name,
            )
        )

    def add_log(
        self, message: str, level: Literal["info", "warning", "error", "debug"] = "info"
    ) -> None:
        """
        Add a log entry to the execution logs.

        Args:
            message: The log message
            level: Log level - "info", "warning", "error", or "debug"
        """
        log_entry = {"message": message, "level": level, "timestamp": self.format_timestamp()}
        self.execution_logs.append(log_entry)

    def clear_logs(self, keep_last: int = 0) -> None:
        """
        Clear execution logs, optionally keeping the last N entries.

        Args:
            keep_last: Number of recent logs to keep (default: 0 clears all)
        """
        if keep_last > 0:
            logs_to_keep = list(self.execution_logs)[-keep_last:]
            self.execution_logs.clear()
            self.execution_logs.extend(logs_to_keep)
        else:
            self.execution_logs.clear()

    def render_logs_panel(self) -> Panel:
        """
        Render the execution logs panel.

        Returns:
            Panel: A Rich Panel containing the execution logs
        """
        if not self.execution_logs:
            content = Text("No execution logs yet.", style="dim")
        else:
            content = Text()
            display_logs = list(self.execution_logs)[-self.display_logs :]

            level_styles = {
                "info": "cyan",
                "warning": "yellow",
                "error": "red",
                "debug": "dim white",
            }
            level_icons = {"info": "ℹ️ ", "warning": "⚠️ ", "error": "❌", "debug": "🔍"}

            for log in display_logs:
                level = log.get("level", "info")
                style = level_styles.get(level, "white")
                icon = level_icons.get(level, "•")
                timestamp = log.get("timestamp", "")
                message = log.get("message", "")

                content.append(f"{icon} ", style=style)
                content.append(f"[{timestamp}] ", style="dim")
                content.append(f"{message}\n", style=style)

        return Panel(
            content,
            title="[bold white]🔧 Execution Logs[/]",
            title_align="left",
            border_style="yellow",
            box=ROUNDED,
            padding=(0, 1),
            subtitle=f"Showing last {min(len(self.execution_logs), self.display_logs)} of {len(self.execution_logs)} logs"
            if self.execution_logs
            else None,
            subtitle_align="right",
        )

    def render_messages(self) -> Group:
        """
        Render all messages with error handling.

        Returns:
            Group: A Rich Group containing the rendered messages between horizontal rules
        """
        try:
            if not self.messages:
                return self._render_welcome_panel()

            content = Text()
            # Show last N messages (configurable)
            display_msgs = list(self.messages)[-self.display_messages :]

            for msg in display_msgs:
                # Handle both Message dataclass and dict (for backward compatibility)
                role = msg.role if isinstance(msg, Message) else msg["role"]
                msg_content = msg.content if isinstance(msg, Message) else msg["content"]
                msg_time = msg.timestamp if isinstance(msg, Message) else msg["time"]
                msg_elapsed = msg.elapsed if isinstance(msg, Message) else msg.get("elapsed", "")

                msg_name = msg.name if isinstance(msg, Message) else msg.get("name", "")

                if role == "user":
                    self._render_user_message(content, msg_content, msg_time)
                elif role == "tool_call":
                    if self.show_logs:
                        self._render_tool_call_message(content, msg_name, msg_content, msg_time)
                elif role == "tool_result":
                    if self.show_logs:
                        self._render_tool_result_message(content, msg_name, msg_content, msg_time)
                elif role == "system":
                    self._render_system_message(content, msg_content, msg_time)
                else:
                    self._render_assistant_message(content, msg_content, msg_time, msg_elapsed)

            if self.data_path:
                subtitle = f"📁 {self.data_path}"
                subtitle_align = "left"
            else:
                subtitle = f"Showing last {len(display_msgs)} of {len(self.messages)} messages"
                subtitle_align = "right"

            header = Rule("[bold white]💬 Chat History[/]", characters="━", style="blue")
            footer = self._render_footer_rule(subtitle, subtitle_align)
            return Group(header, Text(""), content, footer, *self._stats_group())

        except Exception as e:
            # Fallback rendering on error - ensures UI doesn't crash
            return Group(
                Rule("[bold red]⚠️  Rendering Error[/]", characters="━", style="red"),
                Text(f"Error rendering messages: {e}", style="error"),
            )

    def _render_footer_rule(self, subtitle: str = "", align: str = "left"):
        """Footer rule with the OnIt version pinned to the right end of the same line."""
        if not ONIT_VERSION:
            return Rule(subtitle, characters="━", style="blue", align=align)

        grid = Table.grid(expand=True)
        grid.add_column(ratio=1)
        grid.add_column(justify="right", no_wrap=True)
        # a right-aligned subtitle ends flush against our cell, so keep them apart
        lead = " ━━ " if align == "right" else "━━ "
        grid.add_row(
            Rule(subtitle, characters="━", style="blue", align=align),
            Text(f"{lead}OnIt v{ONIT_VERSION} ━━", style="blue"),
        )
        return grid

    def _stats_group(self) -> list:
        """The remembered stats line as its own full-width row under the rule.

        Deliberately not folded into the rule's subtitle.  A Rule is asked to
        fill whatever width is left after the version cell and ellipsizes
        anything longer: measured at 100 columns the subtitle kept the
        endpoint and dropped the token counts, and an 80-column terminal would
        have lost the model as well.  A plain Text row wraps instead of
        vanishing, so the numbers stay readable at any width.

        Before the first run has recorded anything -- and again for the span of
        every later turn, which clears the numbers so they cannot be quoted
        against the wrong answer -- the row is rebuilt from the fields that are
        still true: which session this is, which model and endpoint it is
        pointed at, where it writes, which build.  Those do not change because
        a turn is in flight, and naming the session is the whole reason the
        row exists: a bare ``onit`` resumes the last one, so the person needs
        to be able to see which one they are typing into.
        """
        stats = self._stats_line()
        if not stats:
            if not (self.session_name or self.model_name or self.provider_name):
                return []
            from onit.model.serving.chat import format_token_footer

            stats = format_token_footer(
                {},
                session=self.session_name,
                model=self.model_name,
                provider=self.provider_name,
                data_path=self.data_path,
                version=ONIT_VERSION,
            )
        if not stats:
            return []

        # Live resource line rides under the same rule, refreshed at every
        # render so each agent response carries the newest CPU/GPU reading.
        res = self._resource_line(max_width=self.console.size.width - 4)
        if res:
            stats = f"{stats} · {res}"
        # Live fan-out, when the run has work delegated right now: the same
        # footer that says how fast the run is going says what it is waiting
        # on.  Gone the moment the last subagent returns.
        if tail := self._subagent_tail():
            stats = f"{stats} · {tail}"
        return [Text(stats, style="dim")]

    def _subagent_tail(self) -> str:
        """The live fan-out fragment, '' when nothing is delegated right now.

        One helper for both footers that show it — the end-of-run stats line
        and the resource ticker's bottom row — so they can never disagree.
        """
        running = getattr(self, "_subagent_running", 0)
        if running <= 0:
            return ""
        completed = getattr(self, "_subagent_completed", 0)
        plural = "" if running == 1 else "s"
        tail = f"{running} subagent{plural} running"
        if completed:
            tail += f", {completed} done"
        return tail

    def _resource_line(self, max_width: "int | None" = None) -> str:
        """Latest CPU/GPU usage as a footer segment, '' when nothing to show.

        The monitor starts on first use and runs for the life of the UI: a
        sampler thread at a 2s cadence is cheaper than probing per render,
        and the UI renders far more often than the machine changes its mind.

        ``max_width`` bounds the line: with many GPUs the formatter drops
        whole segments (lowest value first) instead of overflowing the one
        pinned footer row and wrapping back onto itself.
        """
        if self._resource_monitor is None:
            try:
                from onit.lib.resource_monitor import ResourceMonitor

                self._resource_monitor = ResourceMonitor().start()
            except Exception:
                self._resource_monitor = False  # sentinel: do not retry every render
                return ""
        if self._resource_monitor is False:
            return ""
        from onit.lib.resource_monitor import format_resource_line

        return format_resource_line(self._resource_monitor.snapshot(), max_width)

    def _render_welcome_panel(self) -> Group:
        """Render welcome message when no messages exist."""
        welcome = Text()
        welcome.append("🤖 ", style="bold")
        welcome.append("Welcome! ", style=self.theme.styles.get("assistant", "bold magenta"))
        welcome.append(
            "Type a message below to start chatting.\n\n",
            style=self.theme.styles.get("assistant", "bold magenta"),
        )
        welcome.append("Commands: ", style=self.theme.styles.get("user", "bold cyan"))
        welcome.append(
            "\\help for the list, \\bye or 'Ctl+c' to close",
            style=self.theme.styles.get("user", "bold cyan"),
        )

        header = Rule("[bold white]💬 Chat History[/]", characters="━", style="blue")
        footer = self._render_footer_rule(f"📁 {self.data_path}" if self.data_path else "")
        # The same stats row the answered panel carries.  A resumed session
        # opens on this panel -- no messages yet, so nothing has been recorded
        # -- and the session it resumed is the one thing the person needs to
        # confirm before typing into it.
        return Group(
            header,
            Text(""),
            welcome,
            Text(""),
            footer,
            *self._stats_group(),
        )

    def _render_tool_call_message(
        self, content: Text, name: str, args_str: str, msg_time: str
    ) -> None:
        content.append(f"┌─ ⚙️  {name} ", style="bold dark_orange3")
        content.append(f"[{msg_time}]", style=self.theme.styles.get("timestamp", "cyan"))
        if self._context_pct > 0:
            content.append(f"  {self._fmt_ctx_label()}", style="bright_cyan")
        content.append("\n", style="default")
        content.append(f"{args_str}\n", style="bright_white")
        content.append("└" + "─" * 40 + "\n", style="dark_orange3")

    def _render_tool_result_message(
        self, content: Text, name: str, result_str: str, msg_time: str
    ) -> None:
        content.append(f"┌─ ↩  {name} ", style="bold green")
        content.append(f"[{msg_time}]\n", style=self.theme.styles.get("timestamp", "cyan"))
        content.append(f"{result_str}\n", style="bright_white")
        content.append("└" + "─" * 40 + "\n", style="green")

    def _render_user_message(self, content: Text, msg_content: str, msg_time: str) -> None:
        """
        Render a user message to the content Text object.

        Args:
            content: The Rich Text object to append to
            msg_content: The message content
            msg_time: The message timestamp
        """
        content.append(f"┌─ 👤 You ", style=self.theme.styles.get("user", "bold cyan"))
        content.append(f"[{msg_time}]\n", style=self.theme.styles.get("timestamp", "cyan"))
        content.append(f"{msg_content}\n", style="white")
        content.append("└" + "─" * 40 + "\n", style=self.theme.styles.get("user", "cyan"))

    @staticmethod
    def _strip_markdown_links(text: str) -> str:
        """Replace markdown links with just their display text.

        Handles regular URLs and data-URIs so the terminal doesn't show
        huge base64 blobs.  ``[label](url)`` → ``label``
        """
        return re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)

    @staticmethod
    def _url_looks_like_url(url: str) -> bool:
        """Decide whether the text buffered after ``](`` is a real link target.

        Real URLs start with a scheme (``https://``, ``file://`` …) or are
        relative paths / fragments.  Anything else — code arguments like
        ``args``, ``t + 1``, ``"key"`` — is code the filter must not eat.
        """
        if not url:
            return False
        u = url.strip()
        if "://" in u:  # https://, http://, file://, data:, mailto: …
            return True
        if u.startswith("#"):  # same-page fragment
            return True
        # Relative path or bare domain: must not contain spaces or code
        # operators, and must not be a lone identifier.
        if re.search(r'[\s(){}<>"\']', u):
            return False
        if re.match(r"^[\w.-]+\.[a-zA-Z]{2,}(/\S*)?$", u):
            return True
        if u.startswith(("/", "./", "../")):
            return True
        return False

    def _render_assistant_message(
        self, content: Text, msg_content: str, msg_time: str, msg_elapsed: str
    ) -> None:
        """
        Render an assistant message to the content Text object.

        Args:
            content: The Rich Text object to append to
            msg_content: The message content
            msg_time: The message timestamp
            msg_elapsed: The elapsed time string (optional)
        """
        _ai_label = f"┌─ 🤖 AI ({self.model_name}) " if self.model_name else "┌─ 🤖 AI "
        content.append(_ai_label, style=self.theme.styles.get("assistant", "bold magenta"))
        content.append(f"[{msg_time}]", style=self.theme.styles.get("timestamp", "dim magenta"))
        if msg_elapsed:
            content.append(
                f" - {msg_elapsed}", style=self.theme.styles.get("warning", "dim magenta")
            )
        content.append("\n", style=self.theme.styles.get("warning", "dim magenta"))
        msg_content = self._strip_markdown_links(msg_content)
        content.append(f"{msg_content}\n", style="bright_white")
        content.append("└" + "─" * 40 + "\n", style=self.theme.styles.get("assistant", "magenta"))

    def _render_system_message(self, content: Text, msg_content: str, msg_time: str) -> None:
        """Render a notice the session made itself: a backslash command's
        answer, a retry, a stopped task.

        Separate from _render_assistant_message because that one labels every
        block with the model's name, and none of this came from the model —
        a \\setup listing under an "AI (Qwen3-30B)" header reads as something
        the model was asked and answered.
        """
        content.append("┌─ ⌨️  OnIt ", style=self.theme.styles.get("info", "bold dark_cyan"))
        content.append(f"[{msg_time}]", style=self.theme.styles.get("timestamp", "cyan"))
        content.append("\n", style="default")
        content.append(f"{msg_content}\n", style="bright_white")
        content.append("└" + "─" * 40 + "\n", style=self.theme.styles.get("info", "dark_cyan"))

    def render_thinking_panel(self) -> Panel:
        """Render thinking indicator in input panel"""
        thinking = Text()
        thinking.append("🤖 ", style="bold")
        thinking.append("Assistant is thinking", style="bright_white")
        thinking.append("...", style="bright_white blink")

        return Panel(
            thinking,
            title="[bold white]⌨️  Please Wait[/]",
            title_align="left",
            border_style="magenta",
            box=HEAVY,
            padding=(0, 2),
            height=3,
        )

    def start_status(self) -> None:
        """Start the status spinner with rotating messages."""
        self._spinner_step = 0
        self._spinner_stop_event = threading.Event()
        self._update_spinner_text()
        self.status.start()
        self._schedule_spinner_rotation()

    def _update_spinner_text(self) -> None:
        """Update the spinner text to the current message."""
        msg = self._spinner_messages[self._spinner_step % len(self._spinner_messages)]
        style = self.theme.styles.get("prompt", "bold dark_blue")
        self.status.update(f"[{style}] 💡 {msg}[/]")

    def _schedule_spinner_rotation(self) -> None:
        """Schedule the next spinner message rotation."""
        if self._spinner_stop_event and self._spinner_stop_event.is_set():
            return
        self._spinner_timer = threading.Timer(3.0, self._rotate_spinner)
        self._spinner_timer.daemon = True
        self._spinner_timer.start()

    def _rotate_spinner(self) -> None:
        """Advance to the next spinner message and schedule the next rotation."""
        if self._spinner_stop_event and self._spinner_stop_event.is_set():
            return
        self._spinner_step += 1
        self._update_spinner_text()
        self._schedule_spinner_rotation()

    def stop_status(self) -> None:
        """
        Safely stop the status spinner and cancel message rotation.

        Handles cases where status might not be initialized or already stopped.
        """
        if self._spinner_stop_event:
            self._spinner_stop_event.set()
        try:
            if self._spinner_timer:
                self._spinner_timer.cancel()
                self._spinner_timer = None
        except Exception:
            pass
        try:
            if self.status and hasattr(self.status, "stop"):
                self.status.stop()
        except Exception:
            # Silently fail - status stopping is not critical
            pass

    def _start_thinking_spinner(self) -> None:
        """Start a background thread that shows an animated spinner with rotating messages."""
        # Stop any existing spinner to prevent zombie threads from accumulating
        self._stop_thinking_spinner()
        self._thinking_stop_event = threading.Event()

        _FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

        _stop_event = self._thinking_stop_event  # capture local ref; avoids NoneType if cleared

        def _animate() -> None:
            # Show blinking block cursor while thinking
            self._raw_write("\033[?25h\033[1 q")
            msg_idx = 0
            frame_idx = 0
            ticks = 0
            while True:
                frame = _FRAMES[frame_idx % len(_FRAMES)]
                msg = self._spinner_messages[msg_idx % len(self._spinner_messages)]
                line = f"\r\033[1;96m{frame} {msg}\033[0m\033[K"
                self._raw_write(line)
                frame_idx += 1
                ticks += 1
                # Rotate message every ~30 frames (~2.4s at 80ms/frame)
                if ticks % 30 == 0:
                    msg_idx += 1
                if _stop_event.wait(0.08):
                    break

        self._thinking_thread = threading.Thread(target=_animate, daemon=True)
        self._thinking_thread.start()

    def _stop_thinking_spinner(self) -> None:
        """Stop the rotating thinking display and clear the line."""
        stop_event = self._thinking_stop_event
        thread = self._thinking_thread
        if stop_event:
            stop_event.set()
        if thread:
            thread.join(timeout=1.0)
        self._thinking_stop_event = None
        self._thinking_thread = None
        # Erase the entire current line and restore blinking block cursor
        self._raw_write("\r\033[2K\033[?25h\033[1 q")

    def start_thinking(self) -> None:
        """Public API: start the animated thinking spinner."""
        self._start_thinking_spinner()

    def stop_thinking(self) -> None:
        """Public API: stop the animated thinking spinner."""
        self._stop_thinking_spinner()

    def _raw_write(self, s: str, capture: bool = True) -> None:
        """Write raw text to stdout under the ticker's lock and stamp it.

        Streaming tokens, the blinking cursor, and the spinner write to
        stdout directly; routing them through here means a bottom-row
        usage repaint can never interleave with a partial write, and the
        ticker's quiet period sees them just as it sees Console output.

        ``capture=False`` excludes the write from the live-screen buffer:
        the cursor's block character and erase sequence are terminal
        chrome, not transcript, and capturing them would leave a stray
        ``█`` glued to the streamed line's tail in every repaint.
        """
        with self._stdout_lock:
            self._last_ui_write = time.monotonic()
            if capture and self._screen_capture_on and s and "\b" not in s:
                self._screen_note(s)
            sys.stdout.write(s)
            sys.stdout.flush()

    # ── Live resource ticker ─────────────────────────────────────────────
    # The stats footer only re-renders when the panel redraws, which is to
    # say at the prompt: for the whole length of a turn -- thinking, tool
    # calls, a long stream -- the usage numbers sat frozen, and everything
    # printed between the top and that frozen footer just kept piling up.
    # The ticker fixes both: while the turn runs it updates the screen every
    # couple of seconds -- the turn's accumulated transcript on the rows
    # above, the usage line pinned to the bottom row, nothing stale in
    # between.  What makes that possible without asking the terminal
    # anything (a cursor-position round-trip would block the turn
    # reading stdin) is the capture buffer: every line the turn prints
    # flows through _CapturingConsole or _raw_write into _screen_lines.  A
    # tick repaints the transcript tail once (first tick of the turn or a
    # resize) and after that only rewrites the bottom usage row in place --
    # new turn output arrives by normal scrolling, so nothing is cleared
    # and nothing flashes.  A
    # DECSTBM scroll region keeps the bottom row outside the scroll area so
    # a repaint can never push the usage line off, and _stdout_lock
    # serializes each repaint against the turn's own writes.
    # Non-tty stdout never starts the ticker; the per-response footer
    # fallback still applies there.

    _TICKER_INTERVAL_S = 2.0

    def _resource_ticker_start(self) -> None:
        """Begin repainting the usage line every few seconds, turn-long.

        Idempotent.  A terminal that cannot take a scroll region (pipe,
        IDE captured output, CI) never starts the thread: the footer
        falls back to updating at each response as before.
        """
        with self._resource_ticker_lock:
            if self._resource_ticker_thread and self._resource_ticker_thread.is_alive():
                return
            if not self._resource_ticker_supported():
                return
            if self._resource_monitor is None:
                try:
                    from onit.lib.resource_monitor import ResourceMonitor

                    self._resource_monitor = ResourceMonitor().start()
                except Exception:
                    self._resource_monitor = False
            if not self._resource_monitor or self._resource_monitor is False:
                return
            self._resource_region_h = 0  # force a fresh region on first tick
            self._park_row = 1
            self._screen_new_rows = 0
            self._screen_capture_on = True  # transcript starts feeding the buffer
            self._screen_lines.clear()
            self._screen_partial = ""
            self._resource_ticker_stop = threading.Event()
            self._resource_ticker_thread = threading.Thread(
                target=self._resource_ticker_loop,
                name="onit-resource-ticker",
                daemon=True,
            )
            self._resource_ticker_thread.start()

    def _resource_ticker_stop_now(self) -> None:
        """Stop the ticker and restore a full-screen scroll region."""
        with self._resource_ticker_lock:
            thread, self._resource_ticker_thread = self._resource_ticker_thread, None
            stop = self._resource_ticker_stop
            self._resource_ticker_stop = None
        if stop:
            stop.set()
        if thread and thread.is_alive():
            thread.join(timeout=1.0)
        self._resource_ticker_clear()

    def _screen_note(self, text: str) -> None:
        """Feed printed text into the live-screen buffer, one call per write.

        Called from _CapturingConsole._write_buffer (every Console render)
        and from _raw_write (streamed tokens, spinner frames).  Escape
        sequences are stripped and carriage returns honored, so the
        thinking spinner's ``\\r<escape>frame`` rewrites replace the
        previous frame instead of accumulating; lines are split on
        newlines, complete ones append to the ring buffer, and a trailing
        fragment is parked in _screen_partial and prepended to the next
        write, which is what keeps a token-by-token stream one coherent
        line instead of one buffer line per token.
        """
        if not text:
            return
        text = _ANSI_RE.sub("", text)
        with self._resource_ticker_lock:
            text = self._screen_partial + text
            self._screen_partial = ""
            # A carriage return rewrites the current line in place: keep
            # only what follows the last one.
            head, sep, text = text.rpartition("\r")
            if sep and "\n" in head:
                self._screen_lines.extend(line for line in head.split("\n")[:-1] if line)
            elif sep:
                text = text or ""
                if not text:
                    return
            if text.endswith("\n"):
                lines = text.split("\n")[:-1]
            else:
                lines = text.split("\n")
                self._screen_partial = lines.pop()
            for line in lines:
                if line:
                    self._screen_lines.append(line)
                    # Counted for the ticker's cursor park: each completed
                    # line is one row the terminal scrolled down since the
                    # last tick.  (CR rewrites — spinner frames — never
                    # reach here as new lines, so they do not advance it.)
                    self._screen_new_rows += 1

    def _resource_ticker_supported(self) -> bool:
        """True only when stdout is a real terminal we can set a region on."""
        try:
            return sys.stdout.isatty() and sys.stdout.fileno() >= 0
        except (ValueError, AttributeError, OSError):
            return False

    def _resource_ticker_loop(self) -> None:
        stop = self._resource_ticker_stop
        consecutive_failures = 0
        while stop and not stop.wait(self._TICKER_INTERVAL_S):
            try:
                self._resource_ticker_tick()
                consecutive_failures = 0
            except Exception:
                # A single tick may fail on a transient terminal hiccup --
                # Rich's size probe raises OSError (ENOTTY/EINVAL) whenever
                # stdout is momentarily not a tty, which happens on Linux
                # when the stream consumer swaps file descriptors under
                # load.  One failure must not kill the footer for the rest
                # of the turn; only a sustained failure does.  The
                # per-response footer fallback still applies if we give up.
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    break

    def _resource_ticker_tick(self) -> None:
        """Footer-only refresh: usage line on the bottom row, transcript untouched.

        Every UI write path -- Console output and raw token writes alike --
        serializes on ``_stdout_lock``, so the ticker's write is atomic with
        respect to all of them and cannot garble a line, however busy the
        turn is.

        The old tick cleared the screen and re-printed the whole transcript
        every two seconds, which made the terminal flash on every tick.  The
        transcript only changes when the turn prints something new -- and
        when it does, that output *is* the update, already in place.  So a
        tick now rewrites only the bottom usage row.  A full repaint runs
        just once per turn (the first tick, which clears any stray prompt
        output and pins the footer) or after a terminal resize.
        """
        # The size probe (Rich's TIOCGWINSZ ioctl on stdout) is the tick's
        # most likely raiser -- transient ENOTTY on Linux when stdout is
        # briefly not a tty.  Fall back to the last good geometry rather
        # than skipping the footer update entirely; a stale width is far
        # less noticeable than a frozen usage line.
        try:
            term_w, term_h = self.console.size
            self._last_good_size = (term_w, term_h)
        except Exception:
            term_w, term_h = getattr(self, "_last_good_size", None) or (80, 24)
        # The bottom row carries the live fan-out alongside the usage line,
        # so the user watches subagents start and finish without any other
        # output moving.
        line = self._resource_line(max_width=term_w)
        if tail := self._subagent_tail():
            line = f"{line} · {tail}" if line else tail
        if not line:
            return
        # Snapshot the transcript *outside* the lock: _screen_lines only
        # changes under the same lock, so a consistent view costs a copy.
        with self._resource_ticker_lock:
            body_lines = list(self._screen_lines)
            partial = self._screen_partial
        with self._stdout_lock:
            resized = self._resource_region_h != term_h
            if resized:
                # (Re)set the scroll region to rows 1..h-1, leaving the
                # bottom row outside it.  Set on first tick and again on
                # any terminal resize.
                sys.stdout.write(f"\x1b[1;{max(term_h - 1, 1)}r")
                self._resource_region_h = term_h
            if resized or not self._painted_lines:
                # First tick of the turn (or a resize): clear stray prompt
                # output and paint the transcript tail once, so the rows
                # above the footer hold the live transcript.
                sys.stdout.write("\x1b[H\x1b[2J")
                self._painted_lines = []
                # After painting the tail, the transcript ends at its last row.
                self._park_row = len(self._painted_lines) or 1
                body_rows = max(term_h - 1, 1)
                shown: list[str] = []
                if partial:
                    shown.append(partial)
                shown.extend(body_lines)
                width = max(term_w - 1, 10)
                wrapped: list[str] = []
                for text in shown:
                    while len(text) > width:
                        wrapped.append(text[:width])
                        text = text[width:]
                    wrapped.append(text)
                self._painted_lines = wrapped[-body_rows:]
                for text in self._painted_lines:
                    sys.stdout.write("\x1b[K" + text[:term_w] + "\n")
            # Every tick: refresh just the usage line, in place, one row.
            sys.stdout.write("\x1b[%d;1H" % term_h)
            sys.stdout.write("\x1b[2K")
            sys.stdout.write(line[:term_w])
            # Park the cursor where the turn's next write belongs.  The
            # transcript is not repainted per tick, but the turn's writes
            # since the last tick have scrolled the real terminal down:
            # parking at the first-tick snapshot's stale position would jump
            # the cursor back UP every two seconds, so agent-task updates
            # read as a redraw from the top instead of text scrolling down
            # above a fixed footer.  _screen_note counts the rows the turn
            # emitted since the previous tick (complete lines only -- a CR
            # rewrite like a spinner frame replaces, never advances); the
            # park position advances by that count, clamped to the region's
            # last row, where further writes keep scrolling naturally.
            park_row = min(self._park_row + self._screen_new_rows, max(term_h - 1, 1))
            self._park_row = park_row
            self._screen_new_rows = 0
            if partial:
                # The turn's last write has no trailing newline: the cursor
                # belongs mid-row, where the next token continues the line.
                col = min(len(partial) % max(term_w - 1, 10) + 1, term_w)
            else:
                col = 1
            sys.stdout.write(f"\x1b[{park_row};{col}H")
            sys.stdout.flush()

    def _resource_ticker_clear(self) -> None:
        """Erase the live screen and give the terminal back its full
        scroll region, so the prompt redraw owns every row again."""
        with self._resource_ticker_lock:
            self._screen_capture_on = False
            self._screen_lines.clear()
            self._screen_partial = ""
        with self._stdout_lock:
            sys.stdout.write("\x1b[H\x1b[2J")  # wipe the live screen
            sys.stdout.write("\x1b[r")  # restore full-screen scrolling
            sys.stdout.flush()
        self._resource_region_h = 0
        self._painted_lines = []  # the screen is wiped; nothing left painted
        self._park_row = 1
        self._screen_new_rows = 0

    # ── Context usage display ──────────────────────────────────────

    def _fmt_ctx_label(self) -> str:
        """Return a compact budget label like
        'ctx: 42%, max context toks: 262k, max output toks: 131k'.

        The percentage sits next to the context number it is a percentage of,
        so the two budgets read as what they are: how big the window is
        (``--max-context-tokens``) and how much of one reply fits inside it
        (``--max-tokens``).  Either number is omitted while it is unknown.
        """
        label = f"ctx: {self._context_pct:.0f}%"
        if self._context_max_tokens:
            label += f", max context toks: {self._context_max_tokens // 1000:,}k"
        if self._max_output_tokens:
            label += f", max output toks: {self._max_output_tokens // 1000:,}k"
        return label

    def set_context_usage(self, pct: float, max_tokens: int = 0) -> None:
        """Update the context window usage percentage (0–100) and max token count."""
        self._context_pct = pct
        if max_tokens:
            self._context_max_tokens = max_tokens

    def set_token_budgets(self, max_output_tokens: int = 0, max_context_tokens: int = 0) -> None:
        """Record the two token budgets the run was given.

        Called once the endpoint has been asked what its window is, which is
        the first moment either number is final; zero means "still unknown"
        and leaves the previous value alone.
        """
        if max_output_tokens:
            self._max_output_tokens = max_output_tokens
        if max_context_tokens:
            self._context_max_tokens = max_context_tokens

    def show_context_compaction(self, orig_msg_count: int, summary_chars: int) -> None:
        """Print an inline notification when the context window is compacted."""
        self.console.print(
            f"  ⚡ Context compacted  ({orig_msg_count} messages → {summary_chars:,} char summary)",
            style="bold yellow",
        )

    # StreamingAdapter-only hooks: the terminal renders tool batches and turn
    # phases directly, so there is nothing to pre-declare here.  They exist as
    # no-ops so every ChatUIProtocol implementation carries the full surface
    # and chat() can call without probing.
    def start_tool_batch(self, calls: list) -> None:
        """No-op; the terminal shows each tool call as it starts."""
        pass

    def end_tool_batch(self) -> None:
        """No-op; the terminal needs no batch boundary."""
        pass

    def set_turn_context(self, tools_run: int = 0) -> None:
        """No-op; the terminal labels phases from the stream itself."""
        pass

    def notice(
        self, message: str, level: Literal["info", "warning", "error", "debug"] = "info"
    ) -> None:
        """Print a run event the user has to see to read the answer correctly.

        The log panel these events also go to is off by default, so a reply cut
        off mid-sentence, or one stitched together from two generations, would
        otherwise arrive on screen with nothing to explain it.

        M31: research-loop progress arrives through here from a worker thread
        while the prompt editor owns the terminal.  A plain console.print
        started wherever the cursor happened to be -- mid-prompt, mid-line --
        and the editor's next redraw wrapped the stray text into the scattered
        layout a ``\\research start`` run showed.  Each notice now clears its
        own line first (cursor to column 0, erase), so the line lands
        flush-left no matter where the cursor was; the editor redraws the
        prompt on the next keystroke.  Info notices take the same color as the
        status line the task spinner uses (the theme's ``prompt`` style) --
        one accent for everything the loop says, instead of dim gray.
        """
        mark, style = {
            "warning": ("⚠ ", "bold yellow"),
            "error": ("✖ ", "bold red"),
        }.get(level, ("ℹ ", None))
        if style is None:
            style = self.theme.styles.get("prompt", "bold dark_blue")
        # No _stdout_lock here: console.print flows through _StampedConsole,
        # which takes that same non-reentrant lock itself -- holding it would
        # deadlock.  The cursor/erase write below is atomic enough on its own
        # (one flush) and only races with a repaint, never with itself.
        try:
            sys.stdout.write("\r\x1b[K")
            sys.stdout.flush()
        except Exception:
            pass
        # markup/highlight off: a research line carries brackets ([7]
        # citations) that Rich would otherwise eat or recolor.
        self.console.print(f"{mark}{message}", style=style, markup=False, highlight=False)

    # ── Approval prompt ────────────────────────────────────────────

    # What a typed answer means. Deliberately wide: someone reading a prompt
    # about a command they want to run types the word that comes to mind, and
    # the cost of not recognising it used to be a silent refusal that read as
    # the prompt being broken.
    #
    # "allow" is the ambiguous one — the screen offers it as the label for the
    # session-wide choice, but on its own it just means yes. It maps to the
    # narrower answer: being asked again next time is a small annoyance, while
    # a session-wide grant nobody meant to give is not.
    _APPROVAL_WORDS = {
        "1": "once",
        "y": "once",
        "yes": "once",
        "yeah": "once",
        "yep": "once",
        "o": "once",
        "once": "once",
        "ok": "once",
        "okay": "once",
        "run": "once",
        "allow": "once",
        "approve": "once",
        "go": "once",
        "2": "session",
        "a": "session",
        "all": "session",
        "always": "session",
        "s": "session",
        "session": "session",
        "chat": "session",
        "3": "deny",
        "n": "deny",
        "no": "deny",
        "nope": "deny",
        "deny": "deny",
        "refuse": "deny",
        "reject": "deny",
        "stop": "deny",
        "cancel": "deny",
        "q": "deny",
        "quit": "deny",
    }

    async def ask_approval(self, request: dict) -> str:
        """Ask the person at the terminal about a command policy will not run.

        Returns "once", "session" or "deny". Deny is what silence means — an
        empty line, an interrupt, a closed stdin — because the command not
        running is the safe outcome and the one you get by doing nothing. An
        answer that is merely unrecognised is *not* silence, though, and is
        asked again rather than treated as a no.

        The read runs in a worker thread so the agent's event loop keeps
        turning while the prompt is up: the stop key has to stay live, and a
        run that has been asked to stop should not be waiting on an answer to
        a question that no longer matters.
        """
        self.stop_status()
        self.stop_thinking()  # no spinner writing over the prompt

        command = str(request.get("command", "")).strip()
        reason = str(request.get("reason", "")).strip()
        subjects = [str(s) for s in (request.get("subjects") or [])]

        # markup=False on every line below, and it is not cosmetic: Rich reads
        # square brackets as style tags, so "[y]" was being parsed as a tag and
        # dropped — the key hints rendered as blank space. The command is worse
        # than cosmetic: `grep '[0-9]'` would print with the character class
        # eaten, which is a prompt showing something other than what would run.
        def _say(text: str, style: str) -> None:
            self.console.print(text, style=style, markup=False, highlight=False)

        self.console.print()
        _say(
            "  ⚠  OnIt wants to run a command that policy does not allow on its own", "bold yellow"
        )
        for line in command.splitlines() or [""]:
            _say(f"     {line}", "bold white")
        if reason:
            _say(f"     {reason}", "dim")
        # Named explicitly, because "session" grants more than the command on
        # screen and the difference should not be a surprise later.
        if subjects:
            _say(f"     Approving for this session also allows: {', '.join(subjects)}", "dim")
        _say("     1) run once    2) allow for this session    3) refuse  [default]", "dim")

        deadline = time.monotonic() + APPROVAL_TIMEOUT
        choice = None
        expired = False
        for attempt in range(3):
            prompt = (
                "  ➤ approve? [1/2/3] "
                if attempt == 0
                else "  ➤ please answer 1 (once), 2 (session) or 3 (refuse): "
            )
            answer = await self._read_approval_answer(prompt, deadline)
            if answer is None:  # nobody answered in time
                expired = True
                choice = "deny"
                break
            if answer == "\x00" or answer == "":
                choice = "deny"
                break
            choice = self._APPROVAL_WORDS.get(answer)
            if choice:
                break
        if choice is None:
            choice = "deny"

        if expired:
            _say(
                f"     ✖ no answer in {int(APPROVAL_TIMEOUT / 60)} minutes "
                "— refused; the command will not run",
                "dim",
            )
            _say(
                "     Ask again if you still want it — the approval it was waiting on has expired.",
                "dim",
            )
        else:
            _say(
                {
                    "once": "     ✓ approved — running once",
                    "session": "     ✓ approved for this session",
                    "deny": "     ✖ refused — the command will not run",
                }[choice],
                "dim",
            )
        self.console.print()
        return choice

    # ── Reading one typed answer ──────────────────────────────────
    #
    # Never input() on a pooled worker thread. A thread parked in a blocking
    # read cannot be cancelled, so when the prompt above it timed out that
    # thread stayed sitting on stdin — and then ate the keystrokes meant for
    # the next prompt. An answer given a little too late did not just miss its
    # window; it disappeared, and every line typed after it disappeared too,
    # which from the outside is a terminal that has locked up for good.
    #
    # Polling instead means every wait is at an await point: a timeout or a
    # cancelled run leaves nothing behind holding the terminal.

    async def _read_approval_answer(self, prompt: str, deadline: float) -> Optional[str]:
        """One typed answer, or None when ``deadline`` passed with none.

        Returns the answer lowercased and stripped, "" for a bare Enter, and
        "\x00" when stdin is gone — the caller reads all three as a refusal,
        but only silence is worth explaining on screen.
        """
        try:
            if not sys.stdin.isatty():
                # A pipe, a redirect, a test harness: nobody is being slow at
                # a terminal, and input() handles a decorated stdin that a raw
                # fd read would not.
                return await self._read_answer_piped(prompt, deadline)
            if sys.platform == "win32":
                return await self._read_answer_console(prompt, deadline)
            return await self._read_answer_tty(prompt, deadline)
        except (EOFError, KeyboardInterrupt):
            return "\x00"
        except Exception as e:
            self.add_log(f"approval prompt could not read stdin: {e}", "debug")
            return "\x00"

    async def _read_answer_tty(self, prompt: str, deadline: float) -> Optional[str]:
        """Poll a POSIX terminal for a line, giving up at ``deadline``.

        The terminal is in canonical mode here — the prompt runs between
        turns, not inside the raw-mode reader of ``get_user_input`` — so the
        line arrives assembled and echoed, and this only has to wait for it.
        """
        sys.stdout.write(prompt)
        sys.stdout.flush()
        fd = sys.stdin.fileno()
        typed = ""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                sys.stdout.write("\n")
                sys.stdout.flush()
                return None
            if not _select.select([fd], [], [], 0)[0]:
                await asyncio.sleep(min(0.05, remaining))
                continue
            chunk = os.read(fd, 1024)
            if not chunk:
                return "\x00"  # stdin closed under us
            typed += chunk.decode("utf-8", errors="replace")
            if "\n" in typed or "\r" in typed:
                return typed.splitlines()[0].strip().lower()

    async def _read_answer_console(self, prompt: str, deadline: float) -> Optional[str]:
        """The same poll on a Windows console, which has no selectable fd."""
        sys.stdout.write(prompt)
        sys.stdout.flush()
        typed: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                return None
            if not msvcrt.kbhit():  # type: ignore[name-defined]
                await asyncio.sleep(min(0.05, remaining))
                continue
            char = msvcrt.getwch()  # type: ignore[name-defined]
            if char in ("\r", "\n"):
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                return "".join(typed).strip().lower()
            if char in ("\x03", "\x04"):  # Ctrl+C, Ctrl+D
                return "\x00"
            if char in ("\x00", "\xe0"):  # arrow or function key
                msvcrt.getwch()  # type: ignore[name-defined]  drop the scan code
                continue
            if char in ("\b", "\x7f"):
                if typed:
                    typed.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            if char.isprintable():
                typed.append(char)
                sys.stdout.write(char)
                sys.stdout.flush()

    async def _read_answer_piped(self, prompt: str, deadline: float) -> Optional[str]:
        """Read from a non-terminal stdin, still without blocking the loop.

        Its own daemon thread rather than the default executor: a pipe that
        never sends a line would otherwise leave a non-daemon thread parked in
        input(), and the interpreter waits for those on the way out.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()

        def _read() -> None:
            try:
                answer = input(prompt).strip().lower()
            except (EOFError, KeyboardInterrupt):
                answer = "\x00"
            except Exception:
                answer = "\x00"
            try:
                loop.call_soon_threadsafe(lambda: future.done() or future.set_result(answer))
            except RuntimeError:
                pass  # the loop closed while we read; nobody is waiting

        threading.Thread(target=_read, name="onit-approval-read", daemon=True).start()
        try:
            return await asyncio.wait_for(future, timeout=max(0.0, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            return None

    def show_turn_limit(self, limit: int) -> None:
        """Print an inline warning when the chat loop stops at its turn ceiling.

        Printed rather than logged: the run is about to end mid-task, and the
        block that just streamed is a step, not an answer.  Without this the
        stop is indistinguishable on screen from a task that finished.
        """
        self.console.print(
            f"  ⚠  Stopped at the {limit}-step turn limit — the task did not finish",
            style="bold red",
        )
        self.console.print(
            "     Raise serving.max_chat_iterations, or break the task into smaller pieces.",
            style="dim",
        )

    # ── Fact-check display ─────────────────────────────────────────

    def verification_start(self) -> None:
        """The answer has streamed and is now being checked against its sources."""
        self.console.print("  🔎 Checking the facts…", style="bright_cyan")

    def verification_end(self, answer: str, note: str) -> None:
        """Report the outcome of the check, and correct the answer on screen.

        A terminal cannot unprint the draft, so the correction is printed
        under it and the stored message is swapped for the revised text —
        which keeps the chat panel, the session file, and the block the user
        scrolls back to from disagreeing about what the answer was.
        """
        if not note:
            self.console.print("  ✓ Facts check out", style="green")
            return
        self.console.print(f"  ↻ {note}", style="bold yellow")
        # Normalized the way stream_end normalizes what it stores, so the
        # replacement is byte-identical to what onit.py will compare the
        # returned answer against and the message is not appended twice.
        content = re.sub(r"</?(?:answer|think|stop)>", "", answer, flags=re.IGNORECASE).strip()
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].role == "assistant":
                self.messages[i] = Message(
                    role="assistant",
                    content=content,
                    timestamp=self.messages[i].timestamp,
                    elapsed=self.messages[i].elapsed,
                    name=self.messages[i].name,
                )
                break
        self._render_revised_answer(content)

    def verification_correction(self, answer: str, note: str) -> None:
        """A correction that arrived after the answer was already final.

        Not printed when it lands.  The user is at the prompt by then, quite
        possibly mid-word, and this loop reads keystrokes in raw mode — writing
        under the cursor would scramble the line they are typing.  So the
        corrected text replaces the stored message and the note is queued, and
        both appear at the top of the next turn, when ``get_user_input`` clears
        and redraws the panel from ``self.messages`` anyway.

        If the user never asks anything else, they never see it.  That is the
        right trade: they were done with the answer, and a terminal that
        interrupts a finished conversation to revise it is worse than one that
        stays quiet.
        """
        if not note:
            return
        content = re.sub(r"</?(?:answer|think|stop)>", "", answer, flags=re.IGNORECASE).strip()
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].role == "assistant":
                self.messages[i] = Message(
                    role="assistant",
                    content=content,
                    timestamp=self.messages[i].timestamp,
                    elapsed=self.messages[i].elapsed,
                    name=self.messages[i].name,
                )
                break
        self.pending_corrections.append(note)

    def flush_corrections(self) -> None:
        """Show what the background check found, at the top of the next turn."""
        for note in self.pending_corrections:
            self.console.print(
                f"  ↻ Correction to the previous answer: {note}", style="bold yellow"
            )
        self.pending_corrections.clear()

    def _render_revised_answer(self, answer: str) -> None:
        """Print the corrected answer in the same block style as a streamed one."""
        ts = self.format_timestamp()
        t = Text()
        style = self.theme.styles.get("assistant", "magenta")
        t.append(f"┌─ {self.agent_cursor} (revised) ", style=f"bold {style}")
        t.append(f"[{ts}]", style=self.theme.styles.get("timestamp", "cyan"))
        self.console.print(t)
        t = Text(self._strip_markdown_links(answer), style="bright_white")
        self.console.print(t)
        self.console.print("└" + "─" * 40, style=style)

    # ── Inline tool-call display (streaming mode) ──────────────────

    def show_tool_start(self, name: str, arguments: dict) -> None:
        """Print a bordered tool-call block inline (mirrors chat history style)."""
        if not self.show_logs:
            return
        self._erase_stream_cursor()  # pause blinking cursor during tool execution
        ts = self.format_timestamp()
        args_str = json.dumps(arguments, ensure_ascii=False)
        t = Text()
        ctx_suffix = f"  {self._fmt_ctx_label()}" if self._context_pct > 0 else ""
        t.append(f"┌─ ⚙️  {name} ", style="bold dark_orange3")
        t.append(f"[{ts}]", style=self.theme.styles.get("timestamp", "cyan"))
        if ctx_suffix:
            t.append(ctx_suffix, style="bright_cyan")
        t.append("\n", style="default")
        t.append(f"{args_str}\n", style="bright_white")
        t.append("└" + "─" * 40, style="dark_orange3")
        self.console.print(t)

    def start_tool_spinner(self, name: str, arguments: dict) -> None:
        pass  # Bordered output provides visual feedback; spinner not needed here

    def stop_tool_spinner(self) -> None:
        pass

    def tool_log(self, name: str, data: str, level: str = "info") -> None:
        """Display real-time log messages from MCP tools (e.g. sandbox output)."""
        if not self.show_logs:
            return
        style = (
            "bright_yellow"
            if level == "warning"
            else "bright_red"
            if level == "error"
            else "bright_cyan"
        )
        self.console.print(f"  [{name}] {data}", style=style, markup=False, highlight=False)

    def tool_progress(self, name: str, elapsed_seconds: int) -> None:
        """No-op for text UI; spinner already indicates progress."""
        pass

    def show_tool_done(self, name: str, result: str, success: bool = True) -> None:
        """Print a bordered tool-result block inline (mirrors chat history style)."""
        if not self.show_logs:
            return
        ts = self.format_timestamp()
        display = result if len(result) <= 300 else result[:300] + "…"
        border_style = "bold green" if success else "bold red"
        t = Text()
        t.append(f"┌─ ↩  {name} ", style=border_style)
        t.append(f"[{ts}]\n", style=self.theme.styles.get("timestamp", "cyan"))
        t.append(f"{display}\n", style="bright_white")
        t.append("└" + "─" * 40, style="green" if success else "red")
        self.console.print(t)

    # ── Blinking cursor helpers ────────────────────────────────────

    def _show_stream_cursor(self) -> None:
        """Hide terminal cursor and show a blinking white block."""
        if not self._stream_cursor_shown:
            # capture=False: the block is cursor chrome.  Captured, it would
            # sit parked in the screen buffer's partial line after the
            # terminal erases it, and the footer rule below would then be
            # prepended onto it -- "…text█└────" in every repaint.
            self._raw_write(
                "\033[?25l\033[5m\u2588\033[0m", capture=False
            )  # hide cursor, blink block
            self._stream_cursor_shown = True

    def _erase_stream_cursor(self) -> None:
        """Remove the blinking block and restore the terminal cursor."""
        if self._stream_cursor_shown:
            self._raw_write("\b \b\033[?25h")
            self._stream_cursor_shown = False

    # ── Intermediate-turn fold ───────────────────────────────────────────

    # A streamed block is retracted only when it is short enough to do so
    # safely: cursor movement is relative (ESC[<n>F), so a block taller than
    # the screen, or one that scrolled, cannot be reliably erased.  Taller
    # blocks are kept on screen but still unpersisted and marked superseded.
    _FOLD_MAX_ROWS = 20

    def _erase_streamed_block(self, lines_up: int) -> None:
        """Retract the streamed block using relative cursor movement only.

        Moves up ``lines_up`` lines to column 1 and clears to end of screen.
        No cursor-position query (DSR 6) is involved: the earlier design
        queried the terminal and read the reply from stdin, which blocked the
        stream loop and echoed control bytes back to the screen (the slow,
        beeping rendering this fold shipped with).  The line count comes from
        _emit's newline tally instead -- pure software, zero round-trips.
        """
        self._raw_write(f"\033[{lines_up}F\033[J")  # up n lines, clear below

    def stream_fold(self, summary: str = "") -> None:
        """Retract this turn's streamed narration, leaving a one-line step marker.

        An agent turn that ends in a tool call streams its narration to the
        screen as if it were the answer -- the stream consumer cannot tell
        them apart while tokens arrive.  When the first tool-call delta
        arrives, the narration's true nature is known, so chat.py folds the
        turn: the block is erased (when it is short enough to do so safely),
        a dim step line records what the model was doing, and the turn is
        kept out of the history panel.  The final answer's turn never sees a
        tool-call delta, so it streams and closes exactly as before.

        ``show_intermediate = True`` restores the old show-every-turn
        behavior for watching the full trace.
        """
        if self.show_intermediate:
            return
        self._fold_pending = True
        if not self._stream_header_printed:
            # Nothing visible streamed -- no block to erase, no marker to add.
            self._streaming_content = ""
            self._stream_pending = ""
            self._trail_buf = ""
            self._tag_buf = ""
            self._link_buf = ""
            self._url_buf = ""
            self._link_state = 0
            return
        self._erase_stream_cursor()
        think_open = self._stream_think_started
        self.stream_think_end()  # close a think block the narration opened
        # The think block printed its own two lines (header + footer rule).
        lines_up = self._block_newlines + (2 if think_open else 0)
        if 0 < lines_up <= self._FOLD_MAX_ROWS:
            self._erase_streamed_block(lines_up)
        else:
            # Too tall to retract safely: keep the block but mark it as
            # superseded so it still reads as a step.  _raw_write, not
            # print(): the captured buffer must see the newline or the
            # step marker below is glued onto the block's last line.
            self._raw_write("\n")
        line = f"  · [{self.format_timestamp()}]"
        if summary:
            line += f" {summary}"
        self.console.print(line, style="dim")
        # Reset the stream state so the next turn's block starts clean; the
        # fold flag is left set for stream_end() to consume.
        self._streaming_content = ""
        self._stream_pending = ""
        self._trail_buf = ""
        self._tag_buf = ""
        self._link_buf = ""
        self._url_buf = ""
        self._link_state = 0
        self._stream_header_printed = False
        self._block_newlines = 0

    # ── Turn timing ───────────────────────────────────────────────

    def turn_start(self) -> None:
        """Mark the instant the user's task was submitted.

        Everything the turn spends before the first token — instruction
        assembly, tool calls, retries — belongs to the elapsed time the user
        experiences, so the clock starts here rather than at ``stream_start``.

        The previous run's stats line is dropped here, not left to be cleared
        after being printed: until a new turn records its own, the panel would
        otherwise quote the previous answer's model and tokens as though they
        described the one just asked.
        """
        self._turn_start_time = time.monotonic()
        self._last_run_stats = ""
        self._last_run_metrics = None
        # From here until the prompt redraws, the usage line lives on the
        # bottom row and refreshes on its own, so the user watches CPU/GPU
        # while the turn works instead of reading a frozen number after it.
        self._resource_ticker_start()

    def record_run_stats(
        self, metrics: dict | None = None, *, elapsed: float | None = None, token_rate: bool = True
    ) -> str:
        """Build and remember the run's stats line; return it.

        One place renders it, so the line under a streamed answer, the line
        under a non-streamed one, and the line in the redrawn panel cannot
        drift apart.  Held on the UI because the panel redraw happens after
        the printed line is gone, and the numbers have to survive that.

        ``token_rate=False`` keeps the decode rate off the line: the meta line
        above it already carries one, and a run that reaches here through the
        non-streamed path has its rate quoted in that meta line instead.
        """
        self._last_run_metrics = self._metrics if metrics is None else metrics
        self._last_run_elapsed = self._turn_elapsed() if elapsed is None else elapsed
        self._last_run_token_rate = token_rate
        self._last_run_stats = self._render_run_stats()
        return self._last_run_stats

    def _render_run_stats(self) -> str:
        """Render the remembered run against the session as it is *now*.

        Re-rendered rather than cached as a finished string, because two of
        its fields outlive the run that printed it: the session gets its name
        from its first message (or from ``\\rename``), and the model changes
        when ``\\model`` does.  A cached string would keep the footer saying
        ``(unnamed) 5ea03e3c`` for the rest of the session, which is exactly
        the confusion the session field is there to remove.
        """
        from onit.model.serving.chat import decode_rate, format_token_footer

        m = self._last_run_metrics
        if m is None:
            return ""
        return format_token_footer(
            m,
            session=self.session_name,
            model=self.model_name,
            provider=self.provider_name,
            data_path=self.data_path,
            version=ONIT_VERSION,
            elapsed=self._last_run_elapsed,
            tok_s=decode_rate(m) if self._last_run_token_rate else 0.0,
        )

    def _stats_line(self) -> str:
        """The remembered stats line, or '' when the last run reported none."""
        return (
            self._render_run_stats() if self._last_run_metrics is not None else self._last_run_stats
        )

    def _turn_elapsed(self) -> float:
        """Seconds since the turn was submitted, or since the stream started."""
        start = self._turn_start_time or self._stream_start_time
        return time.monotonic() - start if start else 0.0

    def set_subagent_counts(self, running: int, completed: int) -> None:
        """Live subagent fan-out, shown in the terminal spinner line.

        The terminal footer composes its own line from the spinner text, so
        the counts are parked where that footer already reads them; updating
        it live would repaint the console for a number that changes twice a
        second at most.
        """
        self._subagent_running = running
        self._subagent_completed = completed

    def set_metrics(self, sink: dict) -> None:
        """Adopt the run's live token/timing accounting (see TurnMetrics).

        Held by reference, not copied: the footer is printed from inside the
        run, so it has to see what the turn just recorded.
        """
        self._metrics = sink

    @staticmethod
    def format_meta(elapsed_secs: float, tok_s: float = 0.0) -> str:
        """Format the per-answer meta line the way the web UI does.

        ``12.34s · 21.5 tok/s`` — same fields, same separator, so a turn reads
        the same whether it was run in the terminal or in the browser.
        """
        parts = []
        if elapsed_secs > 0:
            parts.append(f"{elapsed_secs:.2f}s")
        if tok_s > 0:
            parts.append(f"{tok_s:.1f} tok/s")
        return " · ".join(parts)

    # ── Token streaming ───────────────────────────────────────────

    def stream_start(self) -> None:
        """Prepare for streaming. Resets all stream state; header is deferred lazily."""
        self.stop_status()  # safety: stop spinner if running
        self._stop_thinking_spinner()  # stop rotating lobby messages
        self._streaming_content = ""
        self._stream_header_printed = False
        self._stream_pending = ""
        self._stream_think_started = False
        self._tag_buf = ""
        self._trail_buf = ""
        self._link_buf = ""
        self._url_buf = ""
        self._link_state = 0
        self._block_newlines = 0
        self._fold_pending = False
        self._stream_start_time = time.monotonic()

    def stream_think_token(self, token: str) -> None:
        """Print a reasoning/thinking token in dim italic, opening a think block if needed."""
        if not self._stream_think_started:
            self._stream_think_started = True
            self.console.print(
                f"┌─ 💭 Thinking [{self.format_timestamp()}]",
                style="bright_white",
            )
        self.console.print(token, end="", style="bright_white", markup=False, highlight=False)

    def stream_think_end(self) -> None:
        """Close the thinking block if it is open."""
        if self._stream_think_started:
            # _raw_write, not print(): the captured buffer must see this
            # newline, or the footer rule printed next is prepended onto
            # the last think token's parked fragment (see stream_end).
            self._raw_write("\n")  # newline after last think token
            self.console.print("└" + "─" * 40, style="bright_white")
            self._stream_think_started = False

    def stream_token(self, token: str) -> None:
        """Stream an answer token. Auto-closes any open think block on first call."""
        self._streaming_content += token
        if self._stream_think_started:
            self.stream_think_end()  # reasoning just finished, close think block
        display = self._filter_display_token(token)
        display = self._filter_markdown_links(display)
        self._emit(display)

    def _emit(self, display: str) -> None:
        """Print already-filtered text, printing the block header if needed."""
        if not display:
            return
        self._erase_stream_cursor()
        # Track the streamed block's height in software: the fold retracts the
        # block by moving up this many lines.  Counted here, at the only place
        # text actually reaches the screen, so no terminal round-trip is ever
        # needed to know how tall the block is.
        self._block_newlines += display.count("\n")
        if not self._stream_header_printed:
            self._stream_pending += display
            if self._stream_pending.strip():
                # First real answer content — print header then flush buffer
                self._stream_header_printed = True
                self.console.print(
                    f"┌─ 🤖 AI ({self.model_name}) [{self.format_timestamp()}]"
                    if self.model_name
                    else f"┌─ 🤖 AI [{self.format_timestamp()}]",
                    style=self.theme.styles.get("assistant", "bold magenta"),
                )
                self._raw_write(self._stream_pending.lstrip())
                self._stream_pending = ""
                self._show_stream_cursor()
        else:
            if display.strip():
                # Non-whitespace: flush any buffered trailing whitespace then print
                if self._trail_buf:
                    self._raw_write(self._trail_buf)
                    self._trail_buf = ""
                self._raw_write(display)
                self._show_stream_cursor()
            else:
                # Whitespace-only token: buffer it; discard if stream ends before real content
                self._trail_buf += display
                self._show_stream_cursor()

    def _filter_display_token(self, token: str) -> str:
        """Strip <answer>/<answer> wrapper tags, buffering a partial '<' across tokens."""
        buf = self._tag_buf + token
        buf = buf.replace("<answer>", "").replace("</answer>", "")
        if buf.endswith("<"):
            self._tag_buf = "<"
            return buf[:-1]
        self._tag_buf = ""
        return buf

    def _filter_markdown_links(self, text: str) -> str:
        """Filter markdown links from streaming tokens.

        Buffers ``[label](url)`` patterns across token boundaries and emits
        only the label text, suppressing the URL (which may be a huge
        data-URI).  State machine: 0=normal, 1=inside label ``[…``,
        2=consuming URL after ``](``.
        """
        out = []
        for ch in text:
            if self._link_state == 0:
                if ch == "[":
                    self._link_state = 1
                    self._link_buf = ""
                else:
                    out.append(ch)
            elif self._link_state == 1:
                if ch == "]":
                    # Peek-ahead not possible across tokens; buffer the label
                    # and move to a transition state.  We abuse _link_state=2
                    # but first need to see '('.
                    self._link_state = 2
                elif ch == "\n":
                    # Newline inside bracket — not a link, flush as literal
                    out.append("[")
                    out.append(self._link_buf)
                    out.append(ch)
                    self._link_buf = ""
                    self._link_state = 0
                else:
                    self._link_buf += ch
            elif self._link_state == 2:
                if ch == "(":
                    # Confirmed markdown link — consume URL until ')'
                    self._link_state = 3
                    self._url_buf = ""
                else:
                    # Not a markdown link — flush buffered label as literal
                    out.append("[")
                    out.append(self._link_buf)
                    out.append("]")
                    self._link_buf = ""
                    if ch == "[":
                        # Reference-style "[a][b]" — this bracket opens a label
                        self._link_state = 1
                    else:
                        out.append(ch)
                        self._link_state = 0
            elif self._link_state == 3:
                if ch == ")":
                    # End of URL — emit only the label, but only when the
                    # "URL" actually looks like one.  Code such as
                    # d["key"](args) or f(t) reaches here too; eating it
                    # truncates the answer, so give it back verbatim.
                    if self._url_looks_like_url(self._url_buf):
                        out.append(self._link_buf)
                    else:
                        out.append("[")
                        out.append(self._link_buf)
                        out.append("](")
                        out.append(self._url_buf)
                        out.append(ch)
                    self._link_buf = ""
                    self._url_buf = ""
                    self._link_state = 0
                elif ch == "\n":
                    # A link destination never spans a line, so this was never
                    # a link: give back every character it swallowed.  Without
                    # this an unmatched "](" eats the rest of the answer.
                    out.append("[")
                    out.append(self._link_buf)
                    out.append("](")
                    out.append(self._url_buf)
                    out.append(ch)
                    self._link_buf = ""
                    self._url_buf = ""
                    self._link_state = 0
                elif ch in "([{":
                    # A URL never contains an opening bracket: this is code
                    # (e.g. d["key"](args) or f[i](t), not a link.  Give back
                    # everything swallowed so far, then re-process this char
                    # from the top — it may itself open a new label.
                    out.append("[")
                    out.append(self._link_buf)
                    out.append("](")
                    out.append(self._url_buf)
                    self._link_buf = ""
                    self._url_buf = ""
                    self._link_state = 0
                    if ch == "[":
                        self._link_state = 1
                    else:
                        out.append(ch)
                else:
                    self._url_buf += ch
        # If the stream ended while we were still inside a label or a
        # would-be URL, the pattern never completed: what we are holding is
        # plain text and must be shown, or the answer prints short.
        if self._link_state == 1:
            out.append("[")
            out.append(self._link_buf)
            self._link_buf = ""
            self._link_state = 0
        elif self._link_state == 2:
            out.append("[")
            out.append(self._link_buf)
            out.append("]")
            self._link_buf = ""
            self._link_state = 0
        elif self._link_state == 3:
            out.append("[")
            out.append(self._link_buf)
            out.append("](")
            out.append(self._url_buf)
            self._link_buf = ""
            self._url_buf = ""
            self._link_state = 0
        return "".join(out)

    def _flush_filters(self) -> str:
        """Return the text the incremental filters are still holding back.

        Both filters buffer across token boundaries on the chance the next
        token completes a wrapper tag or a markdown link.  When the stream
        ends mid-pattern that bet lost: what they hold is ordinary text and
        still has to be shown, or the answer prints short.
        """
        out = ""
        if self._link_state == 1:
            out = "[" + self._link_buf
        elif self._link_state == 2:
            out = "[" + self._link_buf + "]"
        elif self._link_state == 3:
            out = "[" + self._link_buf + "](" + self._url_buf
        self._link_buf = ""
        self._url_buf = ""
        self._link_state = 0
        out += self._tag_buf  # a lone '<' that never became a tag
        self._tag_buf = ""
        return out

    def stream_end(self, elapsed: str = "") -> None:
        """Close the streamed block. Message saving is handled by onit.py (has correct elapsed)."""
        self._erase_stream_cursor()
        self.stream_think_end()  # close think block if still open
        # Whatever the tag/link filters are still holding is plain text now
        # that no further token can complete the pattern — print it.
        self._emit(self._flush_filters())
        self._erase_stream_cursor()  # _emit re-shows it; the block is closing
        if not self._stream_header_printed:
            # Only whitespace or tool-call-only response — skip the empty block
            self._streaming_content = ""
            self._stream_pending = ""
            self._trail_buf = ""
            self._tag_buf = ""
            self._link_buf = ""
            self._url_buf = ""
            self._link_state = 0
            return
        # Discard trailing whitespace — just emit a single newline before the footer
        self._trail_buf = ""
        # Final newline after the last token.  print() would bypass the
        # capture choke point: the token stream's trailing fragment would
        # stay parked in _screen_partial, and the footer printed next would
        # be prepended onto it -- "…text└────" on one buffer line in every
        # repaint, the delimiter at the end of the text instead of starting
        # its own line.  _screen_note is the newline that closes the
        # partial, and the capture buffer now reads like the screen does.
        self._raw_write("\n")
        footer = "└" + "─" * 40
        # tok/s comes from the provider's own token accounting, so it counts
        # the reasoning printed in the think block above and the tool-call
        # arguments never printed at all -- neither of which reaches
        # stream_token(), and both of which the clock was already charging for.
        # elapsed is the whole turn, matching what the web UI reports.
        from onit.model.serving.chat import decode_rate

        tok_s = decode_rate(self._metrics)
        # The per-run stats line, under the meta line: what was run, where, and
        # what it cost in tokens.  Built from the live sink, so it reflects the
        # turn that just ended rather than a figure recomputed at the end, and
        # remembered so the redraw that follows can show it again.
        stats = self.record_run_stats()
        meta = elapsed or self.format_meta(self._turn_elapsed(), tok_s)
        if meta:
            footer += f"  {meta}"
        if self._context_pct > 0:
            t = Text()
            t.append(footer, style=self.theme.styles.get("assistant", "magenta"))
            t.append(f"  {self._fmt_ctx_label()}", style="bright_cyan")
            self.console.print(t)
        else:
            self.console.print(footer, style=self.theme.styles.get("assistant", "magenta"))
        if stats:
            self.console.print(stats, style="dim")
        # Warn when context is getting full (≥75%)
        if self._context_pct >= 90:
            self.console.print(
                f"  ⚠  Context window {self._context_pct:.0f}% full — compaction imminent",
                style="bold red",
            )
        elif self._context_pct >= 75:
            self.console.print(
                f"  ⚠  Context window {self._context_pct:.0f}% full",
                style="bold yellow",
            )
        # Save to history so the final answer appears in the chat panel.  A
        # folded intermediate turn is absent on purpose: its narration was
        # retracted on screen and replaced by a step marker, and persisting
        # it here would put the full block back on the next re-render.
        if self._fold_pending:
            self._fold_pending = False
            self._streaming_content = ""
            self._stream_pending = ""
            self._tag_buf = ""
            self._link_buf = ""
            self._url_buf = ""
            self._link_state = 0
            self._stream_header_printed = False
            return
        content = re.sub(
            r"</?(?:answer|think|stop)>", "", self._streaming_content, flags=re.IGNORECASE
        ).strip()
        if content:
            self.add_message("assistant", content)
        self._streaming_content = ""
        self._stream_pending = ""
        self._tag_buf = ""
        self._link_buf = ""
        self._url_buf = ""
        self._link_state = 0
        self._stream_header_printed = False

    def render(self, thinking: bool = False) -> Union[Group, None]:
        """
        Render complete layout including chat messages and optionally execution logs.

        Args:
            thinking: If True, could show thinking indicator (currently unused)

        Returns:
            Panel: The rendered chat UI panel (logs panel is printed separately if enabled)
        """
        messages_panel = self.render_messages()

        if self.show_logs:
            # Print logs panel first, then messages panel
            self.console.print(self.render_logs_panel())

        return messages_panel

    def initialize(self):
        """Initialize the chat UI"""
        self.console.clear()

        # Show header
        header = Text()
        header.append("╔" + "═" * 50 + "╗\n", style=self.theme.styles.get("prompt", "bold blue"))
        header.append("║", style=self.theme.styles.get("prompt", "bold blue"))
        title_text = f"🌟 {self.banner_title} 🌟"
        padding = max(0, 50 - len(title_text))
        left_pad = padding // 2 - 2
        right_pad = padding - left_pad - 2
        header.append(
            " " * left_pad + title_text + " " * right_pad,
            style=self.theme.styles.get("prompt", "bold white on blue"),
        )
        header.append("║\n", style=self.theme.styles.get("prompt", "bold blue"))
        header.append("╚" + "═" * 50 + "╝", style=self.theme.styles.get("prompt", "bold blue"))
        # M31: flush-left, like every other block the session prints.  The
        # centered banner sat wherever the terminal width put it, which on a
        # wide screen read as text scattered across the top of the screen.
        self.console.print(header)
        self.console.print()
        self.console.print(
            Text(
                "OnIt may produce inaccurate information. Verify important details independently.",
                style="bright_white",
            )
        )

    def _prompt_text(self) -> str:
        """The prompt string for this read.

        M26: research mode does not rewrite the prompt -- a research session
        looks like an ordinary onit one.  The mode object survives (it
        carries the brief for ``\research status``), but the input line is
        always the plain check-mark.
        """
        return "➤ "

    def _input_with_history(self, prompt: str = "➤ ") -> str:
        """Dispatch to the platform-appropriate raw-input implementation."""
        if sys.platform == "win32":
            return self._input_with_history_windows(prompt)
        return self._input_with_history_unix(prompt)

    @staticmethod
    def _redraw_line(prompt: str, current_input: list[str], prev_lines: int = 1) -> int:
        """Clear and redraw the prompt with the given input.

        `prev_lines` is the number of *display* rows the previous render
        occupied, including terminal soft-wrap rows (computed via
        ChatUI._display_rows), so wrapped input is fully erased before
        repainting.

        Returns:
            Number of display lines used.
        """
        # Move cursor up to the first line of the current display
        if prev_lines > 1:
            sys.stdout.write(f"\033[{prev_lines - 1}A")
        # Clear from start of first line to end of screen
        sys.stdout.write("\r\033[J")

        text = "".join(current_input)
        lines = text.split("\n")
        sys.stdout.write(f"\033[1;32m{prompt}\033[0m{lines[0]}")
        for line in lines[1:]:
            sys.stdout.write(f"\r\n\033[1;32m  \033[0m{line}")
        sys.stdout.flush()
        # Count display rows the way the terminal will render them,
        # including soft-wrap of long logical lines.
        return ChatUI._display_rows(text, prompt)

    # ------------------------------------------------------------------
    # Soft-wrap-aware layout helpers.
    #
    # The terminal wraps any logical line that exceeds the screen width;
    # a logical line therefore occupies one or more *display* rows. The
    # helpers below keep the editor's model of those rows in sync with
    # what the terminal actually shows, so cursor movement, backspace,
    # delete and full redraws stay correct after the line wraps.
    # ------------------------------------------------------------------

    @staticmethod
    def _str_width(s: str) -> int:
        """Display width of a string in terminal columns.

        Wide East-Asian characters and emoji count 2 columns, combining
        marks count 0, everything else 1. Only a rough approximation of
        terminal behavior, but far better than len().
        """
        width = 0
        for ch in s:
            if unicodedata.combining(ch):
                continue
            width += 2 if unicodedata.east_asian_width(ch) in "WF" else 1
        return width

    @classmethod
    def _prompt_width(cls, prompt: str) -> int:
        """Columns the prompt occupies on screen (ANSI-free, no escapes)."""
        return cls._str_width(re.sub(r"\033\[[0-9;?]*[a-zA-Z]", "", prompt))

    @classmethod
    def _screen_pos(cls, text: str, prompt: str, index: int) -> tuple[int, int]:
        """(row, col) on screen of the character boundary at `index`.

        `text` may contain explicit newlines; each starts a new logical
        line with the continuation indent applied. Rows count from 0 at
        the start of the first logical line.
        """
        cols = shutil.get_terminal_size().columns
        prompt_w = cls._prompt_width(prompt)
        row = 0
        col = prompt_w
        for i, ch in enumerate(text):
            if i >= index:
                break
            if ch == "\n":
                row += 1
                col = 2  # continuation indent "  "
                continue
            w = (
                2
                if (not unicodedata.combining(ch) and unicodedata.east_asian_width(ch) in "WF")
                else 1
            )
            if col + w > cols:  # terminal soft-wraps here
                row += 1
                col = 0
            col += w
        return row, col

    @classmethod
    def _display_rows(cls, text: str, prompt: str) -> int:
        """Total number of display rows `prompt + text` occupies."""
        row, col = cls._screen_pos(text, prompt, len(text))
        if col >= cls._prompt_width("  ") and text.endswith("\n"):
            row += 1  # trailing newline opens an empty continuation line
        return row + 1

    @classmethod
    def _move_cursor(cls, text: str, prompt: str, from_index: int, to_index: int) -> None:
        """Move the terminal cursor between character indices of `text`.

        Emits only absolute moves (CUU/CUF/CUB + CR), which work across
        soft-wrap row boundaries -- unlike \\b and relative arrow codes,
        which the terminal deliberately does not wrap.
        """
        if from_index == to_index:
            return
        fr, fc = cls._screen_pos(text, prompt, from_index)
        tr, tc = cls._screen_pos(text, prompt, to_index)
        out = []
        if tr < fr:
            out.append(f"\033[{fr - tr}A")
        elif tr > fr:
            out.append(f"\033[{tr - fr}B")
        out.append("\r")
        if tc:
            out.append(f"\033[{tc}C")
        sys.stdout.write("".join(out))

    @classmethod
    def _repaint_from(cls, text: str, prompt: str, index: int, from_index: int) -> None:
        """Repaint everything from character `index` to the end of input.

        Moves the cursor to `index` (coming from `from_index`), then
        writes the remainder of the line and clears to end of screen --
        the standard trick that absorbs both shrinkage and growth of the
        wrapped tail without touching rows above.
        """
        cls._move_cursor(text, prompt, from_index, index)
        sys.stdout.write("".join(text[index:]) + "\033[J")
        cls._move_cursor(text, prompt, len(text), index)
        sys.stdout.flush()

    def _handle_arrow_keys(
        self,
        code: str,
        prompt: str,
        current_input: list[str],
        cursor_pos: int,
        temp_history_index: int,
        saved_input: str,
        num_display_lines: int = 1,
    ) -> tuple[list[str], int, int, str, int]:
        """Handle up/down/left/right arrow key navigation.

        Returns:
            Updated (current_input, cursor_pos, temp_history_index, saved_input, num_display_lines).
        """
        if code == "A" and self.input_history:  # Up arrow
            if temp_history_index == -1:
                saved_input = "".join(current_input)
                temp_history_index = len(self.input_history) - 1
            elif temp_history_index > 0:
                temp_history_index -= 1

            if temp_history_index >= 0:
                current_input = list(self.input_history[temp_history_index])
                cursor_pos = len(current_input)
                num_display_lines = self._redraw_line(prompt, current_input, num_display_lines)

        elif code == "B" and temp_history_index != -1:  # Down arrow
            temp_history_index += 1
            if temp_history_index >= len(self.input_history):
                temp_history_index = -1
                current_input = list(saved_input)
            else:
                current_input = list(self.input_history[temp_history_index])
            cursor_pos = len(current_input)
            num_display_lines = self._redraw_line(prompt, current_input, num_display_lines)

        elif code == "C" and cursor_pos < len(current_input):  # Right arrow
            text = "".join(current_input)
            self._move_cursor(text, prompt, cursor_pos, cursor_pos + 1)
            cursor_pos += 1
            sys.stdout.flush()

        elif code == "D" and cursor_pos > 0:  # Left arrow
            text = "".join(current_input)
            self._move_cursor(text, prompt, cursor_pos, cursor_pos - 1)
            cursor_pos -= 1
            sys.stdout.flush()

        return current_input, cursor_pos, temp_history_index, saved_input, num_display_lines

    @staticmethod
    def _handle_delete_key(
        current_input: list[str],
        cursor_pos: int,
        fd: int,
        prompt: str = "",
    ) -> tuple[list[str], int]:
        """Handle the Delete key (ESC [ 3 ~), removing the char at cursor_pos."""
        rlist, _, _ = _select.select([fd], [], [], 0.05)
        if not rlist:
            return current_input, cursor_pos
        next3 = os.read(fd, 1).decode("utf-8", errors="replace")
        if next3 == "~" and cursor_pos < len(current_input):
            del current_input[cursor_pos]
            text = "".join(current_input)
            ChatUI._repaint_from(text, prompt, cursor_pos, cursor_pos)
        return current_input, cursor_pos

    @staticmethod
    def _drain_escape_sequence(fd: int) -> None:
        """Drain remaining bytes of an unrecognized escape sequence without blocking.

        Reads until no byte arrives within 20 ms or a typical sequence terminator
        ('~' or an uppercase ASCII letter) is seen — whichever comes first.
        This prevents stray bytes from unhandled sequences (PgUp, PgDn, Fn keys,
        etc.) from leaking into normal character input.
        """
        while True:
            rlist, _, _ = _select.select([fd], [], [], 0.02)
            if not rlist:
                break
            ch = os.read(fd, 1).decode("utf-8", errors="replace")
            if ch == "~" or ("A" <= ch <= "Z"):
                break

    @staticmethod
    def _handle_backspace(
        current_input: list[str],
        cursor_pos: int,
        prompt: str = "",
    ) -> tuple[list[str], int]:
        """Handle the Backspace key, removing the char before cursor_pos.

        Uses absolute cursor positioning so the move works across the
        soft-wrap row boundary (\\b alone never wraps to the row above).

        Returns:
            Updated (current_input, cursor_pos).
        """
        if cursor_pos > 0:
            old_text = "".join(current_input)
            cursor_pos -= 1
            del current_input[cursor_pos]
            text = "".join(current_input)
            # Step the cursor back over the deleted character using the
            # layout still on screen (the old text): an absolute move, so
            # it also works when the deleted char sat at a soft-wrap row
            # boundary -- unlike \b, which terminals refuse to wrap.
            ChatUI._move_cursor(old_text, prompt, cursor_pos + 1, cursor_pos)
            ChatUI._repaint_from(text, prompt, cursor_pos, cursor_pos)
        return current_input, cursor_pos

    @staticmethod
    def _handle_printable(
        char: str,
        current_input: list[str],
        cursor_pos: int,
        prompt: str = "",
    ) -> tuple[list[str], int]:
        """Insert a printable character at cursor_pos and update the display.

        Fast path: appending at the end of the input only extends the
        line (the terminal wraps by itself). Inserting mid-line needs a
        repaint of the shifted tail so the wrapped rows stay in sync.

        Returns:
            Updated (current_input, cursor_pos).
        """
        text_before = "".join(current_input)
        current_input.insert(cursor_pos, char)
        cursor_pos += 1
        if cursor_pos == len(current_input):
            # Simple append: the terminal soft-wraps on its own.
            sys.stdout.write(char)
            sys.stdout.flush()
        else:
            # Mid-line insert: repaint the shifted tail, starting one
            # index back so the freshly inserted char itself is written
            # (the cursor currently sits *after* it on screen).
            text = "".join(current_input)
            ChatUI._repaint_from(text, prompt, cursor_pos - 1, cursor_pos)
        return current_input, cursor_pos

    def _input_with_history_unix(self, prompt: str = "➤ ") -> str:
        """
        Get user input with history navigation using up/down arrow keys.
        Uses termios/tty for raw terminal control (Unix/Linux/macOS only).
        Supports bracketed paste mode for pasting multi-line text.

        Args:
            prompt: The prompt string to display

        Returns:
            The user's input string
        """
        # Enable bracketed paste mode + show blinking bar cursor + bold green prompt
        sys.stdout.write(f"\033[?2004h\033[?25h\033[1 q\033[1;32m{prompt}\033[0m")
        sys.stdout.flush()

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)  # type: ignore[name-defined]

        try:
            tty.setraw(fd)  # type: ignore[name-defined]

            current_input: list[str] = []
            cursor_pos = 0
            temp_history_index = -1
            saved_input = ""
            in_paste = False
            num_display_lines = 1

            while True:
                char = os.read(fd, 1).decode("utf-8", errors="replace")

                if char in ("\r", "\n"):
                    if in_paste:
                        # Insert literal newline during paste
                        current_input.insert(cursor_pos, "\n")
                        cursor_pos += 1
                        num_display_lines += 1
                        sys.stdout.write("\r\n\033[1;32m  \033[0m")
                        sys.stdout.flush()
                    else:
                        # Submit input
                        sys.stdout.write("\r\n")
                        sys.stdout.flush()
                        result = "".join(current_input)
                        if result.strip() and (
                            not self.input_history or self.input_history[-1] != result
                        ):
                            self.input_history.append(result)
                        self.history_index = -1
                        return result

                elif char == "\x03":  # Ctrl+C
                    sys.stdout.write("\r\n")
                    sys.stdout.flush()
                    raise KeyboardInterrupt

                elif char == "\x04":  # Ctrl+D
                    sys.stdout.write("\r\n")
                    sys.stdout.flush()
                    raise EOFError

                elif char == "\x1b":  # Escape sequence
                    # Use select with a 50 ms timeout to distinguish a standalone
                    # ESC key from the start of a multi-byte terminal sequence.
                    # Without this, a bare ESC press would block the next read(1)
                    # call and silently consume (drop) the following keypress.
                    rlist, _, _ = _select.select([fd], [], [], 0.05)
                    if not rlist:
                        continue  # Standalone ESC — ignore, nothing to drop

                    next1 = os.read(fd, 1).decode("utf-8", errors="replace")
                    if next1 == "[":
                        rlist, _, _ = _select.select([fd], [], [], 0.05)
                        if not rlist:
                            continue
                        next2 = os.read(fd, 1).decode("utf-8", errors="replace")
                        if next2 in ("A", "B", "C", "D"):  # Arrow keys only
                            (
                                current_input,
                                cursor_pos,
                                temp_history_index,
                                saved_input,
                                num_display_lines,
                            ) = self._handle_arrow_keys(
                                next2,
                                prompt,
                                current_input,
                                cursor_pos,
                                temp_history_index,
                                saved_input,
                                num_display_lines,
                            )
                        elif next2 == "2":
                            # \e[2~  = Insert key
                            # \e[200~ = bracketed-paste start
                            # \e[201~ = bracketed-paste end
                            rlist, _, _ = _select.select([fd], [], [], 0.05)
                            if not rlist:
                                continue
                            next3 = os.read(fd, 1).decode("utf-8", errors="replace")
                            if next3 == "~":
                                pass  # Insert key — ignore
                            elif next3 == "0":
                                # Could be \e[20~  (F9) or \e[200~/\e[201~ (paste)
                                rlist, _, _ = _select.select([fd], [], [], 0.05)
                                if not rlist:
                                    continue
                                next4 = os.read(fd, 1).decode("utf-8", errors="replace")
                                if next4 == "~":
                                    pass  # \e[20~ = F9 — ignore (was the bug: previously
                                    # read one extra byte here, dropping user input)
                                elif next4 in ("0", "1"):
                                    # \e[200~ or \e[201~: one more byte expected ('~')
                                    rlist, _, _ = _select.select([fd], [], [], 0.05)
                                    if rlist:
                                        next5 = os.read(fd, 1).decode("utf-8", errors="replace")
                                        if next5 == "~":
                                            in_paste = next4 == "0"
                                else:
                                    self._drain_escape_sequence(fd)
                            else:
                                self._drain_escape_sequence(fd)
                        elif next2 == "3":  # Delete key: \e[3~
                            current_input, cursor_pos = self._handle_delete_key(
                                current_input,
                                cursor_pos,
                                fd,
                                prompt,
                            )
                        else:
                            # Unrecognised sequence (Home \e[H/\e[1~, End \e[F/\e[4~,
                            # PgUp \e[5~, PgDn \e[6~, Fn keys, etc.).
                            # Drain any remaining bytes so they don't appear as text.
                            self._drain_escape_sequence(fd)

                elif char in ("\x7f", "\b"):  # Backspace
                    current_input, cursor_pos = self._handle_backspace(
                        current_input,
                        cursor_pos,
                        prompt,
                    )

                elif " " <= char <= "~":  # Printable characters
                    current_input, cursor_pos = self._handle_printable(
                        char,
                        current_input,
                        cursor_pos,
                        prompt,
                    )

        finally:
            # Disable bracketed paste mode and restore terminal
            sys.stdout.write("\033[?2004l")
            sys.stdout.flush()
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)  # type: ignore[name-defined]

    def _input_with_history_windows(self, prompt: str = "➤ ") -> str:
        """
        Get user input with history navigation using up/down arrow keys.
        Uses msvcrt for raw character reading (Windows only).

        Arrow keys on Windows emit two bytes via msvcrt.getwch():
          prefix \x00 or \xe0, then a scan code:
            \x48 = Up, \x50 = Down, \x4d = Right, \x4b = Left, \x53 = Delete

        Args:
            prompt: The prompt string to display

        Returns:
            The user's input string
        """
        # Show blinking bar cursor + bold green prompt
        sys.stdout.write(f"\033[?25h\033[5 q\033[1;32m{prompt}\033[0m")
        sys.stdout.flush()

        current_input = []
        cursor_pos = 0
        temp_history_index = -1
        saved_input = ""

        while True:
            char = msvcrt.getwch()

            if char in ("\r", "\n"):  # Enter key
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                result = "".join(current_input)
                if result.strip() and (not self.input_history or self.input_history[-1] != result):
                    self.input_history.append(result)
                self.history_index = -1
                return result

            elif char == "\x03":  # Ctrl+C
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                raise KeyboardInterrupt

            elif char == "\x04":  # Ctrl+D
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                raise EOFError

            elif char in ("\x00", "\xe0"):  # Special key prefix (arrows, Delete, etc.)
                scan = msvcrt.getwch()

                if scan == "\x48":  # Up arrow
                    if self.input_history:
                        if temp_history_index == -1:
                            saved_input = "".join(current_input)
                            temp_history_index = len(self.input_history) - 1
                        elif temp_history_index > 0:
                            temp_history_index -= 1

                        if temp_history_index >= 0:
                            sys.stdout.write(
                                "\r" + " " * (len(prompt) + len(current_input) + 5) + "\r"
                            )
                            sys.stdout.write(f"\033[1;32m{prompt}\033[0m")
                            current_input = list(self.input_history[temp_history_index])
                            cursor_pos = len(current_input)
                            sys.stdout.write("".join(current_input))
                            sys.stdout.flush()

                elif scan == "\x50":  # Down arrow
                    if temp_history_index != -1:
                        temp_history_index += 1
                        sys.stdout.write("\r" + " " * (len(prompt) + len(current_input) + 5) + "\r")
                        sys.stdout.write(f"\033[1;32m{prompt}\033[0m")

                        if temp_history_index >= len(self.input_history):
                            temp_history_index = -1
                            current_input = list(saved_input)
                        else:
                            current_input = list(self.input_history[temp_history_index])

                        cursor_pos = len(current_input)
                        sys.stdout.write("".join(current_input))
                        sys.stdout.flush()

                elif scan == "\x4d":  # Right arrow
                    if cursor_pos < len(current_input):
                        cursor_pos += 1
                        sys.stdout.write("\033[C")
                        sys.stdout.flush()

                elif scan == "\x4b":  # Left arrow
                    if cursor_pos > 0:
                        cursor_pos -= 1
                        sys.stdout.write("\033[D")
                        sys.stdout.flush()

                elif scan == "\x53":  # Delete key
                    if cursor_pos < len(current_input):
                        del current_input[cursor_pos]
                        sys.stdout.write("".join(current_input[cursor_pos:]) + " ")
                        sys.stdout.write("\033[" + str(len(current_input) - cursor_pos + 1) + "D")
                        sys.stdout.flush()

            elif char in ("\x7f", "\x08"):  # Backspace
                if cursor_pos > 0:
                    cursor_pos -= 1
                    del current_input[cursor_pos]
                    sys.stdout.write("\b" + "".join(current_input[cursor_pos:]) + " ")
                    sys.stdout.write("\033[" + str(len(current_input) - cursor_pos + 1) + "D")
                    sys.stdout.flush()

            elif char >= " " and char <= "~":  # Printable characters
                current_input.insert(cursor_pos, char)
                cursor_pos += 1
                sys.stdout.write(char + "".join(current_input[cursor_pos:]))
                if cursor_pos < len(current_input):
                    sys.stdout.write("\033[" + str(len(current_input) - cursor_pos) + "D")
                sys.stdout.flush()

    def read_secret(self, prompt: str = "API key: ") -> str:
        """Read one line without echoing it.

        For an API key typed mid-session. The ordinary reader draws every
        character it accepts and files the finished line in the input history,
        which for a credential means it sits on screen and comes back on the
        next press of the up arrow. getpass handles the terminal itself, so
        this borrows it rather than growing a masked mode of its own.

        Returns "" if the entry is interrupted, which callers treat as a
        cancel rather than as an empty key.
        """
        self.stop_status()
        self.stop_thinking()
        try:
            return getpass.getpass(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return ""

    def get_user_input(self) -> str:
        """Get user input from the console with history support (up/down arrows)"""
        self.stop_status()
        self.stop_thinking()  # ensure no spinner thread is writing to stdout while user types
        self._resource_ticker_stop_now()  # bottom row back to the prompt's use
        while True:
            self.console.clear()
            self.console.print(self.render())
            # M31: flush-left like the rest of the transcript.
            self.console.print(
                Text(
                    "OnIt may produce inaccurate information. Verify important details independently.",
                    style="bright_white",
                )
            )
            try:
                self.console.print()
                user_input = self._input_with_history(self._prompt_text())
                self.add_message("user", user_input)
                self.console.clear()

                # Show panel with the user's message, then a plain (non-Live)
                # thinking indicator so the console is free for streaming tokens.
                self.console.print(self.render())
                self.console.print(
                    Text(
                        "OnIt may produce inaccurate information. Verify important details independently.",
                        style="bright_white",
                    )
                )
                # The panel above already shows the corrected text; this says
                # what changed, and now is when it can be said without landing
                # on top of a line being typed.
                self.flush_corrections()
                self.console.print()
                return user_input
            # capture control-d
            except EOFError:
                return "\\bye"
            except KeyboardInterrupt:
                return "\\bye"

    async def get_user_input_async(self) -> str:
        """The shell's async entry to the prompt, off the event loop.

        The terminal prompt is blocking I/O — it owns the console while it
        waits — so the shell runs it in an executor thread and this simply
        names that hop.  The web UI overrides the *concept*, not this
        method: its input arrives per-session over SSE and never routes
        through the shell loop at all.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.get_user_input)


def main():
    """Entry point"""
    # Check for rich library
    try:
        from rich import __version__

        console = Console()
        console.print(f"[dim]Rich version: {__version__}[/]\n")
    except ImportError:
        print("Please install rich: pip install rich")
        return

    chat = ChatUI()
    # chat.run()


if __name__ == "__main__":
    main()
