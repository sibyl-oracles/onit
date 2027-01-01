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
"""Research-loop session state (M26: no special prompt, no preamble).

Historically ``\\research mode on <statement>`` rewrote the input prompt
(``⿳research·<goal>``) and prefixed every message with a research-loop
preamble.  The user asked for neither: a research session should look like an
ordinary onit one.  M26 keeps the module as the session's memory that a
research campaign is attached (who started it, the brief verbatim) but the
prompt stays the plain ``✤ `` and messages flow through unwrapped.

Mode still lives on the agent object as ``research_mode`` -- a plain
attribute, no registry -- because the shell (onit.py) is the only other party
that reads it, and the agent is what both the shell and the command dispatch
already share.
"""

from __future__ import annotations

from dataclasses import dataclass

# The prompt prefix while mode is on.  Distinct from the plain "✎ " so a
# glance at the input line answers "which mode am I in?" -- the same question
# the stats row answers for the session name.
# M26: no special prompt prefix and no message preamble.  The module keeps
# both names for anything still importing them; both are inert by contract
# and tested as such.
PROMPT_PREFIX = ""

# The preamble prepended to every mode-time message.  M26 makes it empty:
# the user wants a research session to behave exactly like a normal onit
# session -- same prompt, same message handling.
PREAMBLE = ""


@dataclass
class ResearchMode:
    """The session's research-loop mode state."""

    brief: str  # the user's verbatim goal/constraints statement
    # Bookkeeping for the prompt line; filled by the command that turned the
    # mode on.  Free-form -- the statement is prose, not a parsed spec.
    entered: str = ""

    @property
    def label(self) -> str:
        """A one-line prompt label: the brief, cut to fit a footer row."""
        text = " ".join(self.brief.split())
        return text if len(text) <= 48 else text[:47] + "…"


def wrap_message(mode: ResearchMode, text: str) -> str:
    """M26: the message passes through unchanged (PREAMBLE is empty)."""
    return PREAMBLE + text.strip() if PREAMBLE else text


def get(agent) -> ResearchMode | None:
    """The agent's active mode, or None."""
    return getattr(agent, "research_mode", None)


def turn_on(agent, brief: str) -> ResearchMode:
    mode = ResearchMode(brief=brief.strip(), entered="now")
    agent.research_mode = mode
    return mode


def turn_off(agent) -> bool:
    """Drop the mode.  True when there was one to drop."""
    had = getattr(agent, "research_mode", None) is not None
    agent.research_mode = None
    return had
