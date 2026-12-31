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
"""Research-loop mode: the prompt states the goal, onit does the rest.

``\\research mode on <statement>`` flips the session into research-loop mode
(docs/research-loop/RESEARCH_LOOP_PLAN.md, Loop E).  While it is on:

- the text prompt shows the mode and the goal, so it is never in doubt which
  kind of session the next line will feed;
- every non-command message is prefixed with a research-loop preamble and
  routed to the agent -- the user states the problem and constraints in prose,
  and the model is instructed to drive the loop (write the campaign spec, run
  it, iterate) until the target beats the SOTA.

Mode lives on the agent object as ``research_mode`` -- a plain attribute, no
registry -- because the shell (onit.py) is the only other party that reads it,
and the agent is what both the shell and the command dispatch already share.
"""

from __future__ import annotations

from dataclasses import dataclass

# The prompt prefix while mode is on.  Distinct from the plain "✎ " so a
# glance at the input line answers "which mode am I in?" -- the same question
# the stats row answers for the session name.
PROMPT_PREFIX = "⟳research "

# The preamble prepended to every message while mode is on.  It carries the
# user's statement verbatim plus the rules the loop is held to, so the model
# cannot mistake mode-time prose for an ordinary chat question.
PREAMBLE = """\
[research-loop mode is ON. The message below is a research brief, not chat.]

The user has stated a research goal and its constraints. Your job is to drive
the research loop (docs/research-loop/RESEARCH_LOOP_PLAN.md, Loop E) until the target is
met -- better than the SOTA -- or a stop condition fires:

1. Restate the goal, the target metric and the hard constraints, so they can
   be checked against what the user meant.
2. Write a campaign spec (campaign.yaml) with id, task, target.metric,
   target.goal and at least one hard constraint. Use the task registry
   (``null`` fixture first, real task when the plumbing is proven).
3. Run it (``python -m onit.cli research run campaign.yaml``) and iterate:
   propose, train, bench against the frozen protocol, record in the ledger.
4. Stop on target met, plateau, regression, or budget exhaustion -- then say
   which one fired and where the artifacts are (state.json, journal.jsonl,
   ledger.csv, report.md).  The in-loop score is a proxy; say so.

User's brief:
---
{brief}
---
"""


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
    """Prefix a mode-time message with the research-loop preamble."""
    return PREAMBLE.format(brief=text.strip()) + text.strip()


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
