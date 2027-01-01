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
"""M26: \\research start/stop, plain prompt, and live plan-phase progress.

Three user-visible fixes:
1. ``\\research start <task + goals + constraints>`` starts the campaign;
   ``\\research stop`` stops it (``mode on|off`` remains an alias).
2. A research session has the plain prompt and no message preamble -- it
   behaves exactly like an ordinary onit session.
3. The plan-only phases stream to the UI: phase / plan push / publish
   events render as progress lines instead of being dropped in silence.
"""

import asyncio

from onit.ui import commands
from onit.ui import research_cmd as rc
from onit.ui import research_mode as rm
from onit.ui.text import ChatUI


def _dispatch(text, agent=None):
    return asyncio.run(commands.dispatch(agent, text))


class _FakeAgent:
    def __init__(self):
        self.research_mode = None
        self.chat_ui = None


class TestStartStop:
    def test_start_is_recognized(self):
        agent = _FakeAgent()
        out = _dispatch("\\research start MOS >= 4.3, params < 10M", agent)
        assert "Research-loop mode ON" in out
        assert agent.research_mode is not None

    def test_start_without_brief_hints_start(self):
        agent = _FakeAgent()
        out = _dispatch("\\research start", agent)
        assert "research start" in out
        assert agent.research_mode is None

    def test_stop_without_campaign(self):
        agent = _FakeAgent()
        out = _dispatch("\\research stop", agent)
        assert "no running campaign" in out

    def test_help_lists_start_and_stop(self):
        out = _dispatch("\\research")
        assert "\\research start" in out
        assert "\\research stop" in out


class TestPlainPromptM26:
    def test_prompt_is_plain_with_mode_on(self):
        ui = ChatUI.__new__(ChatUI)
        ui.research_mode = rm.ResearchMode(brief="anything")
        assert ui._prompt_text() == "➤ "

    def test_preamble_is_empty(self):
        assert rm.PREAMBLE == ""
        assert rm.PROMPT_PREFIX == ""


class TestPlanPhaseProgressLines:
    """The plan-only phases used to stream nothing: every event they emit
    had no mapping in _progress_line and the sink dropped it."""

    def test_phase_event(self):
        assert (
            rc._progress_line({"event": "phase", "phase": "research"})
            == "research: phase research"
        )

    def test_plan_push_event(self):
        line = rc._progress_line(
            {"event": "plan_push", "result": "pushed"}
        )
        assert "plan push" in line and "pushed" in line

    def test_plan_published_event(self):
        line = rc._progress_line(
            {"event": "plan_published", "result": {"push": "pushed", "repo": "o/r"}}
        )
        assert "published" in line and "pushed" in line and "o/r" in line

    def test_plan_published_without_push(self):
        line = rc._progress_line(
            {"event": "plan_published", "result": {"push": "skipped"}}
        )
        assert "push: skipped" in line
