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
"""Research-loop mode: prompt indicator, mode verbs, and brief wrapping."""

import asyncio

from onit.ui import commands
from onit.ui import research_mode as rm
from onit.ui.text import ChatUI


def _dispatch(text, agent=None):
    return asyncio.run(commands.dispatch(agent, text))


class _FakeAgent:
    def __init__(self):
        self.research_mode = None
        self.chat_ui = None


class TestModeVerbs:
    def test_on_sets_mode(self):
        agent = _FakeAgent()
        out = _dispatch("\\research mode on MOS >= 4.3, params < 10M", agent)
        assert "Research-loop mode ON" in out
        assert agent.research_mode is not None
        assert "MOS >= 4.3" in agent.research_mode.brief

    def test_off_clears_mode(self):
        agent = _FakeAgent()
        _dispatch("\\research mode on goal", agent)
        out = _dispatch("\\research mode off", agent)
        assert "OFF" in out
        assert agent.research_mode is None

    def test_off_when_already_off(self):
        agent = _FakeAgent()
        out = _dispatch("\\research mode off", agent)
        assert "already off" in out

    def test_on_without_brief(self):
        agent = _FakeAgent()
        out = _dispatch("\\research mode on", agent)
        assert "state the goal" in out
        assert agent.research_mode is None

    def test_unknown_switch(self):
        agent = _FakeAgent()
        out = _dispatch("\\research mode banana", agent)
        assert "unknown switch" in out

    def test_mode_needs_agent(self):
        out = _dispatch("\\research mode on goal")
        assert "no session" in out


class TestWrapping:
    def test_wrap_contains_brief_and_rules(self):
        agent = _FakeAgent()
        _dispatch("\\research mode on MOS >= 4.3", agent)
        task = rm.wrap_message(agent.research_mode, "make it better than SOTA")
        assert "[research-loop mode is ON" in task
        assert "make it better than SOTA" in task
        assert "campaign spec" in task

    def test_label_truncates(self):
        m = rm.ResearchMode(brief="a" * 200)
        assert len(m.label) <= 48


class TestPromptIndicator:
    def _ui(self):
        # ChatUI's constructor touches theme/config; build without running
        # __init__ and set only what _prompt_text reads.
        ui = ChatUI.__new__(ChatUI)
        ui.research_mode = None
        return ui

    def test_plain_prompt(self):
        assert self._ui()._prompt_text() == "➤ "

    def test_mode_prompt_carries_goal(self):
        ui = self._ui()
        ui.research_mode = rm.ResearchMode(brief="MOS >= 4.3, params < 10M")
        p = ui._prompt_text()
        assert p.startswith("⟳research·")
        assert "MOS >= 4.3" in p
        assert p.endswith("➤ ")


class TestPydanticAgent:
    """Regression: the real agent is a pydantic BaseModel with
    validate_assignment=True, so a bare attribute write fails with
    "no such attribute".  OnIt must accept mode writes via a private
    attribute plus property."""

    def test_mode_writes_on_pydantic_model(self):
        from pydantic import BaseModel, ConfigDict, PrivateAttr

        class _P(BaseModel):
            model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)
            status: str = "idle"
            _research_mode: object = PrivateAttr(default=None)

            @property
            def research_mode(self):
                return self._research_mode

            @research_mode.setter
            def research_mode(self, v):
                self._research_mode = v

        agent = _P()
        mode = rm.turn_on(agent, "UTMOSv2 >= 4.3, params < 1M, RTF < 1.0")
        assert rm.get(agent) is mode
        assert "UTMOSv2 >= 4.3" in mode.brief
        assert rm.turn_off(agent) is True
        assert rm.get(agent) is None
        # The mode must not leak into serialization.
        assert "research_mode" not in agent.model_dump()
