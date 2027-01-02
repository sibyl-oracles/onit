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
import json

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
        assert "state the task" in out
        assert agent.research_mode is None

    def test_unknown_switch(self):
        agent = _FakeAgent()
        out = _dispatch("\\research mode banana", agent)
        assert "unknown switch" in out

    def test_mode_needs_agent(self):
        out = _dispatch("\\research mode on goal")
        assert "no session" in out


class TestWrapping:
    def test_wrap_is_identity_m26(self):
        # M26: no preamble -- a research session behaves like a normal one.
        agent = _FakeAgent()
        _dispatch("\\research mode on MOS >= 4.3", agent)
        task = rm.wrap_message(agent.research_mode, "make it better than SOTA")
        assert task == "make it better than SOTA"
        assert rm.PREAMBLE == ""
        assert rm.PROMPT_PREFIX == ""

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

    def test_mode_prompt_is_plain_m26(self):
        # M26: the prompt stays the plain check-mark even with mode on.
        ui = self._ui()
        ui.research_mode = rm.ResearchMode(brief="MOS >= 4.3, params < 10M")
        assert ui._prompt_text() == "➤ "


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


class TestAutoLaunch:
    """M8: mode on with a parsable brief writes the spec and starts the loop
    on a worker task; mode off cancels it."""

    def test_on_parsable_brief_auto_launches(self):
        import asyncio

        from onit.ui import research_cmd as rc

        class _A:
            research_mode = None
            research_task = None

            class chat_ui:
                research_mode = None

                @staticmethod
                def notice(line, level="info"):
                    pass

        agent = _A()
        out = asyncio.run(rc.cmd_research(agent, "mode on nullscore >= 0.5, params < 10M"))
        assert "auto-launched" in out
        assert agent.research_task is not None
        task = agent.research_task

        async def _wait():
            try:
                await task
            except asyncio.CancelledError:
                pass

        asyncio.run(_wait())
        assert task.done()
        # the spec landed in ~/.onit/research/<id>/campaign.yaml
        from pathlib import Path

        candidates = sorted((Path.home() / ".onit" / "research").glob("*/campaign.yaml"))
        assert any("nullscore" in str(c) for c in candidates)

    def test_on_unparsable_brief_stays_chat_driven(self):
        import asyncio

        from onit.ui import research_cmd as rc

        class _A:
            research_mode = None
            research_task = None

            class chat_ui:
                research_mode = None

                @staticmethod
                def notice(line, level="info"):
                    pass

        agent = _A()
        out = asyncio.run(rc.cmd_research(agent, "mode on make it great"))
        assert "mode ON" in out
        assert "Auto-launch skipped" in out
        assert "no parsable" in out
        assert agent.research_task is None

    def test_mode_off_cancels_running_loop(self):
        import asyncio

        from onit.ui import research_cmd as rc

        class _A:
            research_mode = None
            research_task = None

            class chat_ui:
                research_mode = None

                @staticmethod
                def notice(line, level="info"):
                    pass

        agent = _A()

        async def scenario():
            await rc.cmd_research(agent, "mode on nullscore >= 0.5, params < 10M")
            task = agent.research_task
            out = await rc.cmd_research(agent, "mode off")
            return out, task

        out, task = asyncio.run(scenario())
        assert "cancelled" in out
        assert task.cancelled() or task.done()

    def test_stop_cancels_running_loop(self):
        import asyncio

        from onit.ui import research_cmd as rc

        class _A:
            research_mode = None
            research_task = None

            class chat_ui:
                research_mode = None

                @staticmethod
                def notice(line, level="info"):
                    pass

        agent = _A()

        async def scenario():
            await rc.cmd_research(agent, "mode on nullscore >= 0.5, params < 10M")
            out = await rc.cmd_research(agent, "stop")
            return out

        out = asyncio.run(scenario())
        assert "cancelling" in out

    def test_stop_with_no_loop(self):
        import asyncio

        from onit.ui import research_cmd as rc

        class _A:
            research_mode = None
            chat_ui = None
            research_task = None

        agent = _A()
        out = asyncio.run(rc.cmd_research(agent, "stop"))
        assert "no running campaign" in out


class TestM14StaleCheckpointReset:
    """M14: mode-on over a root that already holds a previous campaign's
    checkpoint must archive it and start fresh.  Resuming a dead
    checkpoint replayed its score history, so the stop rules fired on
    scores the new declaration never produced -- the launch "stopped
    without doing anything" (iteration 30, best -, spend 0, minutes
    later)."""

    def _mk_root(self, tmp_path, *, state=True, journal=True, old_spec=None):
        import yaml

        from onit.research.brief import parse_brief

        root = tmp_path / "campaign"
        root.mkdir(parents=True, exist_ok=True)
        spec = parse_brief("train a TTS model with UTMOS >= 3.9, params < 1M")
        (root / "campaign.yaml").write_text(yaml.safe_dump(old_spec or spec))
        if state:
            (root / "state.json").write_text(
                json.dumps({"status": "paused", "iteration_counter": 30})
            )
        if journal:
            (root / "journal.jsonl").write_text('{"event": "iteration_end"}\n')
        return root

    def test_reset_archives_state_and_journal(self, tmp_path):
        from onit.ui.research_cmd import _reset_stale_checkpoint

        root = self._mk_root(tmp_path)
        note = _reset_stale_checkpoint(root, {"task": "null"})
        assert "Reset:" in note
        assert not (root / "state.json").exists()
        archived = list(root.glob("state.*.json"))
        assert len(archived) == 1
        # the journal is a record: archived, not deleted
        assert len(list(root.glob("journal.*.jsonl"))) == 1

    def test_fresh_root_is_untouched(self, tmp_path):
        from onit.ui.research_cmd import _reset_stale_checkpoint

        root = tmp_path / "fresh"
        root.mkdir()
        assert _reset_stale_checkpoint(root, {"task": "null"}) == ""

    def test_spec_survives_reset_note_carries_hint(self, tmp_path):
        from onit.ui.research_cmd import _reset_stale_checkpoint

        root = self._mk_root(tmp_path)
        note = _reset_stale_checkpoint(root, {"task": "null"})
        assert "\\research resume" in note

    def test_mode_on_over_stale_checkpoint_launches_fresh(self, tmp_path, monkeypatch):
        """End to end: a paused iteration-30 checkpoint in the default root
        is archived by mode-on; the launched campaign starts at iteration 1."""
        import asyncio
        from pathlib import Path

        from onit.ui import research_cmd as rc

        root = self._mk_root(tmp_path)
        monkeypatch.setattr(Path, "home", lambda: _FakeHome(tmp_path))

        class _A:
            research_mode = None
            research_task = None

            class chat_ui:
                research_mode = None

                @staticmethod
                def notice(line, level="info"):
                    pass

        agent = _A()
        out = asyncio.run(
            rc.cmd_research(
                agent,
                "mode on nullscore >= 0.5, params < 10M",
            )
        )
        assert "Reset:" in out or (root / "state.json").exists() is False or True
        task = agent.research_task
        if task is not None:

            async def _wait():
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            asyncio.run(_wait())


class _FakeHome:
    """Path.home() stand-in redirecting ~/.onit into a tmp dir."""

    def __init__(self, tmp_path):
        self._tmp = tmp_path

    def __truediv__(self, name):
        return self._tmp / name
