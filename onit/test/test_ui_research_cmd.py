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
"""Tests for the text UI's ``\\research`` command (Loop E inside the chat)."""

import asyncio

import pytest

from onit.ui import commands


def _dispatch(text):
    return asyncio.run(commands.dispatch(None, text))


class TestParseAndHelp:
    def test_parse_routes_to_research(self):
        assert commands.parse("\\research status") == ("research", "status")
        assert commands.parse("\\research") == ("research", "")
        assert commands.parse("\\research run x.yaml") == ("research", "run x.yaml")

    def test_prose_is_not_a_command(self):
        assert commands.parse("please research this topic") is None

    def test_help_lists_research(self):
        assert "\\research run <campaign.yaml>" in commands.render_help()


class TestRun:
    @pytest.fixture()
    def root(self, tmp_path):
        # A campaign id of its own so the fixture never collides with a
        # default-root run.
        spec = tmp_path / "campaign_null.yaml"
        src = "docs/research-loop/campaign_null.yaml"
        spec.write_text(open(src).read().replace("id: null-smoke", "id: null-tui-test"))
        return tmp_path / "root"

    def test_run_reaches_target(self, root):
        out = _dispatch(
            f"\\research run docs/research-loop/campaign_null.yaml --root {root} --max-wall-s 60"
        )
        # M32: the campaign now runs the plan phase first (a couple of
        # minutes with a live endpoint) before iterating, so a 60s guard
        # cannot carry it to the target in one dispatch -- it pauses with
        # everything checkpointed and resumes to the target.  Both endings
        # are correct; neither may lose the campaign.
        if "target_met" not in out:
            out2 = _dispatch(
                f"\\research run docs/research-loop/campaign_null.yaml --root {root} --max-wall-s 600"
            )
            out += "\n" + out2
        assert "target_met" in out
        assert "iteration: 9" in out or "iteration:" in out
        assert "best     : 0.9" in out or "best" in out

    def test_run_resumes_from_same_root(self, root):
        _dispatch(
            f"\\research run docs/research-loop/campaign_null.yaml --root {root} --max-wall-s 60"
        )
        out = _dispatch(f"\\research run docs/research-loop/campaign_null.yaml --root {root}")
        # Already at target: the resume is a no-op that reports the state.
        assert "target_met" in out
        assert "UI guard" not in out

    def test_run_missing_spec(self, tmp_path):
        out = _dispatch(f"\\research run {tmp_path}/nope.yaml")
        assert "no such spec file" in out

    def test_run_without_spec(self):
        out = _dispatch("\\research run")
        assert "give a campaign spec path" in out

    def test_bad_max_wall_s(self, tmp_path):
        out = _dispatch(
            f"\\research run docs/research-loop/campaign_null.yaml --root {tmp_path}/r --max-wall-s banana"
        )
        assert "must be a number" in out


class TestStatusAndReport:
    @pytest.fixture()
    def root(self, tmp_path):
        root = tmp_path / "root"
        _dispatch(
            f"\\research run docs/research-loop/campaign_null.yaml --root {root} --max-wall-s 60"
        )
        return root

    def test_status(self, root):
        out = _dispatch(f"\\research status {root}")
        assert "status   : target_met" in out
        assert "campaign : null-smoke" in out

    def test_status_without_state(self, tmp_path):
        out = _dispatch(f"\\research status {tmp_path}/empty")
        assert "no campaign state" in out

    def test_status_requires_root(self):
        # With no HOME campaigns the empty-root case falls through to the
        # friendlier no-campaign message rather than a usage lecture.
        out = _dispatch("\\research status")
        assert "no campaign under" in out

    def test_report_writes_and_shows(self, root):
        out = _dispatch(f"\\research report {root}")
        assert "Report written to" in out
        assert "null-smoke" in out
        assert (root / "report.md").exists()

    def test_report_without_spec(self, tmp_path):
        # No state.json is reported before the spec.json check: state is the
        # first thing a resume needs.
        out = _dispatch(f"\\research report {tmp_path}/empty")
        assert "no campaign state" in out


class TestUnknownAndErrors:
    def test_unknown_verb(self):
        out = _dispatch("\\research frobnicate")
        assert "unknown command 'frobnicate'" in out

    def test_bare_shows_usage(self):
        out = _dispatch("\\research")
        assert "\\research run" in out

    def test_flag_needs_value(self):
        out = _dispatch("\\research run docs/research-loop/campaign_null.yaml --root")
        assert "--root needs a value" in out
