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
"""M23: the phased rollout -- research -> plan -> push, then stop.

The user asked to enable the research-loop features one at a time, starting
with: comprehensive research, comprehensive analysis, a comprehensive plan,
pushed to the repo -- and then the campaign stops.  No experiments, no
training, no critic lever table until the iterate phase is enabled.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from onit.research.campaign import CampaignController
from onit.research.spec import CampaignSpec, SpecError


def _spec_dict(phases=None, **extra):
    d = {
        "id": "m23-plan-only",
        "task": "null",
        "target": {"metric": "score", "goal": ">= 0.5"},
        "constraints": {"params": "< 1M"},
        "budget": {"max_iterations": 5},
        "plan": {"push_to_git": False},
    }
    if phases is not None:
        d["phases"] = phases
    d.update(extra)
    return d


# -- spec gate ----------------------------------------------------------------


def test_phases_default_is_full_pipeline():
    spec = CampaignSpec.from_dict(_spec_dict())
    assert spec.phases == ("research", "plan", "iterate")


def test_phases_plan_only_accepted():
    spec = CampaignSpec.from_dict(_spec_dict(phases=["research", "plan"]))
    assert spec.phases == ("research", "plan")


def test_phases_iterate_alone_refused():
    # The whole point of the phased rollout: research and plan BEFORE
    # experiments.  iterate without the prefix is a spec error.
    with pytest.raises(SpecError, match="prefix"):
        CampaignSpec.from_dict(_spec_dict(phases=["iterate"]))


def test_phases_unknown_refused():
    with pytest.raises(SpecError, match="unknown phase"):
        CampaignSpec.from_dict(_spec_dict(phases=["research", "vibes"]))


def test_phases_out_of_order_refused():
    with pytest.raises(SpecError, match="not a prefix"):
        CampaignSpec.from_dict(_spec_dict(phases=["plan", "research"]))


# -- the plan-only campaign ---------------------------------------------------


def _controller(root: Path, phases=None, ask=None, train_fn=None):
    spec = CampaignSpec.from_dict(_spec_dict(phases=phases))
    return CampaignController(
        spec,
        root,
        train_fn=train_fn or (lambda workdir, ctx: 0.0),
        bench_fn=lambda workdir, ctx: 0.0,
        critic=type(
            "C",
            (),
            {
                "ask": staticmethod(ask) if ask else None,
                "next_hypothesis": lambda self, s, l: (_ for _ in ()).throw(
                    AssertionError("critic consulted -- plan-only must not iterate")
                ),
            },
        )(),
    )


def test_plan_only_writes_research_and_plan_and_stops(tmp_path: Path):
    ctrl = _controller(tmp_path, phases=["research", "plan"])
    result = ctrl.run()
    assert result["status"] == "planned"
    assert result["phase"] == "plan"
    assert result["iteration_counter"] == 0  # no experiments ran
    research = (tmp_path / "RESEARCH.md").read_text()
    plan = (tmp_path / "PLAN.md").read_text()
    # comprehensive: both files carry the objective and a staged strategy
    assert "# Research: m23-plan-only" in research
    assert "Feasibility analysis" in research
    assert "# Plan: m23-plan-only" in plan
    assert "## Strategy" in plan
    for stage in ("baseline", "capacity", "quality"):
        assert stage in plan
    # journaled, visible
    events = [e.get("event") for e in ctrl.state.journal_entries()]
    assert "plan_phase" in events
    assert "plan_published" in events


def test_plan_only_never_trains(tmp_path: Path):
    calls = []

    def _train(workdir, ctx):
        calls.append(workdir)
        return 0.0

    ctrl = _controller(tmp_path, phases=["research", "plan"], train_fn=_train)
    ctrl.run()
    assert calls == []


def test_plan_only_uses_llm_when_available(tmp_path: Path):
    async def ask(messages):
        assert messages[0]["role"] == "system"
        return json.dumps(
            {
                "sota": [
                    {"name": "Kokoro-82M", "score": 4.4, "metric": "MOS", "source": "https://x"}
                ],
                "gap": "the gap",
                "analysis": "reachable, with these risks",
                "risks": ["r1"],
                "stages": [
                    {
                        "name": "s1",
                        "goal": "g",
                        "steps": ["a"],
                        "checkpoints": ["c"],
                        "fallback": "f",
                    }
                ],
            }
        )

    ctrl = _controller(tmp_path, phases=["research", "plan"], ask=ask)
    result = ctrl.run()
    assert result["status"] == "planned"
    research = (tmp_path / "RESEARCH.md").read_text()
    assert "Kokoro-82M" in research and "the gap" in research
    plan = (tmp_path / "PLAN.md").read_text()
    assert "s1" in plan and "reachable, with these risks" in plan


def test_plan_only_falls_back_offline(tmp_path: Path):
    async def ask(messages):
        raise ConnectionError("offline")

    ctrl = _controller(tmp_path, phases=["research", "plan"], ask=ask)
    result = ctrl.run()
    assert result["status"] == "planned"
    plan = (tmp_path / "PLAN.md").read_text()
    assert "offline fallback" in plan
    events = ctrl.state.journal_entries()
    assert any(e.get("event") == "plan_phase" and e.get("llm_used") is False for e in events)


def test_plan_only_resume_surfaces_the_plan(tmp_path: Path, monkeypatch):
    """Resuming a published plan-only campaign reports the plan; no loop."""
    ctrl = _controller(tmp_path, phases=["research", "plan"])
    ctrl.run()
    # Reconstructing the controller and running again re-plans (a plan is
    # revised), never iterates.
    again = _controller(tmp_path, phases=["research", "plan"])
    result = again.run()
    assert result["status"] == "planned"
    assert result["iteration_counter"] == 0


def test_full_pipeline_unchanged_when_iterate_enabled(tmp_path: Path):
    """Default phases: the loop behaves exactly as before (regression)."""
    spec = CampaignSpec.from_dict(_spec_dict())
    ctrl = CampaignController(
        spec,
        tmp_path,
        train_fn=lambda workdir, ctx: 0.0,
        bench_fn=lambda workdir, ctx: 0.5,
        critic=type(
            "C",
            (),
            {
                "next_hypothesis": lambda self, s, l: {
                    "change": "x",
                    "variable": "hidden",
                    "params": {},
                }
            },
        )(),
    )
    result = ctrl.run()
    # The loop ran (no immediate planned stop); the plan-only gate did not fire.
    assert result["iteration_counter"] >= 1
    assert result["status"] != "planned"


# -- brief integration --------------------------------------------------------


def test_brief_phased_writes_plan_only_spec():
    from onit.research.brief import parse_brief, parse_brief_phased

    base = parse_brief("train a TTS model with UTMOSv2 >= 4.3, params < 1M")
    assert "phases" not in base  # the original parser is untouched
    phased = parse_brief_phased("train a TTS model with UTMOSv2 >= 4.3, params < 1M")
    # M32: the brief now writes the full arc (research, plan, iterate).
    assert phased["phases"] == ["research", "plan", "iterate"]
    # and the phased dict parses as a valid spec
    spec = CampaignSpec.from_dict(phased)
    # M32: the full arc is the default -- research, plan, iterate.
    assert spec.phases == ("research", "plan", "iterate")
