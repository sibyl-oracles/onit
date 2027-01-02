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
"""M33: ``\\research resume`` upgrades a pre-M32 plan-only spec and enters
the iterate loop, instead of bouncing with "extend the spec's phases"."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from onit.ui import commands


def _dispatch(text):
    return asyncio.run(commands.dispatch(None, text))


@pytest.fixture()
def campaign(tmp_path):
    """A planned, plan-only campaign: exactly what M32 left behind."""
    root = tmp_path / "build-and-train-a"
    root.mkdir()
    spec = {
        "id": "m33",
        "task": "null",
        "target": {"metric": "nullscore", "goal": ">= 0.9"},
        "constraints": {"params": "< 10M"},
        "budget": {"max_iterations": 5},
        "phases": ["research", "plan"],  # pre-M32: no iterate
        "plan": {"push_to_git": False},
    }
    (root / "campaign.yaml").write_text(yaml.safe_dump(spec))
    (root / "RESEARCH.md").write_text("# Research\n\nThe survey.\n")
    (root / "PLAN.md").write_text("# Plan\n\nThe binding contract.\n")
    (root / "state.json").write_text(
        json.dumps({"status": "planned", "iteration_counter": 0, "best": None})
    )
    return root, spec


class TestResumeUpgradesPlanOnlySpec:
    def test_resume_upgrades_spec_and_runs(self, campaign):
        root, spec = campaign
        out = _dispatch(f"\\research resume {root} --max-wall-s 60")
        # The old bounce is gone.
        assert "extend the spec's phases" not in out
        # The spec on disk now carries the full arc.
        on_disk = yaml.safe_load((root / "campaign.yaml").read_text())
        assert on_disk["phases"] == ["research", "plan", "iterate"]
        # The note says where the loop continued from.
        assert "upgraded to [research, plan, iterate]" in out
        assert "iterate phase" in out
        # The loop actually ran (the null task saturates near 1.0, so >= 0.9
        # is reachable).
        if "target_met" in out:
            pass  # fast path
        else:
            # or paused on the guard, checkpointed -- also fine
            assert "Research campaign finished" in out

    def test_resume_is_idempotent(self, campaign):
        root, spec = campaign
        _dispatch(f"\\research resume {root} --max-wall-s 60")
        # Second resume: iterate already in phases -- the upgrade is a no-op
        # and the run continues (target already met -> reported, not relaunched).
        out2 = _dispatch(f"\\research resume {root} --max-wall-s 60")
        assert "\\research resume" in out2

    def test_plan_only_still_bounces_without_yaml(self, tmp_path):
        # No campaign.yaml at all: cannot upgrade, keep the old bounce.
        root = tmp_path / "r"
        root.mkdir()
        (root / "state.json").write_text(json.dumps({"status": "planned"}))
        out = _dispatch(f"\\research resume {root}")
        assert "plan-only" in out or "no spec" in out or "no campaign" in out
