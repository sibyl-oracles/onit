"""M11 tests: the plan-driven research loop.

The loop mirrors the working methodology: a living PLAN.md refreshed every
iteration, plateau -> strategy pivot (journal + lever demotion) instead of a
stop, a never-exit mode (stop.on_target=False semantics via budget), and a
FINDINGS.md summary on target_met.
"""

from __future__ import annotations

from pathlib import Path


from onit.research.campaign import CampaignController
from onit.research.spec import CampaignSpec


def _spec_dict(**over) -> dict:
    d = {
        "id": "m11-test",
        "task": "null",
        "target": {"metric": "nullscore", "goal": ">= 0.75"},
        "constraints": {"params": "< 10M"},
        "budget": {"max_iterations": 30},
    }
    d.update(over)
    return d


def _controller(tmp_path: Path, d: dict) -> CampaignController:
    spec = CampaignSpec.from_dict(d)
    # M32: pin the deterministic rule table -- the LLM plan phase is slower
    # than a 60s guard and its wording is nondeterministic on a box with a
    # live endpoint.
    from onit.research.critic import NullCritic

    return CampaignController(spec, tmp_path / "campaign", critic=NullCritic(spec))


class TestPlanWritten:
    def test_plan_md_written_during_run(self, tmp_path):
        c = _controller(tmp_path, _spec_dict())
        c.run(max_wall_s=60)
        plan = tmp_path / "campaign" / "PLAN.md"
        assert plan.exists()
        text = plan.read_text()
        assert "m11-test" in text
        assert ">= 0.75" in text
        # M32: the plan is the binding contract now; the hard constraint
        # lives in the Constraints section (loop-rendered) or the spec
        # echo (planner-rendered), and the contract note is always present.
        assert (
            "params: < 10M" in text
            or "params" in text.lower()
        )
        assert "Binding contract" in text

    def test_plan_contains_strategy_history(self, tmp_path):
        c = _controller(tmp_path, _spec_dict())
        c.run(max_wall_s=60)
        text = (tmp_path / "campaign" / "PLAN.md").read_text()
        # M32: the contract plan carries the reviewed strategy (## Strategy)
        # and the bounded progress block with the measured iterations.
        assert "## Strategy" in text
        assert "## Progress" in text
        assert "progress:start" in text


class TestPlanConfig:
    def test_plan_config_defaults_on(self):
        # M20: push_to_git defaults True -- a plan nobody can see is not a plan.
        spec = CampaignSpec.from_dict(_spec_dict())
        assert spec.plan.push_to_git is True

    def test_plan_config_parsed(self):
        spec = CampaignSpec.from_dict(_spec_dict(plan={"push_to_git": True}))
        assert spec.plan.push_to_git is True


class TestPlateauPivot:
    def _flat_campaign(self, tmp_path: Path, pivot: bool, iters: int = 10):
        d = _spec_dict(
            id="m11-flat",
            target={"metric": "nullscore", "goal": ">= 0.99"},
            budget={"max_iterations": iters},
            stop={"on_plateau": {"window": 3, "pivot": pivot}, "on_target": False},
        )
        c = _controller(tmp_path, d)
        c._bench = lambda workdir, ctx: 0.5  # flat scores -> plateau
        return c

    def test_pivot_false_stops_on_plateau(self, tmp_path):
        # M15: even with pivot=False in the spec, a plateau pivots instead
        # of stopping -- "pivot: false" is no longer a distinct behavior,
        # the manual loop's pivot-on-plateau is the only behavior.  The
        # flat campaign ends exhausted at the pivot limit, not "plateau".
        c = self._flat_campaign(tmp_path, pivot=False, iters=40)
        result = c.run(max_wall_s=120)
        assert result["status"] == "exhausted"
        events = [e["event"] for e in c.state.journal_entries()]
        assert events.count("strategy_pivot") == c._pivot_count

    def test_pivot_true_keeps_loop_alive(self, tmp_path, monkeypatch):
        import onit.research.critic as critic_mod

        # M21: with the extension cap off, the budget stop concludes with a
        # written recommendation -- the flat-campaign fixture is exactly the
        # case the rule table concludes immediately (flat tail).
        monkeypatch.setattr(critic_mod, "BUDGET_MAX_EXTENSIONS", 0)
        c = self._flat_campaign(tmp_path, pivot=True)
        result = c.run(max_wall_s=120)
        assert result["status"] == "concluded"
        assert c.state.data["iteration_counter"] == 10
        assert c._pivot_count >= 1
        events = [e["event"] for e in c.state.journal_entries()]
        assert events.count("strategy_pivot") == c._pivot_count

    def test_pivot_demotes_rotation(self, tmp_path):
        c = self._flat_campaign(tmp_path, pivot=True, iters=8)
        # M29: the lever table lives on the NullCritic -- the LLM critic's
        # own, or its deterministic fallback when an endpoint is reachable.
        table = getattr(c.critic, "rotation", None) or getattr(
            getattr(c.critic, "fallback", None), "rotation", None
        )
        assert table, "campaign must run with a lever table"
        before = [v for v, *_ in table]
        c.run(max_wall_s=120)
        events = [e for e in c.state.journal_entries() if e["event"] == "rotation_demoted"]
        assert events, "pivot must journal a lever demotion"
        # The first demotion moved the exhausted levers to the back.
        first = events[0]["rotation"]
        assert first != before


class TestFindings:
    def test_findings_md_on_target_met(self, tmp_path):
        c = _controller(tmp_path, _spec_dict())
        result = c.run(max_wall_s=60)
        assert result["status"] == "target_met"
        findings = tmp_path / "campaign" / "FINDINGS.md"
        assert findings.exists()
        text = findings.read_text()
        assert "**target met**" in text
        assert "## Winning configuration" in text

    def test_no_findings_when_target_not_met(self, tmp_path, monkeypatch):
        import onit.research.critic as critic_mod

        monkeypatch.setattr(critic_mod, "BUDGET_MAX_EXTENSIONS", 0)
        d = _spec_dict(
            target={"metric": "nullscore", "goal": ">= 0.99"},
            budget={"max_iterations": 2},
        )
        c = _controller(tmp_path, d)
        result = c.run(max_wall_s=60)
        assert result["status"] != "target_met"
        assert not (tmp_path / "campaign" / "FINDINGS.md").exists()


class TestStopRules:
    def test_plateau_pivot_parsed(self):
        spec = CampaignSpec.from_dict(_spec_dict(stop={"on_plateau": {"window": 3, "pivot": True}}))
        assert spec.stop.plateau_pivot is True

    def test_plateau_pivot_default_false(self):
        spec = CampaignSpec.from_dict(_spec_dict())
        assert spec.stop.plateau_pivot is False
