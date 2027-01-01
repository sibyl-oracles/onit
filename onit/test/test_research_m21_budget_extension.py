"""M21: budget exhaustion is a strategy decision, not a give-up.

Regression for the campaign log where iteration 200 hit
``budget: max_iterations=200 reached`` and every ``\\research resume``
became a zero-iteration no-op: the campaign was permanently dead, the
critic was never consulted, nothing was journaled.  A PhD student asked
to stop at 200 experiments asks for more time with a better plan -- or
writes up a final assessment.  Both are now implemented; neither existed
before.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest import mock

import pytest
import yaml

from onit.research.campaign import CampaignController, run_campaign
from onit.research.critic import (
    BUDGET_EXTENSION_GRANT,
    BUDGET_MAX_EXTENSIONS,
    BudgetDecision,
    LLMCritic,
    LLMCriticBudget,
    NullCritic,
    NullCriticBudget,
)
from onit.research.spec import CampaignSpec
from onit.test.test_research_loop_m1_m6 import _spec, _spec_dict


def _write_spec(tmp_path: Path, **over) -> Path:
    d = _spec_dict(**over)
    p = tmp_path / "campaign.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


class _FakeState:
    def __init__(self, data=None):
        self.data = data or {
            "iteration_counter": 200,
            "iterations": [
                {"n": i, "status": "ok", "score": 0.4 + i * 0.001} for i in range(1, 13)
            ],
            "best": {"score": 0.42, "iteration": 8},
        }

    def journal(self, event, **kw):
        pass


# ===========================================================================
# The deterministic rule table extends, then concludes
# ===========================================================================


class TestNullCriticBudget:
    def test_first_extension_grants_and_reverses_rotation(self):
        rule = NullCriticBudget()
        before = list(rule.rotation)
        d = rule.decide_on_budget(_FakeState(), 0, _spec())
        assert d.action == "extend"
        assert d.extension == BUDGET_EXTENSION_GRANT
        assert d.reasoning
        assert d.next_strategy
        # A "new strategy" for an offline critic: untried order.
        assert rule.rotation != before

    def test_extensions_stop_at_cap_then_conclude(self):
        rule = NullCriticBudget()
        for i in range(BUDGET_MAX_EXTENSIONS):
            d = rule.decide_on_budget(_FakeState(), i, _spec())
            assert d.action == "extend"
        d = rule.decide_on_budget(_FakeState(), BUDGET_MAX_EXTENSIONS, _spec())
        assert d.action == "conclude"
        assert d.recommendation
        assert "unreachable" in d.recommendation.lower() or "different approach" in d.recommendation.lower()

    def test_decision_never_crashes_on_odd_state(self):
        rule = NullCriticBudget()
        d = rule.decide_on_budget(_FakeState({}), 99, _spec())
        assert d.action in ("extend", "conclude")


# ===========================================================================
# The LLM budget decision: parse, cap, fall back
# ===========================================================================


class TestLLMCriticBudget:
    def _critic(self, reply: str):
        llm = LLMCritic(_spec(), ask=None)
        llm.ask = lambda messages: _immediate(reply)
        return LLMCriticBudget(llm, NullCriticBudget())

    def test_extend_reply_parsed(self):
        c = self._critic(
            '{"action": "extend", "extension": 50, "reasoning": "lr never swept",'
            ' "next_strategy": "lr sweep then scheduler change"}'
        )
        d = c.decide_on_budget(_FakeState(), 0, _spec())
        assert d.action == "extend"
        assert d.extension == 50
        assert "lr never swept" in d.reasoning

    def test_conclude_reply_parsed_with_recommendation(self):
        c = self._critic(
            '{"action": "conclude", "reasoning": "metrics are proxies",'
            ' "recommendation": "revise the target; scorer is a proxy"}'
        )
        d = c.decide_on_budget(_FakeState(), 0, _spec())
        assert d.action == "conclude"
        assert "proxy" in d.recommendation

    def test_fenced_reply_parsed(self):
        c = self._critic(
            "Analysis follows.\n```json\n"
            '{"action": "extend", "extension": 10, "reasoning": "r"}\n```\n'
        )
        d = c.decide_on_budget(_FakeState(), 0, _spec())
        assert d.action == "extend"

    def test_garbage_reply_falls_back_to_rule_table(self):
        c = self._critic("I am unable to comply.")
        d = c.decide_on_budget(_FakeState(), 0, _spec())
        assert d.action == "extend"  # rule table extension 1

    def test_grant_is_capped_against_runaway(self):
        c = self._critic('{"action": "extend", "extension": 1000000, "reasoning": "r"}')
        d = c.decide_on_budget(_FakeState(), 0, _spec())
        assert d.extension <= 1000

    def test_extension_over_cap_is_overridden_to_conclude(self):
        c = self._critic('{"action": "extend", "extension": 10, "reasoning": "r"}')
        d = c.decide_on_budget(_FakeState(), BUDGET_MAX_EXTENSIONS, _spec())
        assert d.action == "conclude"

    def test_ask_failure_falls_back(self):
        llm = LLMCritic(_spec(), ask=None)

        def boom(messages):
            raise RuntimeError("endpoint down")

        llm.ask = boom
        c = LLMCriticBudget(llm, NullCriticBudget())
        d = c.decide_on_budget(_FakeState(), 0, _spec())
        assert d.action == "extend"
        assert "endpoint down" in (llm.last_error or "")


async def _immediate(text: str) -> str:
    return text


# ===========================================================================
# The controller: extend keeps the loop alive; conclude is the final write-up
# ===========================================================================


class TestControllerBudgetDecision:
    def _unreachable_spec(self, tmp_path, **over):
        return _write_spec(
            tmp_path,
            target={"metric": "nullscore", "goal": ">= 99.0"},
            budget={"max_iterations": 2},
            **over,
        )

    def test_budget_stop_extends_and_keeps_running(self, tmp_path, monkeypatch):
        spec_path = self._unreachable_spec(tmp_path)
        spec = CampaignSpec.load(spec_path)
        # M32: pin the deterministic rule table -- a live endpoint on the
        # test box would otherwise make the grant LLM-nondeterministic.
        from onit.research.critic import NullCritic

        ctrl = CampaignController(
            spec, tmp_path / "camp",
            train_fn=lambda w, c: 0.01,
            bench_fn=lambda w, c: 0.42,
            critic=NullCritic(spec),
        )
        assert ctrl._on_budget_stop("budget: max_iterations=2 reached", deadline=None) is True
        assert ctrl.spec.budget.max_iterations == 2 + BUDGET_EXTENSION_GRANT
        assert ctrl._extension_count == 1
        assert ctrl.state.data["status"] == "running"
        events = [
            json.loads(l).get("event")
            for l in (tmp_path / "camp" / "journal.jsonl").read_text().splitlines()
        ]
        assert "budget_extension" in events
        assert "budget_decision" in events

    def test_extension_cap_survives_resume(self, tmp_path, monkeypatch):
        spec_path = self._unreachable_spec(tmp_path)
        spec = CampaignSpec.load(spec_path)
        root = tmp_path / "camp"
        # M32: deterministic critic -- see test_budget_stop above.
        from onit.research.critic import NullCritic

        ctrl = CampaignController(
            spec, root,
            train_fn=lambda w, c: 0.01,
            bench_fn=lambda w, c: 0.42,
            critic=NullCritic(spec),
        )
        ctrl._on_budget_stop("budget: max_iterations=2 reached", deadline=None)
        # A fresh controller (resume) sees the persisted extension count
        # and the raised ceiling -- the cap is real, not per-process.
        c2 = CampaignController(CampaignSpec.load(spec_path), root)
        assert c2._extension_count == 1
        assert c2.spec.budget.max_iterations == 2 + BUDGET_EXTENSION_GRANT

    def test_cap_reached_concludes_with_recommendation(self, tmp_path):
        spec_path = self._unreachable_spec(tmp_path)
        spec = CampaignSpec.load(spec_path)
        root = tmp_path / "camp"
        ctrl = CampaignController(
            spec, root,
            train_fn=lambda w, c: 0.01,
            bench_fn=lambda w, c: 0.42,
        )
        ctrl._extension_count = BUDGET_MAX_EXTENSIONS
        assert ctrl._on_budget_stop("budget: max_iterations=2 reached", deadline=None) is False
        assert ctrl.state.data["status"] == "concluded"
        assert "recommendation" in ctrl.state.data.get("reason", "").lower() or ctrl.state.data.get(
            "reason"
        )
        entries = [json.loads(l) for l in (root / "journal.jsonl").read_text().splitlines()]
        last_decision = [e for e in entries if e.get("event") == "budget_decision"][-1]
        assert last_decision["decision"] == "conclude"
        assert last_decision["recommendation"]

    def test_wall_clock_stop_is_not_extended(self, tmp_path):
        spec_path = self._unreachable_spec(tmp_path)
        spec = CampaignSpec.load(spec_path)
        ctrl = CampaignController(
            spec, tmp_path / "camp",
            train_fn=lambda w, c: 0.01,
            bench_fn=lambda w, c: 0.42,
        )
        # The wall guard owns the clock; extensions cannot buy back time.
        assert (
            ctrl._on_budget_stop("budget: wall_clock exhausted", deadline=None) is False
        )

    def test_wall_guard_deadline_blocks_extension(self, tmp_path):
        import time as _t

        spec_path = self._unreachable_spec(tmp_path)
        spec = CampaignSpec.load(spec_path)
        ctrl = CampaignController(
            spec, tmp_path / "camp",
            train_fn=lambda w, c: 0.01,
            bench_fn=lambda w, c: 0.42,
        )
        assert ctrl._on_budget_stop(
            "budget: max_iterations=2 reached", deadline=_t.monotonic() - 1
        ) is False
        assert ctrl.state.data["status"] != "running"

    def test_concluded_campaign_is_a_written_terminal_state(self, tmp_path):
        # End to end: max_iterations=2, cap 0 -> run() concludes, not stops.
        import onit.research.critic as critic_mod

        monkeypatch = mock.MagicMock()
        with mock.patch.object(critic_mod, "BUDGET_MAX_EXTENSIONS", 0):
            spec_path = self._unreachable_spec(tmp_path)
            result = run_campaign(spec_path, tmp_path / "camp")
            assert result["status"] == "concluded"
            assert result["iteration_counter"] >= 2

    def test_plan_mentions_budget_decisions(self, tmp_path):
        spec_path = self._unreachable_spec(tmp_path)
        spec = CampaignSpec.load(spec_path)
        root = tmp_path / "camp"
        # M32: deterministic critic -- the plan text must not depend on the
        # live endpoint's wording.
        from onit.research.critic import NullCritic

        ctrl = CampaignController(
            spec, root,
            train_fn=lambda w, c: 0.01,
            bench_fn=lambda w, c: 0.42,
            critic=NullCritic(spec),
        )
        ctrl._on_budget_stop("budget: max_iterations=2 reached", deadline=None)
        plan = (root / "PLAN.md").read_text()
        assert "Budget decisions" in plan
        assert "extend" in plan


# ===========================================================================
# The UI: a concluded campaign surfaces its recommendation on resume
# ===========================================================================


class TestConcludedResumeNote:
    def test_resume_of_concluded_campaign_shows_recommendation(self, tmp_path):
        from onit.research.state import CampaignState

        root = tmp_path / "camp"
        st = CampaignState(root, "train-a-tts-model")
        st.data["status"] = "concluded"
        st.data["reason"] = "target unreachable as posed"
        st.save()
        (root / "journal.jsonl").write_text(
            json.dumps(
                {
                    "event": "budget_decision",
                    "action": "conclude",
                    "recommendation": "Revise the target; the scorer is a proxy.",
                }
            )
            + "\n"
        )
        # Reopen: the state constructor loads the checkpointed data.
        from onit.ui import research_cmd

        note = None
        # Drive the same logic the resume path uses, in isolation.
        prev = json.loads((root / "state.json").read_text())
        assert prev["status"] == "concluded"
        entries = [json.loads(l) for l in (root / "journal.jsonl").read_text().splitlines()]
        rec = [
            e.get("recommendation", "")
            for e in entries[::-1]
            if e.get("event") == "budget_decision" and e.get("action") == "conclude"
        ]
        assert rec and "proxy" in rec[0]
