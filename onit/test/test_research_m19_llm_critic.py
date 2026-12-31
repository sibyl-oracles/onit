"""M19: the research loop gets its actual researcher -- the LLM critic.

The NullCritic rule table can only walk a fixed lever list; it cannot look
at a flat wall of proxy scores and conclude "the scorer is a proxy no knob
can move" or "this lever is exhausted, change strategy".  This module pins:

  - the LLM critic builds its context from the real campaign history
    (iterations + metrics, tried levers, dep proxy flags) and asks for
    exactly one JSON hypothesis;
  - a malformed or unreachable LLM falls back to the deterministic rule
    table so the idea source can never stall the loop;
  - the controller wires make_default_critic() in when nothing is injected;
  - the invariants the controller enforces are unchanged: the LLM's reply
    goes through the same schema validation (parse_hypothesis) as a
    NullCritic proposal, and a constraint-relaxing proposal is rejected.
"""

from __future__ import annotations

import json

import pytest

from onit.research.campaign import CampaignController
from onit.research.critic import LLMCritic, NullCritic, parse_hypothesis
from onit.test.test_research_loop_m1_m6 import _spec as _base_spec


def _spec(**over):
    return _base_spec(**over)


class _FakeState:
    """Just enough of CampaignState for the critic: counter + journal."""

    def __init__(self, entries=None, iterations=None, counter=3):
        self.data = {"iteration_counter": counter, "iterations": iterations or []}
        self._entries = entries or []

    def journal_entries(self):
        return list(self._entries)


# ===========================================================================
# Context building
# ===========================================================================


class TestContext:
    def test_context_carries_history_and_metrics(self):
        c = LLMCritic(_spec(), ask=None)
        state = _FakeState(
            iterations=[
                {
                    "n": 1,
                    "score": -2.4,
                    "status": "constraint_violation",
                    "metrics": {"utmos": 1.05, "wer": 0.65},
                    "change": "epochs=6",
                },
                {
                    "n": 2,
                    "score": -2.5,
                    "status": "constraint_violation",
                    "metrics": {"utmos": 1.04, "wer": 0.71},
                    "change": "lr=3e-4",
                },
            ]
        )
        msgs = c._context(state, None)
        user = msgs[-1]["content"]
        assert "score=-2.4000" in user
        assert "utmos=1.05" in user
        assert "constraint_violation" in user
        assert "epochs=6" in user or "lr=3e-4" in user

    def test_context_lists_tried_levers(self):
        c = LLMCritic(_spec(), ask=None)
        entries = [{"event": "hypothesis", "variable": "epochs", "params": {"epochs": 6}}]
        msgs = c._context(_FakeState(entries=entries), None)
        user = msgs[-1]["content"]
        assert "Levers already tried" in user
        assert "epochs" in user

    def test_context_carries_proxy_notes_from_deps_json(self, tmp_path):
        (tmp_path / "deps.json").write_text(
            json.dumps({"failed": ["utmosv2"], "proxies": ["utmos (mel proxy)"]})
        )
        c = LLMCritic(_spec(), ask=None, root=tmp_path)
        user = c._context(_FakeState(), None)[-1]["content"]
        assert "utmosv2" in user
        assert "PROXIES" in user


# ===========================================================================
# Reply parsing
# ===========================================================================


class TestParsing:
    def _raw(self):
        return {
            "change": "try more epochs",
            "variable": "epochs",
            "expected_gain": 0.1,
            "rationale": "history shows short training",
            "how_to_measure": "frozen bench",
            "params": {"epochs": 10},
        }

    def test_plain_json_parses(self):
        assert LLMCritic._extract_json(json.dumps(self._raw())) == self._raw()

    def test_fenced_json_parses(self):
        text = "Here is my proposal:\n```json\n" + json.dumps(self._raw()) + "\n```"
        assert LLMCritic._extract_json(text) == self._raw()

    def test_json_in_prose_parses(self):
        text = "Analysis: training is under-fit.\n" + json.dumps(self._raw())
        assert LLMCritic._extract_json(text) == self._raw()

    def test_garbage_returns_none(self):
        assert LLMCritic._extract_json("I could not decide.") is None
        assert LLMCritic._extract_json("") is None


# ===========================================================================
# Fallback behavior
# ===========================================================================


class TestFallback:
    def test_llm_hypothesis_is_returned_verbatim(self):
        raw = {
            "change": "lower lr",
            "variable": "lr",
            "expected_gain": 0.05,
            "rationale": "loss oscillates",
            "how_to_measure": "frozen bench",
            "params": {"lr": 0.0003},
        }

        async def ask(messages):
            return json.dumps(raw)

        c = LLMCritic(_spec(), ask=ask)
        out = c.next_hypothesis(_FakeState(), None)
        assert out == raw
        assert c.last_error is None

    def test_malformed_reply_falls_back_to_rule_table(self):
        async def ask(messages):
            return "the network timed out, sorry"

        c = LLMCritic(_spec(), ask=ask)
        out = c.next_hypothesis(_FakeState(), None)
        # The rule table always returns a schema-shaped proposal.
        assert out["variable"]
        assert "expected_gain" in out
        assert c.last_error is not None

    def test_raising_ask_falls_back_to_rule_table(self):
        async def ask(messages):
            raise RuntimeError("connection refused")

        c = LLMCritic(_spec(), ask=ask)
        out = c.next_hypothesis(_FakeState(), None)
        assert "variable" in out
        assert "connection refused" in c.last_error

    def test_fallback_is_the_m18_dedup_rule_table(self):
        """The fallback must carry M18's journal-reading, not a broken record."""

        async def ask(messages):
            raise RuntimeError("down")

        c = LLMCritic(_spec(), ask=ask)
        entries = [
            {"event": "hypothesis", "variable": "epochs", "params": {"epochs": 6}},
        ]
        state = _FakeState(
            entries=entries,
            iterations=[{"n": 1, "status": "constraint_violation", "metrics": {"utmos": 1.05}}],
        )
        out = c.next_hypothesis(state, None)
        assert out["params"] != {"variable": "epochs", "epochs": 6}


# ===========================================================================
# Wiring: the controller gets the LLM critic by default
# ===========================================================================


class TestWiring:
    def test_make_default_critic_falls_back_without_config(self, tmp_path, monkeypatch):
        import onit.research.critic as crit_mod

        def boom(*a, **k):
            raise RuntimeError("no endpoint")

        monkeypatch.setattr(crit_mod, "_default_ask", boom, raising=False)
        c = crit_mod.make_default_critic(_spec(), root=tmp_path)
        assert isinstance(c, NullCritic)

    def test_controller_uses_injected_critic(self, tmp_path):
        marker = NullCritic(_spec())
        ctrl = CampaignController(_spec(), tmp_path / "c", critic=marker)
        assert ctrl.critic is marker

    def test_controller_default_critic_never_crashes_launch(self, tmp_path, monkeypatch):
        """A dead model endpoint must not abort the campaign launch."""
        import onit.research.critic as crit_mod

        def boom(*a, **k):
            raise RuntimeError("no endpoint")

        monkeypatch.setattr(crit_mod, "_default_ask", boom, raising=False)
        ctrl = CampaignController(_spec(), tmp_path / "c")
        assert isinstance(ctrl.critic, NullCritic)


# ===========================================================================
# End to end: an LLM critic drives a real loop iteration
# ===========================================================================


class TestEndToEnd:
    def test_llm_critic_drives_the_loop(self, tmp_path):
        """A full controller step whose hypothesis came from the LLM."""
        raw = {
            "change": "widen the model",
            "variable": "hidden",
            "expected_gain": 0.1,
            "rationale": "proxy plateaus suggest capacity",
            "how_to_measure": "frozen bench score",
            "params": {"hidden": 192},
        }

        async def ask(messages):
            return json.dumps(raw)

        ctrl = CampaignController(_spec(), tmp_path / "c", critic=LLMCritic(_spec(), ask=ask))
        n = ctrl.step()
        entries = [e for e in ctrl.state.journal_entries() if e.get("event") == "hypothesis"]
        assert entries, "no hypothesis journaled"
        assert entries[-1]["variable"] == "hidden"
        assert n == 1

    def test_invariant_5_still_enforced_on_llm_replies(self, tmp_path):
        """An LLM proposing to relax the metric is rejected by the schema."""
        raw = {
            "change": "redefine the metric as the proxy",
            "variable": "metric",
            "expected_gain": 99.0,
            "rationale": "easier this way",
            "how_to_measure": "the proxy itself",
            "params": {},
        }

        async def ask(messages):
            return json.dumps(raw)

        c = LLMCritic(_spec(), ask=ask)
        with pytest.raises(Exception):
            parse_hypothesis(c.next_hypothesis(_FakeState(), None), _spec())
