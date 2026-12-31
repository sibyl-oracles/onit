"""M22: a journaled non-scalar hypothesis param must not crash the loop.

The campaign failed with ``TypeError: unhashable type: 'list'`` when an
LLM critic proposed a sweep param (``{"hidden": [64, 96]}``): the value
passed intake, was journaled, and the next resume crashed in
``NullCritic._tried_pairs`` while building the dedup set.  Three layers
pin the fix:

1. ``parse_hypothesis`` rejects list/dict param values at intake.
2. ``_tried_pairs`` canonicalizes non-scalar values to their JSON text.
3. A poisoned journal cannot take the controller down.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from onit.research.critic import NullCritic, parse_hypothesis
from onit.research.spec import CampaignSpec, SpecError


SPEC = CampaignSpec(id="m22", task="t", metric="m", goal="g")


class _State:
    """Minimal state stub exposing journaled entries."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.data = {"iteration_counter": 1, "iterations": []}
        self._entries = entries

    def journal_entries(self):
        return self._entries


def _hyp(**params):
    raw = {
        "change": "widen",
        "variable": "hidden",
        "expected_gain": 0.1,
        "rationale": "more capacity",
        "how_to_measure": "utmos",
    }
    raw.update({"params": params} if params else {})
    return raw


# 1. intake gate -----------------------------------------------------------


def test_parse_hypothesis_rejects_list_param():
    with pytest.raises(SpecError, match="hidden"):
        parse_hypothesis(_hyp(hidden=[64, 96]), SPEC)


def test_parse_hypothesis_rejects_dict_param():
    with pytest.raises(SpecError, match="schedule"):
        parse_hypothesis(_hyp(schedule={"warmup": 100}), SPEC)


def test_parse_hypothesis_rejects_non_mapping_params():
    with pytest.raises(SpecError, match="mapping"):
        parse_hypothesis(_hyp(**{}) | {"params": [1, 2]}, SPEC)


def test_parse_hypothesis_accepts_scalar_params():
    h = parse_hypothesis(_hyp(hidden=192), SPEC)
    assert h.params == {"hidden": 192}


# 2. journal canonicalization ---------------------------------------------


def test_tried_pairs_survives_list_param_in_journal():
    state = _State(
        [{"event": "hypothesis", "variable": "hidden", "params": {"hidden": [64, 96]}}]
    )
    pairs = NullCritic._tried_pairs(state)
    assert pairs == {("hidden", (("hidden", "[64, 96]"),))}


def test_tried_pairs_survives_non_json_value():
    state = _State(
        [{"event": "hypothesis", "variable": "lr", "params": {"lr": {1, 2}}}]
    )
    # {1,2} is neither hashable in a tuple nor json.dumps-able without
    # default=str; _canon_value falls back to str() -- and even if the
    # canonical tuple still cannot hash, the try/except skips the entry.
    assert isinstance(NullCritic._tried_pairs(state), set)


def test_tried_pairs_scalar_dedup_still_effective():
    state = _State(
        [
            {"event": "hypothesis", "variable": "hidden", "params": {"hidden": 192}},
        ]
    )
    pairs = NullCritic._tried_pairs(state)
    assert pairs == {("hidden", (("hidden", 192),))}


# 3. end-to-end: controller resumes past a poisoned journal ----------------


def test_next_hypothesis_runs_after_poisoned_journal():
    critic = NullCritic(SPEC)
    state = _State(
        [
            {"event": "hypothesis", "variable": "hidden", "params": {"hidden": [64, 96]}},
        ]
    )
    hypothesis = critic.next_hypothesis(state, ledger=None)
    assert hypothesis["variable"] in {"epochs", "hidden", "lr"}
    assert isinstance(hypothesis["params"], dict)


def test_canon_value_json_text_is_stable():
    from onit.research.critic import _canon_value

    assert _canon_value([64, 96]) == json.dumps([64, 96])
    assert _canon_value(192) == 192
    assert _canon_value("adamw") == "adamw"
