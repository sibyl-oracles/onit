"""Design agent (plan 6.3, M2): propose the next single change.

The critic is the *idea source* of the loop, never the judge.  It reads the
ledger, the SOTA headroom and the last iteration's failure modes, and emits
exactly one ranked hypothesis per iteration.  It may not:
  - relax constraints or redefine the metric (invariant 5, enforced in
    ``onit.research.spec.validate_hypothesis``);
  - change more than one variable per iteration (invariant 1, enforced here);
  - score itself (invariant 2: the frozen bench produces the number).

The default critic is deterministic and offline: a ranked rule table that
reads the campaign state.  An LLM critic plugs in as a callable that returns
the same schema and is validated identically -- the controller cannot tell
the difference, which is the point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from onit.research.spec import CampaignSpec, validate_hypothesis, SpecError


@dataclass
class Hypothesis:
    """One proposed change.  Schema is fixed; the controller validates it."""

    change: str  # human-readable description of the ONE variable
    variable: str  # machine name of the variable, e.g. "lr_schedule"
    expected_gain: float  # predicted score delta, must be numeric
    rationale: str
    how_to_measure: str  # how the frozen bench will measure it
    params: dict[str, Any]  # arguments the runner understands

    def as_dict(self) -> dict[str, Any]:
        return {
            "change": self.change,
            "variable": self.variable,
            "expected_gain": self.expected_gain,
            "rationale": self.rationale,
            "how_to_measure": self.how_to_measure,
            "params": self.params,
        }


REQUIRED_KEYS = ("change", "variable", "expected_gain", "rationale", "how_to_measure")


def parse_hypothesis(raw: dict[str, Any], spec: CampaignSpec) -> Hypothesis:
    """Validate a critic's proposal against the fixed schema.

    Raises SpecError naming the first problem -- the controller journals the
    rejection and re-asks the critic rather than proceeding on a malformed
    proposal (plan 6.2).
    """
    if not isinstance(raw, dict):
        raise SpecError("hypothesis must be a mapping")
    for key in REQUIRED_KEYS:
        if key not in raw or raw[key] in (None, ""):
            raise SpecError(f"hypothesis.{key}: missing")
    try:
        gain = float(raw["expected_gain"])
    except (TypeError, ValueError):
        raise SpecError(f"hypothesis.expected_gain: must be a number, got {raw['expected_gain']!r}")
    if gain != gain or gain in (float("inf"), float("-inf")):
        raise SpecError("hypothesis.expected_gain: must be finite")
    text = " ".join(str(raw.get(k, "")).lower() for k in ("change", "rationale", "how_to_measure"))
    # invariant 5 lives in spec.validate_hypothesis; run it on the proposal.
    validate_hypothesis(
        {
            "change": raw.get("change", ""),
            "rationale": raw.get("rationale", ""),
            "expected_gain": gain,
            "cost": raw.get("cost", "unknown"),
            "risk_of_regression": raw.get("risk_of_regression", "unknown"),
            "how_to_measure": raw.get("how_to_measure", ""),
        },
        spec,
    )
    return Hypothesis(
        change=str(raw["change"]),
        variable=str(raw["variable"]),
        expected_gain=gain,
        rationale=str(raw["rationale"]),
        how_to_measure=str(raw["how_to_measure"]),
        params=raw.get("params") or {},
    )


class NullCritic:
    """Deterministic, offline critic: a ranked rule table.

    It proposes the highest-priority untried variable from a rotation, with
    the one-variable invariant respected by construction (one rule = one
    variable).  Good enough to drive the loop end to end and to test the
    controller; the LLM critic replaces its ``next_hypothesis`` only.
    """

    ROTATION = [
        # M12: every lever maps to a knob the tts-ljspeech trainer actually
        # consumes (epochs / hidden / lr).  The previous rotation proposed
        # lr_schedule / data_mix / depth / distillation / quantization --
        # variables the trainer silently ignores, so "one change per
        # iteration" changed nothing and every iteration measured the same
        # default model.
        ("epochs", "more training epochs (3 -> 8)", 0.05, {"epochs": 8}),
        ("hidden", "wider acoustic model (128 -> 192)", 0.04, {"hidden": 192}),
        ("lr", "lower learning rate (1e-3 -> 3e-4)", 0.02, {"lr": 3e-4}),
        ("epochs", "longer training (8 -> 16)", 0.03, {"epochs": 16}),
        ("hidden", "narrower, faster model (128 -> 96)", 0.01, {"hidden": 96}),
    ]

    # Levers keyed to constraint metrics (M10, M10.2), extended (M18) with a
    # second lever per metric: when the first lever for a violated metric has
    # already been tried, the critic advances to the next one instead of
    # re-proposing the identical change forever.
    VIOLATION_LEVERS = [
        ("utmos", "quality: more training epochs", 0.08, {"epochs": 6}),
        ("utmos", "quality: lower learning rate", 0.03, {"lr": 3e-4}),
        ("wer", "intelligibility: wider acoustic model", 0.06, {"hidden": 192}),
        ("wer", "intelligibility: longer training", 0.04, {"epochs": 10}),
        ("rtf", "speed: narrower acoustic model", 0.04, {"hidden": 96}),
        ("params_m", "size: narrower acoustic model", 0.01, {"hidden": 96}),
    ]

    def __init__(self, spec: CampaignSpec, rotation: list[tuple[str, str, float]] | None = None):
        self.spec = spec
        self.rotation = rotation or list(self.ROTATION)

    @staticmethod
    def _tried_pairs(state: Any) -> set[tuple[str, tuple]]:
        """(variable, params) pairs the journal says were already proposed.

        The controller journals every accepted hypothesis with its variable
        and params; reading that history back is what makes the rule table a
        critic instead of a broken record (M18).  The ``violated`` key the
        controller injects is feedback metadata, not part of the lever.
        """
        tried: set[tuple[str, tuple]] = set()
        entries: list[dict[str, Any]] = []
        getter = getattr(state, "journal_entries", None)
        if callable(getter):
            try:
                entries = getter() or []
            except Exception:
                entries = []
        for e in entries:
            if not isinstance(e, dict) or e.get("event") != "hypothesis":
                continue
            variable = e.get("variable")
            params = e.get("params")
            if not isinstance(params, dict):
                params = {}
            canon = tuple(
                sorted((k, v) for k, v in params.items() if k not in ("violated", "variable"))
            )
            tried.add((str(variable), canon))
        return tried

    def _pick(self, candidates, tried, fallback_index: int):
        """First untried candidate; None when every candidate was tried."""
        for variable, change, gain, extra in candidates:
            # The journaled params carry a redundant "variable" key the
            # lever extras do not; strip it so both sides canonicalize alike.
            canon = tuple(sorted((k, v) for k, v in extra.items() if k != "variable"))
            if (variable, canon) in tried:
                continue
            return variable, change, gain, extra
        # Everything on this axis was tried: fall back to the plain rotation
        # position so the proposal still varies with the iteration count.
        variable, change, gain, extra = self.rotation[fallback_index % len(self.rotation)]
        return variable, change, gain, extra

    def next_hypothesis(self, state: Any, ledger: Any) -> dict[str, Any]:
        n = state.data["iteration_counter"]
        tried = self._tried_pairs(state)
        # M10/M18: when the controller marks a constraint as violated, prefer
        # a lever that plausibly attacks it -- but never one this exact lever
        # already tried (M18: the old critic re-proposed the first matching
        # lever every iteration, so the loop measured the same model forever).
        # The lever is still ONE variable (invariant 1) and the constraints
        # are not relaxed (invariant 5) -- only the proposal order changes.
        violated = []
        try:
            prev = state.data["iterations"][-1]
            if prev.get("status") == "constraint_violation" and prev.get("metrics"):
                violated = sorted(prev["metrics"])
        except (IndexError, KeyError, TypeError):
            violated = []
        fresh_axis = False
        lever = None
        if violated:
            matching = [
                lev
                for lev in self.VIOLATION_LEVERS
                if any(v in lev[0] or lev[0] in v for v in violated)
            ]
            if matching:
                lever = self._pick(matching, tried, n)
                fresh_axis = lever in matching
        if lever is None:
            # Blind rotation, but skipping levers the journal already tried
            # so a paused/resumed campaign does not re-walk the same axis.
            ordered = list(self.rotation[n % len(self.rotation) :]) + list(
                self.rotation[: n % len(self.rotation)]
            )
            picked = self._pick(ordered, tried, n)
            lever = picked
        variable, change, gain, extra = lever
        proposal_params: dict[str, Any] = {"variable": variable, **extra}
        if fresh_axis:
            reason = (
                f"rule table: {variable} targets the violated constraint"
                " (untried lever from the journal history)"
            )
        else:
            reason = f"rule table: {variable} is the next untried lever"
        return {
            "change": f"iteration {n + 1}: {change} ({variable})",
            "variable": variable,
            "expected_gain": gain,
            "rationale": reason,
            "cost": "low",
            "risk_of_regression": "low",
            "how_to_measure": f"frozen bench {self.spec.metric}",
            "params": proposal_params,
        }
