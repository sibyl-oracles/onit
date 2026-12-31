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

    # Levers keyed to constraint metrics (M10, M10.2).  When an iteration
    # violates e.g. utmos/wer, the next proposal prefers one of these so the
    # search steers back inside the feasible region instead of rotating
    # blindly.  Each lever maps to a variable the tts-ljspeech train
    # callable actually consumes (hidden / epochs / lr); proposing knobs the
    # trainer ignores is how the loop spun 15 iterations with a frozen
    # utmos=2.3643 and no progress.
    VIOLATION_LEVERS = [
        ("utmos", "quality: more training epochs", 0.08, {"epochs": 6}),
        ("wer", "intelligibility: wider acoustic model", 0.06, {"hidden": 192}),
        ("rtf", "speed: narrower acoustic model", 0.04, {"hidden": 96}),
        ("params_m", "size: narrower acoustic model", 0.01, {"hidden": 96}),
    ]

    def __init__(self, spec: CampaignSpec, rotation: list[tuple[str, str, float]] | None = None):
        self.spec = spec
        self.rotation = rotation or list(self.ROTATION)

    def next_hypothesis(self, state: Any, ledger: Any) -> dict[str, Any]:
        n = state.data["iteration_counter"]
        # M10: when the controller marks a constraint as violated, prefer a
        # lever that plausibly attacks it instead of blind rotation.  The
        # lever is still ONE variable (invariant 1) and the constraints are
        # not relaxed (invariant 5) -- only the proposal order changes.
        violated = []
        try:
            prev = state.data["iterations"][-1]
            if prev.get("status") == "constraint_violation" and prev.get("metrics"):
                violated = sorted(prev["metrics"])
        except (IndexError, KeyError, TypeError):
            violated = []
        if violated:
            lever = None
            for variable, change, gain, extra in self.VIOLATION_LEVERS:
                if not any(v in variable or variable in v for v in violated):
                    continue
                lever = (variable, change, gain, extra)
                break
            if lever is not None:
                variable, change, gain, extra = lever
                proposal_params: dict[str, Any] = {"variable": variable, **extra}
            else:
                variable, change, gain, extra = self.rotation[n % len(self.rotation)]
                proposal_params = {"variable": variable, **extra}
        else:
            variable, change, gain, extra = self.rotation[n % len(self.rotation)]
            proposal_params = {"variable": variable, **extra}
        reason = (
            f"rule table: {variable} targets the violated constraint"
            if violated
            else f"rule table: {variable} is the next untried lever"
        )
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
