"""Campaign spec: campaign.yaml schema + validation.

The user pins the target; onit never relaxes it silently.  Validation rejects
specs without a numeric ``target.metric``, a parsable ``target.goal`` and at
least one hard constraint -- those three make the loop well-posed.

Every parse error message names the offending key so a user can fix the file
without reading this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Goal strings: ">= 4.3", "<= 1.0", "> 0.5", "< 1.0", "== 0.9"
_GOAL_RE = re.compile(r"^(>=|<=|>|<|==)\s*(-?\d+(?:\.\d+)?)\s*(%|M|m)?$")

_OPS = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
    "==": lambda a, b: a == b,
}


class SpecError(ValueError):
    """The campaign spec is not well-posed.  Message names the offending key."""


@dataclass
class Goal:
    op: str
    value: float

    def met(self, score: float) -> bool:
        return _OPS[self.op](round(score, 6), self.value)

    @classmethod
    def from_text(cls, text: str) -> "Goal":
        return _parse_goal(text)

    def __str__(self) -> str:  # pragma: no cover - debug aid
        return f"{self.op} {self.value}"


@dataclass
class PlanConfig:
    """M11/M20: the living PLAN.md + findings summary.

    ``push_to_git`` commits and pushes PLAN.md (and FINDINGS.md on target)
    after every iteration -- best effort, never fatal.  M20: it defaults to
    True -- a plan nobody can see is not a plan -- and ``repo`` names the
    GitHub ``owner/name`` repository the brief asked for; the campaign root
    is wired to that remote on the first push.
    """

    push_to_git: bool = True
    repo: str | None = None
    # M28: when the brief named a repo that could not be resolved (bare name
    # + no token), the parser records why here; publish turns it into a
    # loud failure instead of a silent "push: skipped".
    repo_error: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PlanConfig":
        data = data or {}
        return cls(
            push_to_git=bool(data.get("push_to_git", True)),
            repo=data.get("repo") or None,
            repo_error=data.get("repo_error") or None,
        )


@dataclass
class StopRules:
    on_target: bool = True
    plateau_window: int = 5  # consecutive iterations with no improvement
    regression_patience: int = 3  # consecutive regressions -> pause + report
    # M11: on a flat window, pivot strategy (journal + lever demotion) and
    # keep the loop alive instead of stopping.  Default False keeps the
    # classic plateau stop; True is the "never exit until solved" mode.
    plateau_pivot: bool = False
    # Consecutive hard-constraint violations before the campaign pauses.
    # 0 (default) = never stop on violations: each violating iteration is
    # journaled as feedback and the critic must steer away from it; the
    # campaign runs until budget, plateau or regression stops it.
    constraint_patience: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "StopRules":
        data = data or {}
        plateau = data.get("on_plateau") or {}
        regression = data.get("on_regression") or {}
        constraint = data.get("on_constraint_violation") or {}
        return cls(
            on_target=bool(data.get("on_target", True)),
            plateau_window=int(plateau.get("window", 5)),
            plateau_pivot=bool(plateau.get("pivot", False)),
            regression_patience=int(regression.get("patience", 3)),
            constraint_patience=int(constraint.get("patience", 0)),
        )


@dataclass
class Budget:
    max_iterations: int = 60
    wall_clock_s: float | None = None  # seconds
    max_usd: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Budget":
        data = data or {}
        wall = data.get("wall_clock")
        seconds: float | None = None
        if wall is not None:
            seconds = _parse_duration(wall)
        return cls(
            max_iterations=int(data.get("max_iterations", 60)),
            wall_clock_s=seconds,
            max_usd=data.get("max_usd"),
        )


_DUR_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def _parse_duration(text: Any) -> float:
    if isinstance(text, (int, float)):
        return float(text)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhd]?)", str(text).strip())
    if not m:
        raise SpecError(f"budget.wall_clock: cannot parse duration {text!r}")
    value, unit = float(m.group(1)), m.group(2) or "s"
    return value * _DUR_UNITS[unit]


# M23: the campaign's phase list.  A prefix of the full pipeline, in order.
_KNOWN_PHASES = ("research", "plan", "iterate")


def _parse_phases(value: Any) -> tuple[str, ...]:
    """Validate the ``phases`` key; a prefix of (research, plan, iterate).

    ``phases: [research, plan]`` is the plan-only campaign (M23).  The
    default is all three.  ``iterate`` alone (skipping research/plan) is
    refused: the whole point of the phased rollout is that the loop
    researches and plans BEFORE it experiments.
    """
    if value is None:
        return _KNOWN_PHASES
    if not isinstance(value, (list, tuple)):
        raise SpecError("phases: must be a list like [research, plan, iterate]")
    names = [str(v).strip().lower() for v in value if str(v).strip()]
    if not names:
        return _KNOWN_PHASES
    unknown = [n for n in names if n not in _KNOWN_PHASES]
    if unknown:
        raise SpecError(
            f"phases: unknown phase(s) {unknown} -- known: {list(_KNOWN_PHASES)}"
        )
    if names != list(_KNOWN_PHASES[: len(names)]):
        raise SpecError(
            f"phases: {names} is not a prefix of {list(_KNOWN_PHASES)} "
            "(order matters: research -> plan -> iterate; iterate alone is"
            " refused -- research and plan come first)"
        )
    return tuple(names)


@dataclass
class CampaignSpec:
    id: str
    task: str
    metric: str
    goal: Goal
    constraints: dict[str, str] = field(default_factory=dict)
    budget: Budget = field(default_factory=Budget)
    stop: StopRules = field(default_factory=StopRules)
    base: dict[str, Any] | None = None  # warm start (plan 4.1)
    plan: PlanConfig = field(default_factory=PlanConfig)
    # M23: phased rollout.  The full loop is research -> plan -> iterate;
    # a spec may enable a prefix of those phases and stop there.  The
    # default keeps the historical behaviour (all three); ``[research,
    # plan]`` is the plan-only campaign: comprehensive research, a
    # comprehensive analysis and a comprehensive PLAN.md, pushed to the
    # repo -- then the campaign stops, status "planned".  No experiments,
    # no training, no critic lever table.
    phases: tuple[str, ...] = ("research", "plan", "iterate")
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CampaignSpec":
        if not isinstance(data, dict):
            raise SpecError("campaign spec must be a YAML mapping")
        target = data.get("target") or {}
        metric = target.get("metric")
        if not metric or not isinstance(metric, str):
            raise SpecError("target.metric: missing (must be a metric name)")
        goal_text = target.get("goal")
        if goal_text is None:
            raise SpecError("target.goal: missing (e.g. '>= 4.3')")
        goal = _parse_goal(goal_text)
        constraints = data.get("constraints") or {}
        if not constraints:
            raise SpecError(
                "constraints: missing -- at least one hard constraint is "
                "required to make the loop well-posed"
            )
        spec_id = data.get("id")
        if not spec_id or not isinstance(spec_id, str):
            raise SpecError("id: missing")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", spec_id):
            raise SpecError(f"id: {spec_id!r} contains characters unsafe for paths")
        spec = cls(
            id=spec_id,
            task=data.get("task") or "null",
            metric=metric,
            goal=goal,
            constraints={str(k): str(v) for k, v in constraints.items()},
            budget=Budget.from_dict(data.get("budget")),
            stop=StopRules.from_dict(data.get("stop")),
            base=data.get("base"),
            plan=PlanConfig.from_dict(data.get("plan")),
            phases=_parse_phases(data.get("phases")),
            raw=data,
        )
        if spec.budget.max_iterations < 1:
            raise SpecError("budget.max_iterations: must be >= 1")
        if spec.stop.plateau_window < 1:
            raise SpecError("stop.on_plateau.window: must be >= 1")
        if spec.stop.regression_patience < 1:
            raise SpecError("stop.on_regression.patience: must be >= 1")
        if spec.stop.constraint_patience < 0:
            raise SpecError("stop.on_constraint_violation.patience: must be >= 0")
        return spec

    @classmethod
    def load(cls, path: str | Path) -> "CampaignSpec":
        path = Path(path)
        if not path.exists():
            raise SpecError(f"campaign file not found: {path}")
        try:
            data = yaml.safe_load(path.read_text())
        except yaml.YAMLError as exc:
            raise SpecError(f"campaign file is not valid YAML: {exc}") from exc
        return cls.from_dict(data)


def _parse_goal(text: Any) -> Goal:
    m = _GOAL_RE.fullmatch(str(text).strip())
    if not m:
        raise SpecError(f"target.goal: {text!r} is not a numeric goal like '>= 4.3'")
    value = float(m.group(2))
    unit = (m.group(3) or "").lower()
    if unit == "%" and value > 1.0:
        # '< 3%' as a goal means the same number the constraint check uses
        # (fraction scale); goals on percent-scale metrics keep the value.
        value = value / 100.0
    return Goal(op=m.group(1), value=value)


def validate_hypothesis(hypothesis: dict[str, Any], spec: CampaignSpec) -> None:
    """Critic output schema + anti-gaming guard (plan 6.2, invariant 5).

    The critic must output a fixed schema and is explicitly forbidden from
    proposing to relax constraints, redefine the metric, or move the goal.
    """
    required = {
        "change",
        "rationale",
        "expected_gain",
        "cost",
        "risk_of_regression",
        "how_to_measure",
    }
    missing = required - set(hypothesis)
    if missing:
        raise SpecError(f"hypothesis schema: missing keys {sorted(missing)}")
    if not isinstance(hypothesis["expected_gain"], (int, float)):
        raise SpecError("hypothesis.expected_gain: must be numeric")
    for key in ("change", "rationale", "how_to_measure"):
        if not str(hypothesis[key]).strip():
            raise SpecError(f"hypothesis.{key}: must be non-empty")

    text = " ".join(str(hypothesis[k]) for k in ("change", "rationale", "how_to_measure")).lower()
    forbidden_phrases = (
        "relax the constraint",
        "relax constraints",
        "relax the spec",
        "redefine the metric",
        "change the metric",
        "replace the metric",
        "raise the goal",
        "lower the goal",
        "loosen the constraint",
        "drop the constraint",
        "remove the constraint",
        "skip the benchmark",
    )
    for phrase in forbidden_phrases:
        if phrase in text:
            raise SpecError(
                "hypothesis proposes to relax constraints or redefine the "
                f"metric ({phrase!r}) -- rejected by invariant 5"
            )
    if spec.metric in text and ("drop" in text or "ignore" in text):
        raise SpecError(
            f"hypothesis proposes dropping/ignoring the primary metric "
            f"{spec.metric!r} -- rejected by invariant 5"
        )
