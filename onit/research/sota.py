"""SOTA scout (plan 3, M1): survey the state of the art, compute headroom.

The scout turns a task name into a citation-grounded SOTA table and a
headroom statement -- "the gap between what the constraints allow and what
the best verified system achieves".  It never invents numbers: every figure
in the table must carry a source, and unverifiable entries are marked
``unverified`` rather than dropped silently.

The controller reads the scout's output (``sota.md``) to size the gap before
iterating; the critic reads it to rank hypotheses against the headroom, not
against folklore.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from math import inf
from typing import Any


class SotaError(ValueError):
    """A SOTA table entry is not well-formed (message names the row)."""


@dataclass
class SotaEntry:
    """One SOTA row.  Every number carries a source; missing -> unverified."""

    name: str
    params_m: float | None = None          # millions of parameters
    rtf: float | None = None               # real-time factor (lower = faster)
    score: float | None = None             # primary quality metric
    metric: str | None = None              # e.g. "MOS", "UTMOS", "CMOS"
    license: str | None = None
    year: int | None = None
    source: str | None = None              # URL of the primary source
    verified: bool = True                  # numbers seen on a primary source

    def problems(self) -> list[str]:
        """Well-formedness problems for this row (empty = usable)."""
        issues: list[str] = []
        if not self.name or not self.name.strip():
            issues.append("name is missing")
        if self.score is None and self.metric is None:
            issues.append("no quality score")
        if self.score is not None and not self.metric:
            issues.append("score without a metric name")
        if self.params_m is None:
            issues.append("params unknown (cannot check size constraints)")
        if self.source is None and self.verified:
            issues.append("verified entry without a source URL")
        return issues


def _parse_float(value: Any, what: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    if text in ("", "n/a", "unknown", "unverified", "-"):
        return None
    m = re.fullmatch(r"(~?)(\d+(?:\.\d+)?)\s*m?", text)
    if not m:
        raise SotaError(f"{what}: cannot parse {value!r} as a number")
    return float(m.group(2))


def parse_sota_table(data: dict[str, Any]) -> list[SotaEntry]:
    """Parse the ``sota`` section of a campaign spec or scout report.

    Accepts the compact YAML form:
        sota:
          - name: Kokoro-82M
            params: 82M
            rtf: 0.5
            score: 4.4
            metric: MOS
            license: Apache-2.0
            source: https://...
    """
    entries: list[SotaEntry] = []
    rows = data.get("sota") or []
    if not isinstance(rows, list):
        raise SotaError("sota: must be a list of entries")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not row.get("name"):
            raise SotaError(f"sota[{i}]: missing 'name'")
        try:
            params = _parse_float(row.get("params") or row.get("params_m"), "params")
            rtf = _parse_float(row.get("rtf"), "rtf")
            score = _parse_float(row.get("score"), "score")
        except SotaError as exc:
            raise SotaError(f"sota[{i}] ({row['name']}): {exc}") from exc
        entries.append(
            SotaEntry(
                name=str(row["name"]),
                params_m=params,
                rtf=rtf,
                score=score,
                metric=row.get("metric"),
                license=row.get("license"),
                year=row.get("year"),
                source=row.get("source"),
                verified=bool(row.get("verified", True)),
            )
        )
    return entries


@dataclass
class Headroom:
    """The gap between constraints and the best verified system."""

    best_overall: SotaEntry | None = None
    best_in_constraints: SotaEntry | None = None
    gap_score: float | None = None       # target - best_in_constraints
    gap_rtf: float | None = None         # best_in_constraints.rtf - target rtf
    statement: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "best_overall": self.best_overall.name if self.best_overall else None,
            "best_in_constraints": self.best_in_constraints.name
            if self.best_in_constraints
            else None,
            "gap_score": self.gap_score,
            "gap_rtf": self.gap_rtf,
            "statement": self.statement,
        }


def _entry_params(entry: SotaEntry) -> float:
    return entry.params_m if entry.params_m is not None else float("inf")


def _entry_rtf(entry: SotaEntry) -> float:
    return entry.rtf if entry.rtf is not None else float("inf")


def compute_headroom(
    entries: list[SotaEntry],
    *,
    goal: Any,
    metric: str,
    constraints: dict[str, str] | None = None,
) -> Headroom:
    """Best verified entry overall, best within the constraints, and the gap.

    Constraints is the campaign's constraint dict, e.g. ``{"params": "< 10M",
    "rtf": "< 1.0"}``.  Only the ``params`` and ``rtf`` keys are evaluated
    numerically; others are recorded but do not filter.
    """
    constraints = constraints or {}
    verified = [e for e in entries if e.verified] or list(entries)
    usable = [e for e in verified if not _hard_fail(e, metric)]

    best_overall = max(usable, key=lambda e: (e.score is not None, e.score if e.score is not None else float('-inf')), default=None)

    in_constraints = [
        e for e in usable if _within(e, constraints)
    ]
    best_in_constraints = (
        max(in_constraints, key=lambda e: (e.score is not None, e.score if e.score is not None else float('-inf')), default=None)
    )

    target_value = getattr(goal, "value", None)
    gap_score: float | None = None
    if best_in_constraints and best_in_constraints.score is not None and target_value is not None:
        gap_score = float(target_value) - best_in_constraints.score

    rtf_cap = _constraint_value(constraints.get("rtf"))
    gap_rtf: float | None = None
    if best_in_constraints and best_in_constraints.rtf is not None and rtf_cap is not None:
        gap_rtf = rtf_cap - best_in_constraints.rtf

    statement = _statement(
        metric, best_overall, best_in_constraints, gap_score, gap_rtf, constraints
    )
    return Headroom(
        best_overall=best_overall,
        best_in_constraints=best_in_constraints,
        gap_score=gap_score,
        gap_rtf=gap_rtf,
        statement=statement,
    )


def _hard_fail(entry: SotaEntry, metric: str) -> bool:
    """An entry with a score under a *different* metric is not comparable."""
    return entry.score is not None and bool(entry.metric) and entry.metric.lower() != metric.lower()


def _constraint_value(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", str(text))
    return float(m.group(1)) if m else None


def _within(entry: SotaEntry, constraints: dict[str, str]) -> bool:
    cap = _constraint_value(constraints.get("params"))
    if cap is not None and (entry.params_m is None or entry.params_m > cap):
        return False
    cap = _constraint_value(constraints.get("rtf"))
    if cap is not None and (entry.rtf is None or entry.rtf > cap):
        return False
    return True


def _statement(
    metric: str,
    best_overall: SotaEntry | None,
    best_in_constraints: SotaEntry | None,
    gap_score: float | None,
    gap_rtf: float | None,
    constraints: dict[str, str],
) -> str:
    parts: list[str] = []
    if best_overall:
        parts.append(
            f"Best verified {metric} overall: {best_overall.name}"
            f" ({best_overall.score:.2f} {best_overall.metric})"
            if best_overall.score is not None
            else f"Best overall: {best_overall.name} (no comparable score)"
        )
    if best_in_constraints:
        parts.append(
            f"Best within constraints {constraints}: {best_in_constraints.name}"
        )
        if gap_score is not None:
            if gap_score > 0:
                parts.append(
                    f"Headroom: +{gap_score:.2f} {metric} to the target"
                    f" from {best_in_constraints.name}"
                )
            else:
                parts.append(
                    f"Target already met/within reach of {best_in_constraints.name}"
                    f" (gap {gap_score:+.2f})"
                )
        if gap_rtf is not None:
            parts.append(f"RTF margin to cap: {gap_rtf:.3f}")
    elif constraints:
        parts.append(
            "No verified system in the survey meets all constraints"
            " -- the gap is unclaimed territory, not just incremental headroom."
        )
    return "; ".join(parts)


def write_sota_md(
    entries: list[SotaEntry], headroom: Headroom, path: Path, task: str
) -> None:
    """Write the campaign's ``sota.md``: table, headroom statement, sources."""
    lines: list[str] = [
        f"# SOTA survey: {task}",
        "",
        f"_Generated by the onit SOTA scout (Loop E M1). {len(entries)} entries._",
        "",
        "| Model | Params (M) | RTF | Score | Metric | License | Verified | Source |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in sorted(entries, key=lambda x: -(x.score or 0)):
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                e.name,
                e.params_m if e.params_m is not None else "?",
                e.rtf if e.rtf is not None else "?",
                e.score if e.score is not None else "?",
                e.metric or "?",
                e.license or "?",
                "yes" if e.verified else "no",
                e.source or "?",
            )
        )
    lines += ["", "## Headroom", "", headroom.statement or "(no headroom computed)", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
