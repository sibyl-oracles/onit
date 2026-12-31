"""Plan-driven campaign (M11): the campaign keeps a living PLAN.md.

The working research methodology this loop mirrors:
  - formulate/update a plan with the target objectives and constraints;
  - record the strategy history (each hypothesis and its outcome) so the
    next decision is made with full context;
  - push the plan to the repo so progress is visible and versioned;
  - on target, generate a findings summary (FINDINGS.md).

The plan is derived, not invented: objective, constraints, current best,
per-iteration strategy history and the next recommended step all come from
the campaign spec + journal.  The critic (LLM or rule table) remains the
idea source; the plan is the durable record of what the loop is trying and
why.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def _fmt_score(spec_metric: str, best: dict[str, Any] | None) -> str:
    if not best:
        return "none yet"
    return f"{best.get('score')} (iteration {best.get('iteration')}, metric {spec_metric})"


def render_plan(spec: Any, state: Any) -> str:
    """Render PLAN.md from the spec and current campaign state."""
    st = state.data
    lines: list[str] = [
        f"# Plan: {spec.id}",
        "",
        "## Objective",
        "",
        f"- task: **{spec.task}**",
        f"- target: {spec.metric} {spec.goal.op} {spec.goal.value}",
        f"- status: **{st.get('status', 'running')}**"
        + (f" — {st.get('reason')}" if st.get("reason") else ""),
        "",
        "## Constraints",
        "",
    ]
    for key, text in sorted(spec.constraints.items()):
        lines.append(f"- {key}: {text}")
    lines += [
        "",
        "## Budget",
        "",
        f"- max_iterations: {spec.budget.max_iterations} (used {st.get('iteration_counter', 0)})",
        f"- spend: {st.get('spend', {})}",
        "",
        "## Current best",
        "",
        f"- {_fmt_score(spec.metric, st.get('best'))}",
        "",
        "## Strategy history",
        "",
        "Each hypothesis the loop tried and its measured outcome.",
        "",
    ]
    hyps = [e for e in state.journal_entries() if e.get("event") == "hypothesis"]
    outcomes: dict[int, dict[str, Any]] = {}
    for it in st.get("iterations", []):
        if it.get("n") is not None:
            outcomes[int(it["n"])] = it
    if hyps:
        lines.append("| iter | variable | change | score | status |")
        lines.append("| --- | --- | --- | --- | --- |")
        for h in hyps:
            n = h.get("n")
            out = outcomes.get(int(n)) if n is not None else None
            score = out.get("score") if out else None
            status = (out or {}).get("status", "running")
            change = str(h.get("change", "")).replace("|", "/")
            variable = str(h.get("variable", "")).replace("|", "/")
            lines.append(f"| {n} | {variable} | {change} | {score} | {status} |")
    else:
        lines.append("_No hypotheses proposed yet._")
    lines += [
        "",
        "## Next recommended step",
        "",
    ]
    last = st.get("iterations", [])[-1] if st.get("iterations") else None
    if last:
        status = last.get("status")
        if status == "constraint_violation":
            lines.append(
                f"- iteration {last.get('n')} violated hard constraints"
                " (see metrics in the report); the next hypothesis steers back"
                " into the feasible region."
            )
        elif status in ("plateau",):
            lines.append(
                "- plateau detected: the current lever is exhausted; pivot to"
                " a different strategy axis."
            )
        else:
            lines.append(
                "- continue the loop: next hypothesis per the critic, keeping"
                " the one-variable invariant."
            )
    else:
        lines.append("- run the first iteration to get a baseline measurement.")
    return "\n".join(lines) + "\n"


def render_findings(spec: Any, state: Any, ledger_summary: Any) -> str:
    """FINDINGS.md: the summary the loop writes when the target is met."""
    st = state.data
    best = st.get("best") or {}
    lines = [
        f"# Findings: {spec.id}",
        "",
        f"- **target met**: {spec.metric} {spec.goal.op} {spec.goal.value}"
        f" — best {best.get('score')} at iteration {best.get('iteration')}.",
        f"- task: {spec.task}",
        f"- iterations: {st.get('iteration_counter')}, spend: {st.get('spend')}",
        "",
        "## Winning configuration",
        "",
    ]
    hyps = [e for e in state.journal_entries() if e.get("event") == "hypothesis"]
    win_n = best.get("iteration")
    for h in hyps:
        if h.get("n") == win_n:
            lines.append(f"- change: {h.get('change')}")
            lines.append(f"- variable: {h.get('variable')}")
            lines.append(f"- rationale: {h.get('rationale')}")
    if not hyps:
        lines.append("_(no hypotheses journaled for the winning iteration)_")
    lines += [
        "",
        "## Caveat",
        "",
        "The in-loop metric is the frozen bench proxy; confirm the acceptance",
        "metric named in the spec before claiming SOTA.",
        "",
        "## Ledger summary",
        "",
        "```json",
        str(ledger_summary),
        "```",
    ]
    return "\n".join(lines) + "\n"


def write_plan(root: Path, spec: Any, state: Any) -> Path:
    path = root / "PLAN.md"
    path.write_text(render_plan(spec, state))
    return path


def push_to_git(root: Path, files: list[str]) -> str:
    """Best-effort git add/commit/push of the plan inside ``root``.

    Returns a short result string; never raises (a plan push failure must
    not kill a campaign).  No-op when root is not a git repo.
    """
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return "not a git repo; push skipped"
        subprocess.run(["git", "add", *files], cwd=root, capture_output=True, timeout=30)
        commit = subprocess.run(
            ["git", "commit", "-m", "research loop: update PLAN.md"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if commit.returncode != 0 and "nothing to commit" not in commit.stdout:
            return f"commit failed: {commit.stderr.strip()[:200]}"
        push = subprocess.run(
            ["git", "push"], cwd=root, capture_output=True, text=True, timeout=120
        )
        if push.returncode != 0:
            return f"push failed: {push.stderr.strip()[:200]}"
        return "pushed"
    except Exception as exc:  # noqa: BLE001 — plan push is best-effort
        return f"push error: {exc}"
