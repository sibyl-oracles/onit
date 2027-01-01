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
"""The research-and-plan phase (M23): the campaign's first act.

A PhD student does not run experiment 1 before reading the literature.  This
module is that first act, made explicit and feature-gated (``phases`` in the
spec): given a brief, the planner

  1. **researches** the state of the art -- the SOTA table, the gap between
     the constraints and what verified systems achieve;
  2. **analyzes** feasibility -- is the goal reachable under the metric, the
     constraints and the budget, and what is the honest risk list;
  3. **plans** -- a comprehensive PLAN.md with a staged strategy, each stage
     carrying its rationale, its measurable checkpoints and its fallback;
  4. **publishes** -- RESEARCH.md + PLAN.md land in the campaign root and,
     when ``plan.repo`` names a repository, are pushed to it.

The planner is an LLM with a deterministic fallback: offline, it plans from
the brief and the SOTA table alone -- still a real plan, never a stall.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable

# The reply schema the LLM returns; parsed defensively, always rendered.
_SCHEMA_HINT = """Reply with ONLY a JSON object, no prose outside it:
{"sota": [{"name": "<system>", "params": "<82M or null>", "score": <number or null>,
           "metric": "<MOS|UTMOS|...>", "source": "<url or null>"}],
 "gap": "<the headroom statement: what the best verified system achieves vs what the constraints allow>",
 "analysis": "<feasibility analysis: is the goal reachable under metric+constraints+budget, and why; name the risks>",
 "risks": ["<risk 1>", "<risk 2>"],
 "stages": [{"name": "<stage 1>", "goal": "<what it must show>", "steps": ["<step>"],
             "checkpoints": ["<measurable checkpoint>"], "fallback": "<what to do if it fails>"}]}"""


def build_messages(brief_text: str, sota_text: str | None) -> list[dict[str, str]]:
    """The research prompt: survey, analyze, plan.  No tools, think only."""
    system = (
        "You are the research lead of an autonomous ML research campaign. "
        "Your job this phase is ONLY to research, analyze and plan -- you do "
        "not run experiments. Be comprehensive and concrete: name systems, "
        "numbers with sources, the honest risks, and a staged plan whose "
        "every stage has a measurable checkpoint and a fallback. Never "
        "invent numbers: mark unverifiable SOTA entries clearly."
    )
    user = f"""Campaign brief:
{brief_text.strip()}

SOTA table supplied with the spec (citation-grounded; trust it over your memory):
{sota_text.strip() if sota_text and sota_text.strip() else "(none supplied -- use only what you can attribute, and mark the rest unverified)"}

{_SCHEMA_HINT}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _extract_json(text: str) -> dict[str, Any] | None:
    """Pull the JSON object out of an LLM reply (tolerates code fences)."""
    if not text:
        return None
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`")
        if body.lower().startswith("json"):
            body = body[4:]
    start = body.find("{")
    end = body.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(body[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _row(entry: dict[str, Any]) -> str:
    name = str(entry.get("name", "?")).replace("|", "/")
    score = entry.get("score")
    score_txt = "-" if score is None else str(score)
    parts = [name, score_txt, str(entry.get("metric") or "-")]
    src = entry.get("source")
    if src:
        parts.append(str(src))
    else:
        parts.append("unverified")
    return " | ".join(parts)


def fallback_plan(brief_text: str, spec: Any) -> dict[str, Any]:
    """The deterministic plan: the brief's own content, honestly framed.

    Offline, there is no literature to cite -- so the research section says
    exactly that, the analysis sizes the goal against the constraints the
    brief itself declares, and the plan stages are the classic TTS campaign
    arc (baseline -> capacity -> quality -> accept).  A plan without a model
    is still a plan; a silently missing one is not.
    """
    constraints = getattr(spec, "constraints", {}) or {}
    metric = getattr(spec, "metric", "?")
    goal = getattr(spec, "goal", None)
    goal_txt = f"{metric} {goal.op} {goal.value}" if goal is not None else metric
    stages = [
        {
            "name": "baseline",
            "goal": "reproduce a working baseline under the hard constraints",
            "steps": ["train the default configuration", "measure with the frozen bench"],
            "checkpoints": [f"{metric} measured on the frozen protocol"],
            "fallback": "reduce model size until the constraints hold, then re-baseline",
        },
        {
            "name": "capacity",
            "goal": "spend the constraint headroom where it moves the metric most",
            "steps": ["sweep the capacity levers one at a time", "keep the frozen bench"],
            "checkpoints": [f"{metric} improves over baseline"],
            "fallback": "revert the lever that regressed; sweep the next axis",
        },
        {
            "name": "quality",
            "goal": "close the remaining gap to the goal",
            "steps": ["target the metric the analysis names as dominant"],
            "checkpoints": [f"{metric} {goal_txt}"],
            "fallback": "re-scope: report the best feasible point and the blocking constraint",
        },
    ]
    return {
        "sota": [],
        "gap": (
            f"Goal {goal_txt} under constraints "
            + (", ".join(f"{k}={v}" for k, v in sorted(constraints.items())) or "none")
            + " -- no SOTA table supplied; headroom unverified (offline planner)."
        ),
        "analysis": (
            "Offline planner: no model endpoint was reachable this phase. "
            "The plan below follows from the brief alone; the first online "
            "phase should re-research with the LLM and revise it."
        ),
        "risks": [
            "SOTA headroom is unverified (offline planner wrote this plan).",
            "The in-loop metric is a proxy; acceptance needs the real metric.",
        ],
        "stages": stages,
    }


class Planner:
    """The campaign's first act: research -> analyze -> plan -> publish."""

    def __init__(
        self,
        spec: Any,
        ask: Callable[[list], Awaitable[str]] | None = None,
        root: Any = None,
    ) -> None:
        self.spec = spec
        self.ask = ask
        self.root = root
        self.last_error: str | None = None

    def run(self) -> dict[str, Any]:
        """Produce the plan dict; LLM first, deterministic fallback second."""
        data: dict[str, Any] | None = None
        if self.ask is not None:
            try:
                text = asyncio.run(self.ask(build_messages(self._brief_text(), self._sota_text())))
                data = _extract_json(text)
                if data is None:
                    self.last_error = "planner reply contained no JSON object"
            except Exception as exc:  # noqa: BLE001 -- offline must not stall
                self.last_error = f"planner ask failed: {exc}"
                data = None
        if data is None:
            data = fallback_plan(self._brief_text(), self.spec)
        data.setdefault("sota", [])
        data.setdefault("gap", "")
        data.setdefault("analysis", "")
        data.setdefault("risks", [])
        data.setdefault("stages", [])
        data["llm_used"] = self.last_error is None and self.ask is not None
        data["planner_error"] = self.last_error
        return data

    # -- inputs -------------------------------------------------------------
    def _brief_text(self) -> str:
        raw = self.spec.raw if hasattr(self.spec, "raw") else {}
        brief = raw.get("brief") or raw.get("goal") or ""
        if isinstance(brief, dict):
            brief = json.dumps(brief, indent=2)
        parts = [str(brief)] if brief else []
        parts.append(f"task: {getattr(self.spec, 'task', '?')}")
        parts.append(f"target: {getattr(self.spec, 'metric', '?')} {getattr(self.spec, 'goal', '')}")
        for key, text in sorted((getattr(self.spec, "constraints", {}) or {}).items()):
            parts.append(f"constraint {key}: {text}")
        budget = getattr(self.spec, "budget", None)
        if budget is not None:
            parts.append(f"budget: max_iterations={getattr(budget, 'max_iterations', '?')}")
        return "\n".join(parts)

    def _sota_text(self) -> str | None:
        raw = self.spec.raw if hasattr(self.spec, "raw") else {}
        sota = raw.get("sota")
        if not sota:
            return None
        return json.dumps(sota, indent=2) if not isinstance(sota, str) else sota


def render_research(plan: dict[str, Any], spec: Any) -> str:
    """RESEARCH.md: the SOTA survey and the feasibility analysis."""
    lines = [
        f"# Research: {getattr(spec, 'id', 'campaign')}",
        "",
        "## State of the art",
        "",
    ]
    sota = plan.get("sota") or []
    if sota:
        lines += ["| system | score | metric | source |", "| --- | --- | --- | --- |"]
        for entry in sota:
            if isinstance(entry, dict):
                name = str(entry.get("name", "?")).replace("|", "/")
                score = entry.get("score")
                lines.append(
                    f"| {name} | {score if score is not None else '-'} "
                    f"| {entry.get('metric') or '-'} "
                    f"| {entry.get('source') or 'unverified'} |"
                )
    else:
        lines.append("_No SOTA entries recorded (offline planner: unverified headroom)._")
    lines += [
        "",
        "## Headroom",
        "",
        str(plan.get("gap") or "-"),
        "",
        "## Feasibility analysis",
        "",
        str(plan.get("analysis") or "-"),
        "",
        "## Risks",
        "",
    ]
    for risk in plan.get("risks") or []:
        lines.append(f"- {risk}")
    return "\n".join(lines) + "\n"


def render_comprehensive_plan(plan: dict[str, Any], spec: Any) -> str:
    """The comprehensive PLAN.md: staged strategy with checkpoints + fallbacks."""
    lines = [
        f"# Plan: {getattr(spec, 'id', 'campaign')}",
        "",
        "## Objective",
        "",
        f"- task: **{getattr(spec, 'task', '?')}**",
        f"- target: {getattr(spec, 'metric', '?')} {getattr(spec, 'goal', '')}",
        "",
        "## Headroom",
        "",
        str(plan.get("gap") or "-"),
        "",
        "## Analysis",
        "",
        str(plan.get("analysis") or "-"),
        "",
        "## Strategy",
        "",
    ]
    for i, stage in enumerate(plan.get("stages") or [], 1):
        if not isinstance(stage, dict):
            continue
        lines.append(f"### Stage {i}: {stage.get('name', '?')}")
        lines.append("")
        if stage.get("goal"):
            lines.append(f"- goal: {stage['goal']}")
        steps = stage.get("steps") or []
        if steps:
            lines.append("- steps:")
            lines.extend(f"  {j}. {s}" for j, s in enumerate(steps, 1))
        checks = stage.get("checkpoints") or []
        if checks:
            lines.append("- measurable checkpoints: " + "; ".join(str(c) for c in checks))
        if stage.get("fallback"):
            lines.append(f"- fallback: {stage['fallback']}")
        lines.append("")
    lines += [
        "## Risks",
        "",
    ]
    for risk in plan.get("risks") or []:
        lines.append(f"- {risk}")
    lines += [
        "",
        f"_(planner: {'LLM' if plan.get('llm_used') else 'offline fallback'}"
        + (f" -- {plan.get('planner_error')}" if plan.get("planner_error") else "")
        + ")_",
    ]
    return "\n".join(lines) + "\n"


def publish(root: Path, spec: Any, plan: dict[str, Any], *, push: bool, repo: str | None) -> dict[str, str]:
    """Write RESEARCH.md + PLAN.md into ``root``; push both when asked."""
    from onit.research.plan import ensure_repo_remote, push_to_git

    root = Path(root)
    research_path = root / "RESEARCH.md"
    research_path.write_text(render_research(plan, spec))
    plan_path = root / "PLAN.md"
    plan_path.write_text(render_comprehensive_plan(plan, spec))
    result = {"research": str(research_path), "plan": str(plan_path), "push": "skipped"}
    if push and repo:
        try:
            ensure_repo_remote(root, repo)
            result["push"] = push_to_git(root, ["RESEARCH.md", "PLAN.md"])
        except Exception as exc:  # noqa: BLE001 -- a push failure is not fatal
            result["push"] = f"push error: {exc}"
    return result
