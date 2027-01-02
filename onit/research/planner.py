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
"""The research-and-plan phase (M23/M25): the campaign's first act.

A PhD student does not run experiment 1 before reading the literature.  This
module is that first act, made explicit and feature-gated (``phases`` in the
spec): given a brief, the planner

  1. **researches** the state of the art -- web queries against the task's
     literature (M25) plus the SOTA table, then an LLM survey pass that turns
     the snippets into a cited SOTA table;
  2. **analyzes** feasibility -- is the goal reachable under the metric, the
     constraints and the budget, and what is the honest risk list;
  3. **plans** -- a comprehensive PLAN.md with a staged strategy, each stage
     carrying its rationale, its measurable checkpoints and its fallback;
  4. **critiques itself** (M25) -- a final LLM pass reads the draft plan and
     names what is missing; the critique ships with the plan;
  5. **publishes** -- RESEARCH.md + PLAN.md land in the campaign root and,
     when ``plan.repo`` names a repository, are pushed to it.

M25 changed the shape of the work: the plan is not one prompt, it is a
sequence of passes (survey -> analysis -> plan -> critique), each an
individual ``ask()`` call with the planner-sized token budget, grounded in
whatever the web research returned.  A campaign whose endpoint is down still
gets web-grounded literature (the search needs no LLM) and a deterministic
plan that cites it -- and RESEARCH.md says exactly what ran and what did not.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

# The reply schema the LLM returns; parsed defensively, always rendered.
_SCHEMA_HINT = """Reply with ONLY a JSON object, no prose outside it:
{"sota": [{"name": "<system>", "params": "<82M or null>", "score": <number or null>,
           "metric": "<MOS|UTMOS|...>", "source": "<url or null>",
           "note": "<one sentence on what it shows>"}],
 "gap": "<the headroom statement: what the best verified system achieves vs what the constraints allow>",
 "analysis": "<feasibility analysis: is the goal reachable under metric+constraints+budget, and why; name the risks>",
 "risks": ["<risk 1>", "<risk 2>"],
 "stages": [{"name": "<stage 1>", "goal": "<what it must show>", "steps": ["<step>"],
             "checkpoints": ["<measurable checkpoint>"], "fallback": "<what to do if it fails>"}]}"""

_SURVEY_SCHEMA_HINT = """Reply with ONLY a JSON object, no prose outside it:
{"summary": "<a multi-paragraph literature review of this problem class, organized by theme, comparing the systems and citing [1] [2] ... throughout>",
 "sota": [{"name": "<system>", "params": "<number or 'unknown'>", "score": <number or null>,
           "metric": "<MOS|UTMOS|WER|...>", "source": "<url from the excerpts>",
           "note": "<what it demonstrates, one sentence>"}],
 "questions": ["<what the literature does not answer, that the campaign must>"]}"""


def build_messages(brief_text: str, sota_text: str | None) -> list[dict[str, str]]:
    """The single-shot research prompt (M23 contract; kept for compatibility)."""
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


def _survey_messages(brief_text: str, corpus_text: str) -> list[dict[str, str]]:
    """Pass 1 (M25): the literature survey, grounded in the web corpus."""
    system = (
        "You are the research lead of an autonomous ML research campaign, "
        "writing the literature-review section of the campaign's research "
        "report. This must read like a real review of prior work, not a "
        "paragraph of headlines: organize it by theme (e.g. model "
        "architectures, training recipes, data pipelines, efficiency "
        "techniques), compare the systems against each other, and state "
        "what remains open. Ground every claim in the numbered excerpts and "
        "cite by number, like [1]. Never invent a number, a system name or "
        "a URL: if the excerpts do not support a claim, say so plainly."
    )
    user = f"""Campaign brief:
{brief_text.strip()}

Numbered excerpts from a web literature search:
{corpus_text.strip()}

{_SURVEY_SCHEMA_HINT}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _analysis_messages(brief_text: str, survey_json: dict[str, Any]) -> list[dict[str, str]]:
    """Pass 2 (M25): feasibility and gap analysis, grounded in the survey."""
    system = (
        "You are the research lead of an autonomous ML research campaign, "
        "writing the feasibility analysis. Be quantitative and honest: state "
        "the headroom between what the best cited system achieves and what "
        "the constraints allow, name the binding constraint, and list the "
        "real risks. Do not invent numbers; cite the survey's systems."
    )
    user = f"""Campaign brief:
{brief_text.strip()}

Literature survey (pass 1, citation-grounded):
{json.dumps(survey_json, indent=2)}

Reply with ONLY a JSON object, no prose outside it:
{{"gap": "<the headroom statement: best cited result vs what the constraints allow>",
  "analysis": "<feasibility analysis, 2-4 paragraphs: is the goal reachable under metric+constraints+budget, and why; name the binding constraint and the dominant risks>",
  "risks": ["<risk 1>", "<risk 2>"]}}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _planning_messages(
    brief_text: str, survey_json: dict[str, Any], analysis: dict[str, Any]
) -> list[dict[str, str]]:
    """Pass 3 (M25): the staged plan, grounded in survey + analysis."""
    system = (
        "You are the research lead of an autonomous ML research campaign, "
        "writing the experiment plan. Every stage must carry: its rationale "
        "(why this stage, given the analysis), measurable checkpoints, and a "
        "fallback. A stage that says 'improve the model' is not a plan; a "
        "stage that says 'train the baseline config, accept if the metric "
        "measures within X of the cited baseline, else shrink to fit the "
        "constraints' is. Ground the levers in the literature and cite the "
        "stages' sources by number, like [1]. The stage sequence must cover "
        "the WHOLE brief end to end -- data preparation, baseline, "
        "improvement cycles, evaluation against the cited SOTA, and "
        "delivery -- with each step concrete enough that an engineer could "
        "execute it without asking what you meant."
    )
    user = f"""Campaign brief:
{brief_text.strip()}

Literature survey:
{json.dumps(survey_json, indent=2)}

Feasibility analysis:
{json.dumps(analysis, indent=2)}

{_SCHEMA_HINT}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _critique_messages(brief_text: str, draft: dict[str, Any]) -> list[dict[str, str]]:
    """Pass 4 (M25): the self-critique of the draft plan."""
    system = (
        "You are the reviewer the campaign lead fears. Read the draft "
        "research-and-plan document and name what is missing, what is "
        "hand-waved, and what would fail in review. Be specific and "
        "concrete; generalities are useless."
    )
    user = f"""Campaign brief:
{brief_text.strip()}

Draft (research + plan, as JSON):
{json.dumps(draft, indent=2)[:24000]}

Reply with ONLY a JSON object, no prose outside it:
{{"verdict": "<one sentence: is this plan ready to execute?>",
  "missing": ["<what the plan does not cover>"],
  "improvements": ["<the concrete change that would make the plan stronger>"]}}"""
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


# -- M25: the web research pass ---------------------------------------------


def research_queries(brief_text: str, spec: Any) -> list[str]:
    """The web queries the research pass runs, derived from the brief.

    A campaign about training a small TTS model searches for its own
    literature: the task class, the metric, and the efficiency constraints.
    Deterministic, so the same brief always searches the same thing.
    """
    task = str(getattr(spec, "task", "") or "")
    metric = str(getattr(spec, "metric", "") or "")
    constraints = getattr(spec, "constraints", {}) or {}
    queries: list[str] = []
    if task:
        queries.append(f"{task} state of the art benchmark results")
    if metric:
        queries.append(f"{metric} metric small model performance benchmark")
    if constraints:
        keys = ", ".join(sorted(constraints))[:120]
        queries.append(f"efficient {task or 'model'} design {keys} literature")
    queries.append(brief_text.strip().replace("\n", " ")[:200])
    # Dedupe, keep order, cap at six: M29 deepened the corpus -- six
    # searches x 8 hits is ~48 excerpts, enough for a themed review.
    seen: set[str] = set()
    unique = [q for q in queries if q.strip() and not (q in seen or seen.add(q))]
    return unique[:6]


def web_research(
    queries: list[str],
    *,
    timeout: float = 20.0,
    per_query: int = 8,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the queries through the search stack; return the raw corpus.

    The search needs no LLM: an offline campaign still gets literature.
    Failures per query are recorded, not raised -- a campaign whose network
    is down gets an empty corpus and an honest RESEARCH.md, not a crash.

    M30: ``progress`` receives one event per query as it completes, so the
    search -- up to a minute of silent network time -- is visible.
    """
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        from onit.mcp.servers.tasks.web.search.web_search import WebSearch

        ws = WebSearch(max_results=per_query, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 -- search is an enhancement
        return {"results": [], "errors": [f"search unavailable: {exc}"], "queries": queries}
    for query in queries:
        try:
            meta = ws.search_with_metadata(query)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{query}: {exc}")
            if progress is not None:
                try:
                    progress(
                        {
                            "event": "plan_research",
                            "stage": "web",
                            "query": query,
                            "error": str(exc),
                        }
                    )
                except Exception:  # noqa: BLE001 -- progress must not break the plan
                    pass
            continue
        if meta.get("error"):
            errors.append(f"{query}: {meta['error']}")
            if progress is not None:
                try:
                    progress(
                        {
                            "event": "plan_research",
                            "stage": "web",
                            "query": query,
                            "error": str(meta["error"]),
                        }
                    )
                except Exception:  # noqa: BLE001
                    pass
            continue
        if progress is not None:
            try:
                progress(
                    {
                        "event": "plan_research",
                        "stage": "web",
                        "query": query,
                        "results": len(meta.get("results") or []),
                        "done": len(results) + len(meta.get("results") or []),
                    }
                )
            except Exception:  # noqa: BLE001
                pass
        for hit in meta.get("results") or []:
            results.append(
                {
                    "query": query,
                    "title": str(hit.get("title") or "")[:200],
                    "url": str(hit.get("url") or ""),
                    "content": str(hit.get("content") or "")[:600],
                }
            )
    return {"results": results, "errors": errors, "queries": queries}


def corpus_text(research: dict[str, Any], max_chars: int = 24000) -> list[str]:
    """The numbered-excerpt block the survey pass reads.

    M29: the numbering here IS the citation numbering -- ``sources()`` turns
    the same list into the References section, so a ``[3]`` in the prose
    resolves to reference 3.  Never renumber one without the other.
    """
    lines: list[str] = []
    used = 0
    for i, hit in enumerate(research.get("results") or [], 1):
        line = f"[{i}] {hit['title']} -- {hit['url']}\\n    {hit['content']}"
        if used + len(line) > max_chars:
            break
        lines.append(line)
        used += len(line)
    return lines


def sources(research: dict[str, Any]) -> list[dict[str, str]]:
    """The reference list matching the excerpt numbering (M29).

    One entry per excerpt in ``corpus_text`` order: ``{n, title, url}``.
    A citation ``[n]`` in the survey or plan prose resolves to entry ``n``.
    """
    out: list[dict[str, str]] = []
    for i, hit in enumerate(research.get("results") or [], 1):
        out.append(
            {
                "n": i,
                "title": str(hit.get("title") or "untitled")[:200],
                "url": str(hit.get("url") or ""),
            }
        )
    return out


def _render_references(sources_list: list[dict[str, Any]] | None) -> list[str]:
    """The ``## References`` block shared by RESEARCH.md and PLAN.md (M29).

    A citation ``[n]`` in either document resolves to entry ``n`` here.
    Skips when there are no sources: an offline campaign has nothing to
    reference and says so in Provenance instead of faking a bibliography.
    """
    if not sources_list:
        return []
    lines = ["## References", ""]
    for src in sources_list:
        title = str(src.get("title") or "untitled").replace("\n", " ")
        url = str(src.get("url") or "")
        lines.append(f"- [{src.get('n')}] {title}" + (f" -- {url}" if url else ""))
    lines.append("")
    return lines


def fallback_plan(brief_text: str, spec: Any) -> dict[str, Any]:
    """The deterministic plan: the brief's own content, honestly framed.

    Offline, there is no LLM to analyze with -- so the plan follows from the
    brief and, since M25, from whatever the web research returned.  The
    classic arc (baseline -> capacity -> quality) is what it always was; the
    literature section now cites the corpus when one was collected.
    """
    metric = getattr(spec, "metric", "metric")
    goal_txt = getattr(spec, "goal", "")
    constraints = getattr(spec, "constraints", {}) or {}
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
            + " -- no LLM analysis available; headroom unverified (offline planner)."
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
    """The campaign's first act: research -> analyze -> plan -> critique -> publish."""

    def __init__(
        self,
        spec: Any,
        ask: Callable[[list], Awaitable[str]] | None = None,
        root: Any = None,
        progress: Callable[[dict], None] | None = None,
    ) -> None:
        self.spec = spec
        self.ask = ask
        self.root = root
        self.progress = progress
        # M29: one event loop for the whole planning phase.  asyncio.run per
        # pass closed the loop after pass 1 and the critic's cached HTTP
        # client died with it -- pass 2+ failed with "Event loop is closed"
        # and the plan degraded to survey-only.  A single live loop keeps
        # the client valid across passes.
        self._loop: asyncio.AbstractEventLoop | None = None
        self.last_error: str | None = None
        self.errors: list[str] = []

    def _emit(self, event: str, **fields: Any) -> None:
        """One progress event per planner pass (M29): visible, never fatal."""
        if self.progress is None:
            return
        try:
            self.progress({"event": event, **fields})
        except Exception:  # noqa: BLE001 -- progress must not break the plan
            pass

    # -- the passes ----------------------------------------------------------
    def _ask(self, messages: list[dict[str, str]], label: str) -> dict[str, Any] | None:
        """One LLM pass; failure is recorded, never raised.

        asyncio.run-per-pass closed the loop after pass 1 and the critic's
        cached HTTP client died with it -- pass 2+ failed with "Event loop
        is closed" and the plan degraded to survey-only (the exact shallow
        symptom of the tts-loop run).  Every pass now runs on one loop the
        Planner owns.  A loop already running in this thread is honored by
        scheduling the ask on it via a task -- it must not be blocked.
        """
        if self.ask is None:
            return None
        try:
            coro = self.ask(messages)
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is not None and running.is_running():
                # Called from inside a live loop: do not block it -- run the
                # ask on the planner's own loop via a helper thread.
                import threading

                if self._loop is None or self._loop.is_closed():
                    self._loop = asyncio.new_event_loop()
                done = threading.Event()
                result_box: dict[str, str] = {}

                def _drive() -> None:
                    try:
                        result_box["text"] = self._loop.run_until_complete(coro)
                    finally:
                        done.set()

                thread = threading.Thread(target=_drive)
                thread.start()
                thread.join(600)
                if not done.is_set() or "text" not in result_box:
                    raise TimeoutError(f"{label}: ask timed out")
                text = result_box["text"]
            else:
                if self._loop is None or self._loop.is_closed():
                    self._loop = asyncio.new_event_loop()
                text = self._loop.run_until_complete(coro)
        except Exception as exc:  # noqa: BLE001 -- offline must not stall
            self.errors.append(f"{label}: ask failed: {exc}")
            return None
        data = _extract_json(text)
        if data is None:
            self.errors.append(f"{label}: reply contained no JSON object")
        return data

    def run(self) -> dict[str, Any]:
        """The deep plan: web research, then the four LLM passes.

        Each pass grounds in the previous ones; a pass that fails degrades
        that section honestly rather than the whole plan.  ``passes`` in the
        journal says exactly what ran.
        """
        brief_text = self._brief_text()
        done: list[str] = []

        # Pass 0: the web corpus (no LLM needed).
        self._emit("plan_research", stage="web", queries=0, results=0)
        queries = research_queries(brief_text, self.spec)
        research = web_research(queries, progress=self._emit)
        self.errors.extend(research.get("errors") or [])
        excerpts = corpus_text(research)
        self._emit(
            "plan_research",
            stage="web",
            queries=len(queries),
            results=len(research.get("results") or []),
        )
        # M29: the reference list -- the excerpt numbering IS the citation
        # numbering, so a [3] in the prose resolves to reference 3.
        sources_list = sources(research)[: len(excerpts)]
        done.append("web_research" if excerpts else "web_research_empty")

        # Pass 1: the literature survey.
        survey = None
        if excerpts:
            corpus_block = "\n\n".join(excerpts)
            self._emit("plan_research", stage="survey")
            survey = self._ask(_survey_messages(brief_text, corpus_block), "survey")
            if survey is not None:
                done.append("survey")

        # Pass 2: the feasibility analysis (needs the survey; falls back to
        # the raw excerpts when the survey pass failed but the corpus lived).
        analysis = None
        survey_json = survey if isinstance(survey, dict) else {}
        if survey_json or excerpts:
            self._emit("plan_research", stage="analysis")
            analysis = self._ask(_analysis_messages(brief_text, survey_json), "analysis")
            if analysis is not None:
                done.append("analysis")

        # Pass 3: the staged plan (needs the analysis; degrades to brief-only).
        plan = None
        if analysis is not None:
            self._emit("plan_research", stage="planning")
            plan = self._ask(_planning_messages(brief_text, survey_json, analysis), "planning")
            if plan is not None:
                done.append("planning")

        # Pass 4: the self-critique of the draft.
        critique = None
        draft = {"survey": survey_json, "analysis": analysis, "plan": plan}
        if plan is not None:
            self._emit("plan_research", stage="critique")
            critique = self._ask(_critique_messages(brief_text, draft), "critique")
            if critique is not None:
                done.append("critique")

        # Assembly: use the deepest complete artifact each section has.
        if plan is not None:
            data = plan
        elif analysis is not None:
            data = dict(analysis)
            data.setdefault("stages", [])
        elif survey is not None:
            data = {
                "sota": survey.get("sota") or [],
                "gap": "",
                "analysis": survey.get("summary") or "",
                "risks": [],
                "stages": [],
            }
        else:
            data = fallback_plan(brief_text, self.spec)
        data.setdefault("sota", [])
        data.setdefault("gap", "")
        data.setdefault("analysis", "")
        data.setdefault("risks", [])
        data.setdefault("stages", [])

        # M25 fields: provenance and the critique, whatever survived.
        data["llm_used"] = any(p in done for p in ("survey", "analysis", "planning"))
        data["passes"] = done
        data["web_results"] = len(research.get("results") or [])
        data["web_queries"] = queries
        data["critique"] = critique if isinstance(critique, dict) else None
        data["survey"] = survey_json if isinstance(survey, dict) else None
        # M29: the numbered references -- both rendered documents resolve
        # their [n] citations against this one list.
        data["sources"] = sources_list
        data["planner_errors"] = self.errors
        data["planner_error"] = self.errors[0] if self.errors else self.last_error
        if not data["llm_used"]:
            # The classic honest fallback framing, still true under M25.
            fb = fallback_plan(brief_text, self.spec)
            data.setdefault("analysis", fb["analysis"])
        return data

    # -- inputs -------------------------------------------------------------
    def _brief_text(self) -> str:
        raw = self.spec.raw if hasattr(self.spec, "raw") else {}
        brief = raw.get("brief") or raw.get("goal") or ""
        if isinstance(brief, dict):
            brief = json.dumps(brief, indent=2)
        parts = [str(brief)] if brief else []
        parts.append(f"task: {getattr(self.spec, 'task', '?')}")
        parts.append(
            f"target: {getattr(self.spec, 'metric', '?')} {getattr(self.spec, 'goal', '')}"
        )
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
    # M25: the survey's literature summary and the open questions.
    survey = plan.get("survey")
    if isinstance(survey, dict):
        if survey.get("summary"):
            lines += ["", "## Literature summary", "", str(survey["summary"]), ""]
        questions = survey.get("questions") or []
        if questions:
            lines += ["## Open questions", ""]
            lines += [f"- {q}" for q in questions if str(q).strip()]
    # M25: the critique, verbatim -- a plan that never met a reviewer is
    # exactly the artifact this module used to produce.
    critique = plan.get("critique")
    if isinstance(critique, dict) and critique:
        lines += ["", "## Self-critique", ""]
        if critique.get("verdict"):
            lines += [f"**Verdict**: {critique['verdict']}", ""]
        for key, title in (("missing", "Missing"), ("improvements", "Improvements")):
            items = critique.get(key) or []
            if items:
                lines += [f"### {title}", ""]
                lines += [f"- {i}" for i in items if str(i).strip()]
    # M25: provenance -- what actually ran, and what did not.
    lines += ["", "## Provenance", ""]
    passes = plan.get("passes") or []
    if passes:
        lines.append(f"- passes run: {', '.join(str(p) for p in passes)}")
    lines.append(f"- web results: {plan.get('web_results', 0)}")
    queries = plan.get("web_queries") or []
    for q in queries:
        lines.append(f"- query: {q}")
    errors = plan.get("planner_errors") or []
    for err in errors:
        lines.append(f"- error: {err}")
    if not passes:
        lines.append("- (nothing ran: neither the LLM nor the web was reachable)")
    # M29: References -- every [n] cited above resolves to entry n here.
    lines += _render_references(plan.get("sources"))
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
        "> **Binding contract.** This plan is the campaign's source of truth.",
        "> It is updated with measured progress after every experiment and",
        "> re-pushed to the campaign repository; a stage moves to Done only on",
        "> frozen-bench evidence.",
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
    # M25: the critique travels with the plan -- the reviewer's notes are
    # part of the artifact, not a private aside.
    critique = plan.get("critique")
    if isinstance(critique, dict) and critique:
        lines += ["", "## Review notes (planner self-critique)", ""]
        if critique.get("verdict"):
            lines.append(f"**Verdict**: {critique['verdict']}")
        for key, title in (("missing", "Missing"), ("improvements", "Improvements")):
            items = critique.get(key) or []
            if items:
                lines += ["", f"{title}:", ""]
                lines += [f"- {i}" for i in items if str(i).strip()]
    # M32: the progress block is the living part of the binding contract.
    # It is bounded by markers so the iterate loop can replace exactly this
    # section every iteration (plan.update_plan_progress) without touching
    # the reviewed strategy above it.
    lines += [
        "",
        "## Progress",
        "",
        "<!-- progress:start -->",
        "_The loop has not run an experiment yet; this section is updated",
        "and re-pushed after every iteration._",
        "<!-- progress:end -->",
    ]
    # M29: References -- the plan's [n] citations resolve to entry n here.
    lines += _render_references(plan.get("sources"))
    lines += [
        "",
        f"_(planner: {'LLM' if plan.get('llm_used') else 'offline fallback'}"
        + (f" -- {plan.get('planner_error')}" if plan.get("planner_error") else "")
        + f"; passes: {', '.join(str(p) for p in (plan.get('passes') or [])) or 'none'}"
        + f"; web results: {plan.get('web_results', 0)})_",
    ]
    return "\n".join(lines) + "\n"


def publish(
    root: Path, spec: Any, plan: dict[str, Any], *, push: bool, repo: str | None
) -> dict[str, str]:
    """Write RESEARCH.md + PLAN.md into ``root``; push both when asked.

    M28: a plan-only campaign whose brief named a repository must never end
    with ``push: skipped`` -- that was the exact silent failure of the
    tts-loop brief (bare repo name, no owner -> repo None -> skip).  When
    push is requested and no repo can be resolved, publish reports the
    concrete reason; the campaign's report.md carries it (M24 surfacing).
    """
    from onit.research.plan import ensure_repo_remote, push_to_git

    root = Path(root)
    research_path = root / "RESEARCH.md"
    research_path.write_text(render_research(plan, spec))
    plan_path = root / "PLAN.md"
    plan_path.write_text(render_comprehensive_plan(plan, spec))
    result = {"research": str(research_path), "plan": str(plan_path), "push": "skipped"}
    if not push:
        return result
    repo_error = getattr(getattr(spec, "plan", None), "repo_error", None)
    if not repo:
        reason = repo_error or "no repository named in the brief/spec"
        result["push"] = f"push failed: {reason}"
        return result
    try:
        ensure_repo_remote(root, repo)
        result["push"] = push_to_git(root, ["RESEARCH.md", "PLAN.md"])
    except Exception as exc:  # noqa: BLE001 -- a push failure is not fatal
        result["push"] = f"push error: {exc}"
    return result
