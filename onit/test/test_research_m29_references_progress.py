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
"""M29: references resolve, deeper corpus, live planner progress, end summary.

The tts-loop campaign published a plan whose prose cited [1]..[6] but which
carried no References section at all -- the citations pointed nowhere.  This
milestone pins the fix: the excerpt numbering IS the citation numbering, both
rendered documents carry a matching References list, the web corpus is deep
enough for a themed review, the planner's passes stream to the UI like tool
calls do, and a finished plan-only campaign ends with a detailed summary.
"""

from __future__ import annotations

import json
from pathlib import Path


from onit.research import planner as planner_mod
from onit.research.planner import (
    Planner,
    publish,
    render_comprehensive_plan,
    render_research,
    sources,
)


# -- helpers -----------------------------------------------------------------
def _fake_research(n: int = 8) -> dict:
    return {
        "results": [
            {"title": f"Paper {i}", "url": f"https://example.com/{i}", "content": "x" * 200}
            for i in range(1, n + 1)
        ],
        "errors": [],
        "queries": ["q1"],
    }


def _survey_reply() -> str:
    return json.dumps(
        {
            "summary": "A themed review citing [1] and [2].",
            "sota": [
                {
                    "name": "Kokoro-82M",
                    "score": 4.4,
                    "metric": "MOS",
                    "source": "https://example.com/1",
                }
            ],
            "questions": ["q?"],
        }
    )


def _analysis_reply() -> str:
    return json.dumps(
        {
            "gap": "the gap",
            "analysis": "reachable, with risks",
            "risks": ["r1"],
        }
    )


def _plan_reply() -> str:
    return json.dumps(
        {
            "sota": [
                {
                    "name": "Kokoro-82M",
                    "score": 4.4,
                    "metric": "MOS",
                    "source": "https://example.com/1",
                }
            ],
            "gap": "the gap",
            "analysis": "reachable",
            "risks": ["r1"],
            "stages": [
                {
                    "name": "baseline",
                    "goal": "g",
                    "steps": ["s1"],
                    "checkpoints": ["c"],
                    "fallback": "f",
                },
                {
                    "name": "capacity",
                    "goal": "g2",
                    "steps": ["s2"],
                    "checkpoints": ["c2"],
                    "fallback": "f2",
                },
            ],
        }
    )


class _Spec:
    id = "m29-test"
    task = "tts-ljspeech"
    metric = "utmos"
    goal = ">= 3.9"
    constraints = {"params": "< 1M"}
    budget = None
    raw = {"brief": "train a small TTS", "sota": ""}
    plan = None


# -- references --------------------------------------------------------------
def test_sources_match_excerpt_numbering():
    research = _fake_research(8)
    excerpts = planner_mod.corpus_text(research)
    refs = sources(research)[: len(excerpts)]
    assert len(refs) == 8
    assert refs[0]["n"] == 1 and refs[0]["title"] == "Paper 1"
    assert refs[7]["url"] == "https://example.com/8"
    # the excerpt block's [n] labels agree with the reference numbering
    assert excerpts[0].startswith("[1]")
    assert excerpts[7].startswith("[8]")


def test_research_md_carries_resolvable_references():
    plan = {
        "sota": [{"name": "Kokoro-82M", "score": 4.4, "metric": "MOS", "source": "u"}],
        "gap": "g",
        "analysis": "cites [1] and [3]",
        "risks": ["r"],
        "stages": [],
        "sources": sources(_fake_research(5)),
        "passes": ["web_research"],
    }
    text = render_research(plan, _Spec())
    assert "## References" in text
    assert "- [1] Paper 1 -- https://example.com/1" in text
    assert "- [3] Paper 3 -- https://example.com/3" in text


def test_plan_md_carries_resolvable_references():
    plan = {
        "gap": "g",
        "analysis": "a",
        "risks": [],
        "stages": [
            {"name": "s", "goal": "g", "steps": ["x"], "checkpoints": ["c"], "fallback": "f"}
        ],
        "sources": sources(_fake_research(4)),
        "passes": ["web_research"],
    }
    text = render_comprehensive_plan(plan, _Spec())
    assert "## References" in text
    assert "- [4] Paper 4 -- https://example.com/4" in text


def test_no_sources_no_fake_bibliography():
    plan = {"analysis": "a", "risks": [], "stages": [], "sources": [], "passes": []}
    text = render_research(plan, _Spec())
    assert "## References" not in text


# -- deeper corpus -----------------------------------------------------------
def test_research_queries_capped_at_six():
    brief = "train a TTS model on LJSpeech with UTMOS >= 3.9, params < 1M, RTF < 1"
    queries = planner_mod.research_queries(brief, _Spec())
    assert 1 <= len(queries) <= 6


def test_web_research_requests_8_per_query(monkeypatch):
    seen = {}

    class _WS:
        def __init__(self, max_results=0, timeout=0):
            seen["max_results"] = max_results

        def search_with_metadata(self, query):
            return {"query": query, "results": [], "count": 0, "source": "t", "success": True}

    monkeypatch.setattr(
        "onit.mcp.servers.tasks.web.search.web_search.WebSearch", _WS, raising=False
    )
    planner_mod.web_research(["q"])
    assert seen["max_results"] == 8


# -- live planner progress ---------------------------------------------------
def test_planner_streams_pass_events(monkeypatch):
    events = []
    calls = {"n": 0}

    async def ask(messages):
        calls["n"] += 1
        return [_survey_reply(), _analysis_reply(), _plan_reply()][calls["n"] - 1]

    monkeypatch.setattr(planner_mod, "web_research", lambda queries, **kw: _fake_research(6))
    p = Planner(_Spec(), ask=ask, progress=lambda e: events.append(e))
    p.run()
    stages = [e.get("stage") for e in events if e.get("event") == "plan_research"]
    assert stages[0] == "web"
    assert "survey" in stages and "analysis" in stages and "planning" in stages
    # the final web event carries the real counts
    web_events = [
        e for e in events if e.get("event") == "plan_research" and e.get("stage") == "web"
    ]
    assert web_events[-1]["results"] == 6
    assert (
        any(e.get("event") == "plan_research" and e.get("stage") == "critique" for e in events)
        or calls["n"] >= 3
    )


def test_planner_progress_never_breaks_the_run():
    def bad_progress(event):
        raise RuntimeError("ui down")

    async def ask(messages):
        return _analysis_reply()

    p = Planner(_Spec(), ask=ask, progress=bad_progress)
    data = p.run()
    assert data.get("analysis") == "reachable, with risks"


# -- campaign end summary ----------------------------------------------------
def _controller(root: Path, ask):
    from onit.research.campaign import CampaignController
    from onit.research.spec import CampaignSpec

    spec = CampaignSpec.from_dict(
        {
            "id": "m29-summary",
            "task": "null",
            "target": {"metric": "score", "goal": ">= 0.5"},
            "constraints": {"params": "< 1M"},
            "budget": {"max_iterations": 5},
            "plan": {"push_to_git": False},
            "phases": ["research", "plan"],
        }
    )
    return CampaignController(
        spec,
        root,
        train_fn=lambda workdir, ctx: 0.0,
        bench_fn=lambda workdir, ctx: 0.0,
        critic=type("C", (), {"ask": staticmethod(ask), "next_hypothesis": lambda self, s, l: 0})(),
    )


def test_journal_carries_passes_and_web_results(tmp_path: Path):
    async def ask(messages):
        return _analysis_reply()

    ctrl = _controller(tmp_path, ask)
    ctrl.run()
    events = ctrl.state.journal_entries()
    plan_phase = next(e for e in events if e.get("event") == "plan_phase")
    assert "passes" in plan_phase and "web_results" in plan_phase


def test_plan_summary_event_emitted(tmp_path: Path):
    from onit.research.campaign import CampaignController
    from onit.research.critic import NullCritic

    async def ask(messages):
        return _analysis_reply()

    seen = []
    orig_emit = CampaignController._emit

    def spy(self, event, **fields):
        if event == "plan_summary":
            seen.append(fields)
        return orig_emit(self, event, **fields)

    # M29: inject a deterministic critic so the test does not depend on a
    # model endpoint being reachable (the default critic is the LLM one).
    ctrl = _controller(tmp_path, ask)
    ctrl.critic = NullCritic(ctrl.spec)
    CampaignController._emit = spy
    try:
        ctrl.run()
    finally:
        CampaignController._emit = orig_emit
    assert seen, "plan_summary event never emitted"
    assert "references" in seen[0] and "stages" in seen[0]


# -- UI rendering ------------------------------------------------------------
def test_progress_line_renders_planner_passes():
    from onit.ui.research_cmd import _progress_line

    line = _progress_line({"event": "plan_research", "stage": "web", "queries": 6, "results": 40})
    assert "literature search" in line and "40" in line and "6" in line
    line = _progress_line({"event": "plan_research", "stage": "survey"})
    assert "survey" in line
    line = _progress_line(
        {
            "event": "plan_summary",
            "stages": 4,
            "references": 12,
            "web_results": 40,
            "passes": ["survey", "planning"],
        }
    )
    assert "4 stages" in line and "12 references" in line


def test_plan_completion_summary(tmp_path: Path):
    from onit.ui.research_cmd import _plan_completion_summary

    root = tmp_path / "camp"
    root.mkdir()
    (root / "state.json").write_text(
        json.dumps(
            {
                "status": "planned",
                "phase": "plan",
                "journal": [
                    {
                        "event": "plan_phase",
                        "passes": ["web_research", "survey", "planning"],
                        "web_results": 40,
                    },
                    {"event": "plan_summary", "stages": 4, "references": 12},
                    {"event": "plan_published", "result": {"push": "pushed", "repo": "o/r"}},
                ],
            }
        )
    )
    (root / "PLAN.md").write_text("# Plan")
    text = _plan_completion_summary(root)
    assert "campaign complete" in text
    assert "40 excerpts" in text
    assert "4 stages" in text and "12 numbered references" in text
    assert "PLAN.md" in text
    assert "o/r" in text


def test_plan_completion_summary_tolerates_missing_state(tmp_path: Path):
    from onit.ui.research_cmd import _plan_completion_summary

    text = _plan_completion_summary(tmp_path)
    assert "campaign complete" in text


# -- publish still lands both files -----------------------------------------
def test_publish_writes_references(tmp_path: Path):
    plan = {
        "analysis": "cites [2]",
        "risks": [],
        "stages": [],
        "sources": sources(_fake_research(3)),
        "passes": ["web_research"],
    }
    result = publish(tmp_path, _Spec(), plan, push=False, repo=None)
    research = (tmp_path / "RESEARCH.md").read_text()
    md = (tmp_path / "PLAN.md").read_text()
    assert "## References" in research and "- [2] Paper 2" in research
    assert "## References" in md
    assert result["push"] == "skipped"
