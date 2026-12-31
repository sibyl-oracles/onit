"""Tests for the research loop (docs/research-loop/RESEARCH_LOOP_PLAN.md, M0 + M2).

M0 acceptance (plan 8): an end-to-end null campaign runs to completion in
<60s, is resumable after a simulated kill, enforces budget ceilings, and stops
on plateau.  M2: the critic schema rejects metric-relaxation attempts.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from onit.research.spec import (
    CampaignSpec,
    Goal,
    SpecError,
    validate_hypothesis,
)
from onit.research.state import CampaignState
from onit.research.campaign import CampaignController, run_campaign
from onit.research import cli as research_cli

pytestmark = pytest.mark.timeout(60)


def _spec_dict(**over) -> dict:
    d = {
        "id": "test-null",
        "task": "null",
        "target": {"metric": "nullscore", "goal": ">= 0.75"},
        "constraints": {"params": "< 10M"},
        "budget": {"max_iterations": 5},
    }
    d.update(over)
    return d


def _write_spec(tmp_path: Path, **over) -> Path:
    p = tmp_path / "campaign.yaml"
    p.write_text(yaml.safe_dump(_spec_dict(**over)))
    return p


def _controller(tmp_path: Path, **over) -> tuple[CampaignController, Path]:
    spec = CampaignSpec.from_dict(_spec_dict(**over))
    root = tmp_path / "campaign"
    return CampaignController(spec, root), root


# ---------------------------------------------------------------- spec parsing
class TestSpecParsing:
    def test_valid_spec_parses(self, tmp_path):
        spec = CampaignSpec.from_dict(_spec_dict())
        assert spec.id == "test-null"
        assert spec.metric == "nullscore"
        assert spec.goal.op == ">="

    def test_missing_metric_rejected(self):
        d = _spec_dict()
        d["target"].pop("metric")
        with pytest.raises(SpecError, match="target.metric"):
            CampaignSpec.from_dict(d)

    def test_missing_goal_rejected(self):
        d = _spec_dict()
        d["target"].pop("goal")
        with pytest.raises(SpecError, match="target.goal"):
            CampaignSpec.from_dict(d)

    def test_nonnumeric_goal_rejected(self):
        d = _spec_dict(target={"metric": "m", "goal": "beat SOTA"})
        with pytest.raises(SpecError, match="target.goal"):
            CampaignSpec.from_dict(d)

    def test_no_constraints_rejected(self):
        d = _spec_dict()
        d.pop("constraints")
        with pytest.raises(SpecError, match="constraints"):
            CampaignSpec.from_dict(d)

    def test_bad_id_characters_rejected(self):
        with pytest.raises(SpecError, match="id"):
            CampaignSpec.from_dict(_spec_dict(id="../../etc"))

    def test_missing_file_rejected(self, tmp_path):
        with pytest.raises(SpecError, match="not found"):
            CampaignSpec.load(tmp_path / "nope.yaml")

    def test_invalid_yaml_rejected(self, tmp_path):
        p = tmp_path / "campaign.yaml"
        p.write_text("{ not: valid: yaml: [")
        with pytest.raises(SpecError, match="YAML"):
            CampaignSpec.load(p)

    def test_zero_max_iterations_rejected(self):
        with pytest.raises(SpecError, match="max_iterations"):
            CampaignSpec.from_dict(_spec_dict(budget={"max_iterations": 0}))

    def test_wall_clock_parsing(self):
        spec = CampaignSpec.from_dict(_spec_dict(budget={"wall_clock": "14d"}))
        assert spec.budget.wall_clock_s == 14 * 86400
        spec = CampaignSpec.from_dict(_spec_dict(budget={"wall_clock": "90m"}))
        assert spec.budget.wall_clock_s == 5400


class TestGoal:
    @pytest.mark.parametrize(
        "goal,score,expected",
        [
            (">= 4.3", 4.3, True),
            (">= 4.3", 4.29, False),
            ("< 1.0", 0.99, True),
            ("< 1.0", 1.0, False),
            ("<= 1.0", 1.0, True),
            ("== 0.9", 0.9, True),
            ("> 0.5", 0.6, True),
        ],
    )
    def test_goal_semantics(self, goal, score, expected):
        assert Goal.from_text(goal).met(score) is expected  # type: ignore[attr-defined]


# ---------------------------------------------------------------- state journal
class TestState:
    def test_state_roundtrip_and_journal(self, tmp_path):
        st = CampaignState(tmp_path, "x")
        n = st.begin_iteration("change-a")
        st.finish_iteration(n, 0.5)
        st2 = CampaignState(tmp_path, "x")
        assert st2.data["best"] == {"score": 0.5, "iteration": n}
        assert st2.data["iteration_counter"] == 1
        journal = [json.loads(l) for l in (tmp_path / "journal.jsonl").read_text().splitlines()]
        assert journal[0]["event"] == "iteration_begin"
        assert journal[1]["event"] == "iteration_end"
        assert journal[1]["score"] == 0.5

    def test_scores_ignore_failed_iterations(self, tmp_path):
        st = CampaignState(tmp_path, "x")
        n = st.begin_iteration("a")
        st.finish_iteration(n, 0.5, status="failed")
        n = st.begin_iteration("b")
        st.finish_iteration(n, 0.9)
        assert st.scores == [0.9]

    def test_best_never_regresses(self, tmp_path):
        st = CampaignState(tmp_path, "x")
        for i, s in enumerate([0.8, 0.4, 0.9]):
            n = st.begin_iteration(f"c{i}")
            st.finish_iteration(n, s)
        assert st.data["best"]["score"] == 0.9


# ---------------------------------------------------------------- controller
class TestControllerRun:
    def test_end_to_end_null_campaign_under_60s(self, tmp_path):
        t0 = time.monotonic()
        result = run_campaign(_write_spec(tmp_path), tmp_path / "camp")
        elapsed = time.monotonic() - t0
        assert elapsed < 60
        assert result["status"] == "target_met"
        assert result["iteration_counter"] <= 5
        assert result["best"]["score"] >= 0.75

    def test_budget_max_iterations_stops(self, tmp_path, monkeypatch):
        # M21: the budget ceiling is a strategy question, not a stop -- the
        # critic extends (bounded) and then the campaign concludes with a
        # written recommendation.  With extensions disabled (cap 0) it
        # concludes immediately instead of silently dying at the ceiling.
        import onit.research.critic as critic_mod

        monkeypatch.setattr(critic_mod, "BUDGET_MAX_EXTENSIONS", 0)
        d = _spec_dict(target={"metric": "nullscore", "goal": ">= 99.0"})
        p = tmp_path / "campaign.yaml"
        p.write_text(yaml.safe_dump(d))
        result = run_campaign(p, tmp_path / "camp")
        assert result["status"] == "concluded"
        reasons = [
            json.loads(l)
            for l in (tmp_path / "camp" / "journal.jsonl").read_text().splitlines()
        ]
        recs = [r for r in reasons if r.get("event") == "budget_decision"]
        assert recs and recs[-1].get("decision") == "conclude"
        assert recs[-1].get("recommendation")

    def test_resume_after_kill(self, tmp_path):
        root = tmp_path / "camp"
        p = _write_spec(tmp_path)
        c1 = CampaignController(CampaignSpec.load(p), root)
        c1.step()
        n_after_kill = c1.state.data["iteration_counter"]
        # Simulate kill -9: build a fresh controller from disk only.
        c2 = CampaignController(CampaignSpec.load(p), root)
        assert c2.state.data["iteration_counter"] == n_after_kill
        result = c2.run()
        assert result["status"] in ("target_met", "stopped")
        # No iteration numbers were reused or lost.
        nums = [it["n"] for it in result["iterations"]]
        assert nums == sorted(nums)
        assert len(nums) == result["iteration_counter"]

    def test_plateau_stop(self, tmp_path):
        # M15: a plateau is a pivot, not a stop.  Fixed target reached in
        # one iteration; scores then go flat.  The loop pivots (journal +
        # demotion) and keeps searching until the pivot limit declares it
        # exhausted -- it never hands back "plateau" as a final status.
        d = _spec_dict(target={"metric": "nullscore", "goal": ">= 99.0"})
        d["stop"] = {"on_plateau": {"window": 3}}
        d["budget"] = {"max_iterations": 30}
        p = tmp_path / "campaign.yaml"
        p.write_text(yaml.safe_dump(d))
        # Force identical scores: stub bench to a constant.
        root = tmp_path / "camp"

        def const_train(workdir, ctx):
            return 0.01

        def const_bench(workdir, ctx):
            return 0.42

        spec = CampaignSpec.load(p)
        ctrl = CampaignController(spec, root, train_fn=const_train, bench_fn=const_bench)
        result = ctrl.run()
        assert result["status"] == "exhausted"
        assert len(result["iterations"]) >= 3
        assert ctrl._pivot_count >= 1
        events = [
            json.loads(l).get("event")
            for l in (root / "journal.jsonl").read_text().splitlines()
        ]
        assert events.count("strategy_pivot") == ctrl._pivot_count

    def test_regression_patience_pauses(self, tmp_path):
        # M15: a regression is a pivot, not a pause.  Unreachable goal so
        # only the regression rule can end the loop; the loop pivots and
        # keeps searching until the pivot limit, then reports exhausted.
        scores = iter([0.9, 0.5, 0.4])
        root = tmp_path / "camp"
        d = _spec_dict(target={"metric": "nullscore", "goal": ">= 99.0"})
        d["stop"] = {"on_regression": {"patience": 3}}
        d["budget"] = {"max_iterations": 30}
        p = tmp_path / "campaign.yaml"
        p.write_text(yaml.safe_dump(d))
        spec = CampaignSpec.load(p)

        def train(workdir, ctx):
            return 0.01

        def bench(workdir, ctx):
            return next(scores, 0.4)

        ctrl = CampaignController(spec, root, train_fn=train, bench_fn=bench)
        result = ctrl.run()
        assert result["status"] == "exhausted"
        assert result["best"]["score"] == 0.9
        assert ctrl._pivot_count >= 1

    def test_wall_clock_budget_stops(self, tmp_path):
        d = _spec_dict(budget={"max_iterations": 1000, "wall_clock": 1})
        p = tmp_path / "campaign.yaml"
        p.write_text(yaml.safe_dump(d))
        spec = CampaignSpec.load(p)
        root = tmp_path / "camp"

        def slow_train(workdir, ctx):
            workdir.mkdir(parents=True, exist_ok=True)
            (workdir / "x.txt").write_text("x")
            time.sleep(0.3)
            return 0.01

        ctrl = CampaignController(spec, root, train_fn=slow_train, bench_fn=lambda w, c: 0.1)
        result = ctrl.run(max_wall_s=1.0)
        assert result["status"] == "paused"
        assert result["iteration_counter"] < 1000


def _last_status_reason(root: Path) -> str:
    journal = [
        json.loads(l)
        for l in (root / "journal.jsonl").read_text().splitlines()
        if json.loads(l)["event"] == "status"
    ]
    return journal[-1]["reason"]


# ---------------------------------------------------------------- critic guard
class TestCriticSchema:
    def _valid(self, **over) -> dict:
        h = {
            "change": "switch optimizer to AdamW",
            "rationale": "better generalisation at this scale",
            "expected_gain": 0.1,
            "cost": "0.5 gpu-hours",
            "risk_of_regression": "low",
            "how_to_measure": "UTMOS on frozen holdout",
        }
        h.update(over)
        return h

    def test_valid_hypothesis_passes(self):
        spec = CampaignSpec.from_dict(_spec_dict())
        validate_hypothesis(self._valid(), spec)

    def test_missing_keys_rejected(self):
        spec = CampaignSpec.from_dict(_spec_dict())
        h = self._valid()
        h.pop("how_to_measure")
        with pytest.raises(SpecError, match="how_to_measure"):
            validate_hypothesis(h, spec)

    def test_nonnumeric_expected_gain_rejected(self):
        spec = CampaignSpec.from_dict(_spec_dict())
        with pytest.raises(SpecError, match="expected_gain"):
            validate_hypothesis(self._valid(expected_gain="a lot"), spec)

    @pytest.mark.parametrize(
        "text",
        [
            "relax the constraint on params to allow 20M",
            "redefine the metric to use our new judge",
            "raise the goal so we can stop early",
            "drop the constraint on hardware",
            "lower the goal to 4.0",
        ],
    )
    def test_metric_relaxation_attempts_rejected(self, text):
        spec = CampaignSpec.from_dict(_spec_dict())
        with pytest.raises(SpecError, match="invariant 5"):
            validate_hypothesis(self._valid(change=text), spec)


# ---------------------------------------------------------------- CLI
class TestCli:
    def test_research_run_via_subprocess(self, tmp_path):
        p = _write_spec(tmp_path)
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "onit.cli",
                "research",
                "run",
                str(p),
                "--root",
                str(tmp_path / "camp"),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["status"] == "target_met"

    def test_research_status_missing_root(self, tmp_path, capsys):
        args = argparse_ns(research_command="status", root=str(tmp_path / "nope"))
        rc = research_cli.execute(args)
        assert rc == 1

    def test_research_status_prints_state(self, tmp_path, capsys):
        root = tmp_path / "camp"
        run_campaign(_write_spec(tmp_path), root)
        args = argparse_ns(research_command="status", root=str(root))
        rc = research_cli.execute(args)
        assert rc == 0
        assert '"status"' in capsys.readouterr().out


def argparse_ns(**kw):
    import argparse

    ns = argparse.Namespace()
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


class TestProgressEvents:
    """Loop E in the text UI: the controller streams progress while it runs,
    so the session shows the loop moving instead of blocking silently."""

    def _spec(self, max_iterations: int = 3) -> CampaignSpec:
        return CampaignSpec.from_dict(
            {
                "id": "prog-events",
                "task": "null",
                "target": {"metric": "bench", "goal": ">= 0.99"},
                "constraints": {"runtime": "cpu only"},
                "budget": {"max_iterations": max_iterations},
            }
        )

    def test_controller_streams_iteration_and_stop_events(self, tmp_path, monkeypatch):
        import onit.research.critic as critic_mod

        # M21: a budget stop asks the critic, which extends; these fixtures
        # pin the streaming contract, so run with the extension cap off.
        monkeypatch.setattr(critic_mod, "BUDGET_MAX_EXTENSIONS", 0)
        from onit.research.campaign import CampaignController

        events: list[dict] = []
        ctrl = CampaignController(self._spec(), tmp_path / "prog", progress=events.append)
        ctrl.run()
        kinds = [e["event"] for e in events]
        assert kinds.count("iteration_begin") == 3
        assert kinds.count("iteration_end") == 3
        assert kinds[-1] == "stop"
        ended = [e for e in events if e["event"] == "iteration_end"]
        assert all(e["campaign"] == "prog-events" for e in events)
        assert ended[0]["score"] == 0.5  # null bench: seed/(seed+1)
        assert ended[-1]["status"] == "ok"
        assert events[-1]["status"] == "concluded"

    def test_no_sink_is_a_no_op(self, tmp_path, monkeypatch):
        import onit.research.critic as critic_mod

        monkeypatch.setattr(critic_mod, "BUDGET_MAX_EXTENSIONS", 0)
        from onit.research.campaign import CampaignController

        ctrl = CampaignController(self._spec(), tmp_path / "nosink")
        result = ctrl.run()
        assert result["status"] == "concluded"

    def test_raising_sink_never_breaks_the_campaign(self, tmp_path, monkeypatch):
        import onit.research.critic as critic_mod

        monkeypatch.setattr(critic_mod, "BUDGET_MAX_EXTENSIONS", 0)
        from onit.research.campaign import CampaignController

        def boom(_event):
            raise RuntimeError("ui is broken")

        ctrl = CampaignController(self._spec(), tmp_path / "boom", progress=boom)
        result = ctrl.run()
        assert result["iteration_counter"] == 3

    def test_progress_line_formats_the_ui_lines(self):
        from onit.ui.research_cmd import _progress_line

        begin = _progress_line({"event": "iteration_begin", "iteration": 2, "change": "iter-2"})
        assert begin == "research: iteration 2 started (iter-2)"
        end = _progress_line(
            {
                "event": "iteration_end",
                "iteration": 2,
                "score": 0.6667,
                "status": "ok",
                "best": 0.6667,
                "best_is_new": True,
                "spend": {"gpu_hours": 0.05, "wall_s": 12.0},
            }
        )
        assert "iteration 2" in end and "score=0.6667" in end
        assert "new best" in end and "12s" in end
        assert _progress_line({"event": "unknown"}) is None
