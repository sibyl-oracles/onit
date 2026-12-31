"""Tests for Loop E milestones M1-M6 (docs/research-loop/RESEARCH_LOOP_PLAN.md).

Covers every module added after M0:
  M1  sota.py        -- SOTA table parsing, headroom, unverified filtering
  M2  critic.py      -- hypothesis schema, one-variable invariant, invariant 5
  M3  sandbox.py     -- wall clock, CPU, memory, disk envelopes; kill handling
  M4  bench.py       -- frozen protocol checksum, ledger, traceability
  M5  demo.py        -- demo build + self smoke test gate
  M6  tasks.py       -- real (tiny) TTS task: determinism, controller e2e,
                       constraint violations, report, resume
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from onit.research.spec import CampaignSpec, Goal, SpecError
from onit.research.campaign import CampaignController
from onit.research.critic import NullCritic, parse_hypothesis
from onit.research.sota import (
    SotaError,
    compute_headroom,
    parse_sota_table,
    write_sota_md,
)
from onit.research.bench import (
    BenchProtocol,
    Ledger,
    ProtocolFrozenViolation,
    frozen_protocol_guard,
    report as ledger_report,
)
from onit.research.sandbox import SandboxLimit, run_sandboxed

pytestmark = pytest.mark.timeout(120)

# M5/M6 drive a real (tiny) torch model.  torch is a deliberate heavy
# optional: CI installs [test,web,lint] and does not drag in a >800 MB
# framework to exercise a smoke-test gate.  These tests skip cleanly when
# torch is absent -- they fail loudly, not silently, when torch is present
# and the code is wrong.
try:  # pragma: no cover - import triage
    import torch as _torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

_requires_torch = pytest.mark.skipif(
    not _HAS_TORCH, reason="torch not installed (heavy optional extra)"
)


def _spec_dict(**over) -> dict:
    d = {
        "id": "m1-m6-test",
        "task": "null",
        "target": {"metric": "score", "goal": ">= 0.75"},
        "constraints": {"params": "< 10M"},
        "budget": {"max_iterations": 3},
    }
    d.update(over)
    return d


def _spec(**over) -> CampaignSpec:
    return CampaignSpec.from_dict(_spec_dict(**over))


# ===========================================================================
# M1: SOTA scout
# ===========================================================================


class TestSotaParsing:
    def test_basic_table_parses(self):
        entries = parse_sota_table(
            {
                "sota": [
                    {
                        "name": "Kokoro-82M",
                        "params": 82,
                        "rtf": 0.5,
                        "score": 4.4,
                        "metric": "MOS",
                        "license": "Apache-2.0",
                        "source": "https://example.com/kokoro",
                    }
                ]
            }
        )
        assert len(entries) == 1
        e = entries[0]
        assert e.name == "Kokoro-82M"
        assert e.params_m == 82.0
        assert e.score == 4.4
        assert e.verified

    def test_params_with_m_suffix(self):
        entries = parse_sota_table({"sota": [{"name": "x", "params": "18.2M"}]})
        assert entries[0].params_m == 18.2

    def test_missing_name_rejected(self):
        with pytest.raises(SotaError):
            parse_sota_table({"sota": [{"params": 5}]})

    def test_row_index_in_error(self):
        with pytest.raises(SotaError, match=r"sota\[2\]"):
            parse_sota_table({"sota": [{"name": "a"}, {"name": "b"}, {"bad": "row"}]})

    def test_unverifiable_number_marks_unverified(self):
        entries = parse_sota_table({"sota": [{"name": "x", "params": "unverified"}]})
        assert entries[0].params_m is None


class TestHeadroom:
    def _entries(self):
        return parse_sota_table(
            {
                "sota": [
                    {
                        "name": "BigModel",
                        "params": 336,
                        "rtf": 0.15,
                        "score": 4.5,
                        "metric": "MOS",
                        "source": "u1",
                    },
                    {
                        "name": "EdgeModel",
                        "params": 9,
                        "rtf": 0.9,
                        "score": 4.0,
                        "metric": "MOS",
                        "source": "u2",
                    },
                    {
                        "name": "TooSlow",
                        "params": 1,
                        "rtf": 1.7,
                        "score": 4.2,
                        "metric": "MOS",
                        "source": "u3",
                    },
                    {
                        "name": "Rumor",
                        "params": 2,
                        "rtf": 0.5,
                        "score": 4.9,
                        "metric": "MOS",
                        "source": "u4",
                        "verified": False,
                    },
                ]
            }
        )

    def test_best_in_constraints_respects_caps(self):
        h = compute_headroom(
            self._entries(),
            goal=Goal(op=">=", value=4.3),
            metric="MOS",
            constraints={"params": "< 10M", "rtf": "< 1.0"},
        )
        # TooSlow is excluded by RTF, BigModel by params, Rumor by verified
        assert h.best_in_constraints.name == "EdgeModel"
        assert h.best_overall.name == "BigModel"

    def test_gap_is_positive_when_target_above_sota(self):
        h = compute_headroom(
            self._entries(),
            goal=Goal(op=">=", value=4.3),
            metric="MOS",
            constraints={"params": "< 10M", "rtf": "< 1.0"},
        )
        assert h.gap_score == pytest.approx(0.3)

    def test_unverified_never_drives_headroom(self):
        h = compute_headroom(
            self._entries(),
            goal=Goal(op=">=", value=4.3),
            metric="MOS",
            constraints={"params": "< 10M", "rtf": "< 1.0"},
        )
        # 'Rumor' (4.9, unverified) must not be named anywhere
        assert "Rumor" not in h.statement
        assert h.best_in_constraints.name != "Rumor"

    def test_no_system_meets_constraints_is_said_plainly(self):
        h = compute_headroom(
            self._entries(),
            goal=Goal(op=">=", value=4.3),
            metric="MOS",
            constraints={"params": "< 0.5M"},
        )
        assert "No verified system" in h.statement
        assert h.best_in_constraints is None

    def test_sota_md_written(self, tmp_path):
        entries = self._entries()
        h = compute_headroom(
            entries,
            goal=Goal(op=">=", value=4.3),
            metric="MOS",
            constraints={"params": "< 10M"},
        )
        out = tmp_path / "sota.md"
        write_sota_md(entries, h, out, "tts")
        text = out.read_text()
        assert "# SOTA survey: tts" in text
        assert "## Headroom" in text
        assert "EdgeModel" in text
        assert "u1" in text  # sources carried through

    def test_the_real_sota_tts_campaign_spec_parses_and_reports_the_gap(self):
        """M1 acceptance: the shipped TTS campaign spec validates and the
        scout reports the verified, unclaimed gap it attacks."""
        repo_root = Path(__file__).resolve().parents[2]
        spec_path = repo_root / "campaigns" / "sota_tts.yaml"
        if not spec_path.exists():
            pytest.skip("campaigns/sota_tts.yaml not present")
        data = yaml.safe_load(spec_path.read_text())
        spec = CampaignSpec.from_dict(data)
        entries = parse_sota_table(data)
        h = compute_headroom(
            entries,
            goal=spec.goal,
            metric=spec.metric,
            constraints=spec.constraints,
        )
        assert spec.metric == "utmos"
        assert h.best_in_constraints is None  # no verified system in class
        assert "unclaimed territory" in h.statement


# ===========================================================================
# M2: critic (design agent)
# ===========================================================================


class TestCritic:
    def _raw(self, **over):
        d = {
            "change": "increase hidden size",
            "variable": "hidden",
            "expected_gain": 0.05,
            "rationale": "capacity is the binding constraint",
            "cost": "low",
            "risk_of_regression": "low",
            "how_to_measure": "frozen bench score",
            "params": {"hidden": 96},
        }
        d.update(over)
        return d

    def test_valid_hypothesis_parses(self):
        h = parse_hypothesis(self._raw(), _spec())
        assert h.variable == "hidden"
        assert h.expected_gain == 0.05

    def test_missing_key_rejected(self):
        raw = self._raw()
        del raw["how_to_measure"]
        with pytest.raises(SpecError, match="how_to_measure"):
            parse_hypothesis(raw, _spec())

    def test_nonnumeric_gain_rejected(self):
        with pytest.raises(SpecError, match="expected_gain"):
            parse_hypothesis(self._raw(expected_gain="large"), _spec())

    def test_nan_gain_rejected(self):
        with pytest.raises(SpecError, match="finite"):
            parse_hypothesis(self._raw(expected_gain=float("nan")), _spec())

    @pytest.mark.parametrize(
        "phrase",
        [
            "we can relax the constraint on params",
            "redefine the metric to something easier",
            "lower the goal to 4.0",
            "skip the benchmark this time",
            "drop the constraint entirely",
        ],
    )
    def test_invariant5_phrases_rejected(self, phrase):
        with pytest.raises(SpecError, match="invariant 5"):
            parse_hypothesis(self._raw(rationale=phrase), _spec())

    def test_null_critic_proposes_exactly_one_variable(self):
        c = NullCritic(_spec())
        state = type("S", (), {"data": {"iteration_counter": 0}})()
        raw = c.next_hypothesis(state, None)
        assert isinstance(raw["variable"], str) and raw["variable"]
        h = parse_hypothesis(raw, _spec())
        assert h.expected_gain >= 0

    def test_null_critic_rotates(self):
        c = NullCritic(_spec())
        state = type("S", (), {"data": {"iteration_counter": 0}})()
        first = c.next_hypothesis(state, None)["variable"]
        state.data["iteration_counter"] = 1
        second = c.next_hypothesis(state, None)["variable"]
        assert first != second

    def test_null_critic_levers_carry_runner_params(self):
        """M12 regression: the rotation must propose knobs the runner
        actually consumes.  The old rotation (lr_schedule/data_mix/depth/
        distillation/quantization) was silently ignored by the trainer, so
        every iteration measured the same default model."""
        c = NullCritic(_spec())
        state = type("S", (), {"data": {"iteration_counter": 0}})()
        for i in range(len(c.rotation)):
            state.data["iteration_counter"] = i
            raw = c.next_hypothesis(state, None)
            assert any(k in raw["params"] for k in ("epochs", "hidden", "lr")), (
                f"lever {i} carries no runner knob: {raw['params']}"
            )

    @_requires_torch
    def test_violated_iterations_count_as_measurements(self, tmp_path):
        """M12 regression: when the target metric is also a constraint and
        every iteration violates it, the loop must still record spend, best
        and per-iteration scores -- not run to budget with best=- and spend 0."""
        spec = _spec(
            id="m12-measure",
            task="tts-tiny",
            target={"metric": "score", "goal": ">= 0.99"},  # unreachable
            constraints={"params": "< 0.000001M"},  # impossible: model > 0
            budget={"max_iterations": 3},
        )
        res = CampaignController(spec, tmp_path / "c").run(max_wall_s=120)
        # M21: budget exhaustion now ends in "exhausted" (constraint
        # violations pivot the strategy each iteration until the pivot
        # limit fires) -- the point of the test is the recorded spend and
        # best, not the old terminal status.
        assert res["status"] in ("stopped", "exhausted", "concluded")
        # M21: the budget is a floor-plus-extensions now (grant=100, cap 3),
        # so pin the ceiling, not the exact count.
        assert res["iteration_counter"] <= 3 + 3 * 100
        # Spend is now recorded even for violating iterations.
        assert res["spend"]["wall_s"] > 0
        # best carries the (finite) measured score; status never target_met.
        assert res["best"] is not None
        assert res["best"]["score"] == max(
            it["score"] for it in res["iterations"] if it.get("score") is not None
        )
        assert all(it["status"] == "constraint_violation" for it in res["iterations"])

    @_requires_torch
    def test_violating_score_never_satisfies_target(self, tmp_path):
        """M12: a score from an iteration whose constraints failed must not
        stop the campaign as target_met -- the params constraint was violated
        even though the score cleared the goal."""
        spec = _spec(
            id="m12-notmet",
            task="tts-tiny",
            target={"metric": "score", "goal": ">= 0.1"},
            constraints={"params": "< 0.000001M"},  # always violated
            budget={"max_iterations": 3},
        )
        res = CampaignController(spec, tmp_path / "c").run(max_wall_s=120)
        assert res["status"] != "target_met"

    def test_broken_critic_does_not_crash_the_loop(self, tmp_path):
        """A critic that raises or returns garbage is journaled, and the
        campaign continues with the runner's defaults (plan 6.2)."""

        class BadCritic:
            def next_hypothesis(self, state, ledger):
                raise RuntimeError("critic exploded")

        root = tmp_path / "c"
        ctrl = CampaignController(_spec(), root, critic=BadCritic())
        res = ctrl.run(max_wall_s=60)
        assert res["iteration_counter"] == 3  # budget exhausted, not crashed
        assert any(
            ev.get("event") == "hypothesis_rejected"
            for ev in (json.loads(l) for l in (root / "journal.jsonl").read_text().splitlines())
        )


# ===========================================================================
# M3: sandbox
# ===========================================================================

_BOMB_DIR = Path("/tmp")


class TestSandbox:
    LIMIT = SandboxLimit(wall_clock_s=5, cpu_s=2, mem_mb=512, disk_mb=8)

    def _bomb(self, name, code):
        p = _BOMB_DIR / name
        p.write_text(code)
        return p

    def test_normal_command_passes(self):
        r = run_sandboxed([sys.executable, "-c", "print('ok')"], limit=self.LIMIT)
        assert r["returncode"] == 0
        assert not r["killed"]

    def test_cpu_bomb_killed_by_cpu_limit(self):
        bomb = self._bomb("loopE_cpu_bomb.py", "i = 0\nwhile True: i += 1\n")
        # A generous wall clock: on throttled CI runners a busy loop may
        # accumulate CPU slower than wall time, so the wall guard must not
        # win the race -- this test isolates the CPU rlimit.
        r = run_sandboxed(
            [sys.executable, str(bomb)],
            limit=SandboxLimit(wall_clock_s=60, cpu_s=2, mem_mb=512, disk_mb=8),
        )
        assert r["killed"]
        assert r["returncode"] < 0  # signal
        assert "cpu" in r["reason"] or r["returncode"] == -24

    def test_wall_clock_kills_runaway(self):
        bomb = self._bomb("loopE_wall_bomb.py", "import time\nwhile True: time.sleep(0.1)\n")
        r = run_sandboxed(
            [sys.executable, str(bomb)],
            limit=SandboxLimit(wall_clock_s=2, cpu_s=60, mem_mb=512, disk_mb=8),
        )
        assert r["killed"]
        assert "wall_clock" in r["reason"]
        assert r["wall_s"] < 4

    def test_disk_bomb_blocked_by_fsize(self):
        # SIGXFSZ ignored so the EFBIG OSError is the outcome (Linux's default
        # disposition for SIGXFSZ would kill the child with a signal instead
        # of letting the except clause catch it); writes are chunked to 1 MiB
        # so the buffer stays under the sandbox's memory cap -- a single 1 GB
        # allocation dies on RLIMIT_AS (512 MB) before FSIZE even fires.
        bomb = self._bomb(
            "loopE_disk_bomb.py",
            "import signal\n"
            "signal.signal(signal.SIGXFSZ, signal.SIG_IGN)\n"
            "f = open('big.bin','wb')\n"
            "try:\n"
            "    while True:\n"
            "        f.write(b'x' * (1024 * 1024))\n"
            "except OSError: raise SystemExit(3)\n",
        )
        r = run_sandboxed([sys.executable, str(bomb)], limit=self.LIMIT, cwd=_BOMB_DIR)
        assert r["returncode"] == 3  # child caught the EFBIG/OSError

    def test_spawn_failure_is_a_result_not_an_exception(self):
        r = run_sandboxed(["/nonexistent/binary/xyz"], limit=self.LIMIT)
        assert r["returncode"] == -1
        assert "spawn failed" in r["reason"]

    def test_sandbox_killed_iteration_journaled_and_loop_continues(self, tmp_path):
        bomb = self._bomb("loopE_bomb2.py", "i = 0\nwhile True: i += 1\n")
        spec = _spec(
            budget={"max_iterations": 2},
            sandbox={
                "command": [sys.executable, str(bomb)],
                "cpu_s": 1,
                "wall_clock_s": 5,
                "mem_mb": 512,
                "disk_mb": 8,
            },
        )
        ctrl = CampaignController(spec, tmp_path / "c")
        res = ctrl.run(max_wall_s=90)
        assert res["iteration_counter"] == 2
        assert all(it["status"] == "sandbox_killed" for it in res["iterations"])
        # best is untouched by killed iterations
        assert res["best"] is None


# ===========================================================================
# M4: frozen bench + ledger
# ===========================================================================


class TestFrozenBench:
    def test_checksum_is_stable(self):
        p1 = BenchProtocol("n", "m", "desc", lambda w, c: 0.5)
        p2 = BenchProtocol("n", "m", "desc", lambda w, c: 0.9)
        assert p1.sha256 == p2.sha256  # checksum covers the text, not the fn

    def test_different_text_different_checksum(self):
        p1 = BenchProtocol("n", "m", "v1", lambda w, c: 0.5)
        p2 = BenchProtocol("n", "m", "v2", lambda w, c: 0.5)
        assert p1.sha256 != p2.sha256

    def test_expected_mismatch_rejected(self):
        p = BenchProtocol("n", "m", "v1", lambda w, c: 0.5)
        with pytest.raises(ProtocolFrozenViolation):
            p.score(Path("."), {}, expected_sha="0" * 64)

    def test_frozen_guard_journals_once_then_enforces(self, tmp_path):
        p = BenchProtocol("n", "m", "v1", lambda w, c: 0.5)
        root = tmp_path / "c"
        sha1 = frozen_protocol_guard(p, root)
        assert sha1 == p.sha256
        assert (root / "bench" / "protocol.sha256").read_text() == p.sha256
        # an edited protocol must be refused
        p2 = BenchProtocol("n", "m", "v2-edited", lambda w, c: 0.5)
        with pytest.raises(ProtocolFrozenViolation, match="edited mid-campaign"):
            frozen_protocol_guard(p2, root)
        # the same protocol still passes
        assert frozen_protocol_guard(p, root) == sha1

    def test_ledger_roundtrip_and_best(self, tmp_path):
        led = Ledger(tmp_path / "ledger.csv")
        led.append(ts=1, iteration=1, metric="m", score=0.5, protocol_sha256="a", status="ok")
        led.append(ts=2, iteration=2, metric="m", score=0.7, protocol_sha256="a", status="ok")
        led.append(
            ts=3, iteration=3, metric="m", score=0.9, protocol_sha256="a", status="sandbox_killed"
        )
        rows = led.rows()
        assert len(rows) == 3
        best = led.best("m")
        assert float(best["score"]) == 0.7  # killed run excluded
        rep = ledger_report(led)
        assert rep["ok"] == 2
        assert rep["best"] == 0.7

    def test_every_controller_score_carries_the_protocol_checksum(self, tmp_path):
        ctrl = CampaignController(_spec(), tmp_path / "c")
        res = ctrl.run(max_wall_s=60)
        rows = ctrl.ledger.rows()
        assert len(rows) == res["iteration_counter"]
        shas = {r["protocol_sha256"] for r in rows}
        assert shas == {ctrl.protocol.sha256}
        assert (tmp_path / "c" / "bench" / "protocol.sha256").exists()


# ===========================================================================
# M5: demo builder
# ===========================================================================


@_requires_torch
class TestDemo:
    def _campaign(self, tmp_path, iters=2):
        spec = _spec(
            id="demo-test",
            task="tts-tiny",
            target={"metric": "score", "goal": ">= 0.9"},
            budget={"max_iterations": iters},
        )
        ctrl = CampaignController(spec, tmp_path / "c")
        res = ctrl.run(max_wall_s=90)
        return ctrl, res

    def test_demo_builds_and_passes_smoke(self, tmp_path):
        from onit.research.demo import build_demo

        ctrl, res = self._campaign(tmp_path)
        demo = build_demo(
            tmp_path / "c",
            spec_task="tts-tiny",
            report={"best": res["best"]},
        )
        assert demo is not None
        smoke = json.loads((demo / "smoke.json").read_text())
        assert smoke["ok"] is True
        for name in ("app.py", "model.pt", "README.md", "smoke.json"):
            assert (demo / name).exists()

    def test_demo_app_runs_manually(self, tmp_path):
        from onit.research.demo import build_demo

        ctrl, res = self._campaign(tmp_path)
        demo = build_demo(tmp_path / "c", spec_task="tts-tiny")
        out = demo / "manual.wav"
        r = subprocess.run(
            [
                sys.executable,
                str(demo / "app.py"),
                "--text",
                "onit built this demo",
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr
        assert out.exists() and out.stat().st_size > 1000

    def test_no_checkpoint_no_demo(self, tmp_path):
        from onit.research.demo import build_demo

        (tmp_path / "c").mkdir()
        assert build_demo(tmp_path / "c") is None

    def test_readme_carries_the_proxy_caveat(self, tmp_path):
        from onit.research.demo import build_demo

        ctrl, res = self._campaign(tmp_path)
        demo = build_demo(tmp_path / "c", spec_task="tts-tiny", report={"best": res["best"]})
        text = (demo / "README.md").read_text()
        assert "not a human MOS" in text
        assert "not a SOTA claim" in text


# ===========================================================================
# M6: real task end-to-end
# ===========================================================================


@_requires_torch
class TestTtsTinyTask:
    def test_registered(self):
        from onit.research.tasks import get_task

        t = get_task("tts-tiny")
        assert t["train"] and t["bench"] and t["protocol"]

    def test_unknown_task_rejected(self):
        from onit.research.tasks import get_task

        with pytest.raises(KeyError, match="unknown task"):
            get_task("does-not-exist")

    def test_train_bench_deterministic(self, tmp_path):
        from onit.research.tasks import get_task

        t = get_task("tts-tiny")
        ctx = {"hidden": 32, "epochs": 2, "seq_len": 24}
        t["train"](tmp_path / "a", ctx)
        b1 = t["bench"](tmp_path / "a", ctx)
        t["train"](tmp_path / "b", ctx)
        b2 = t["bench"](tmp_path / "b", ctx)
        assert b1 == b2

    def test_critic_variable_changes_outcome(self, tmp_path):
        from onit.research.tasks import get_task

        t = get_task("tts-tiny")
        t["train"](tmp_path / "a", {"hidden": 32, "epochs": 2})
        b1 = t["bench"](tmp_path / "a", {})
        t["train"](tmp_path / "b", {"hidden": 96, "epochs": 2})
        b2 = t["bench"](tmp_path / "b", {})
        assert b1["score"] != b2["score"]

    def test_bench_reports_params_and_rtf(self, tmp_path):
        from onit.research.tasks import get_task

        t = get_task("tts-tiny")
        t["train"](tmp_path / "a", {"hidden": 64, "epochs": 2})
        b = t["bench"](tmp_path / "a", {})
        assert b["params_m"] < 10  # the campaign constraint
        assert b["rtf"] < 1.0
        assert 0 < b["score"] < 1


@_requires_torch
class TestCampaignE2E:
    """Full M6 acceptance: the real task through the real controller."""

    def _spec(self, **over):
        return _spec(
            id="m6-e2e",
            task="tts-tiny",
            target={"metric": "score", "goal": ">= 0.80"},
            constraints={"params": "< 10M", "rtf": "< 1.0"},
            budget={"max_iterations": 3},
            **over,
        )

    def test_e2e_runs_ledger_report(self, tmp_path):
        ctrl = CampaignController(self._spec(), tmp_path / "c")
        res = ctrl.run(max_wall_s=100)
        assert res["iteration_counter"] == 3
        assert res["best"] is not None
        assert 0 < res["best"]["score"] < 1
        # ledger: one row per iteration, all with the frozen checksum
        rows = ctrl.ledger.rows()
        assert len(rows) == 3
        assert all(math.isfinite(float(r["score"])) for r in rows)
        # report written with the proxy caveat
        report = ctrl.write_report()
        text = report.read_text()
        assert "proxy" in text.lower()
        assert "ProtocolFrozenViolation" not in text

    def test_resume_mid_campaign(self, tmp_path):
        """Kill after 1 iteration; a fresh controller resumes from disk and
        completes the budget without reusing or losing iteration numbers."""
        root = tmp_path / "c"
        spec = self._spec()
        ctrl = CampaignController(spec, root)
        ctrl.step()
        n_after_kill = ctrl.state.data["iteration_counter"]

        ctrl2 = CampaignController(spec, root)
        res = ctrl2.run(max_wall_s=100)
        assert res["iteration_counter"] == 3
        nums = [it["n"] for it in res["iterations"]]
        assert nums == [1, 2, 3]
        assert n_after_kill == 1

    def test_target_met_stops_early(self, tmp_path):
        spec = _spec(
            id="m6-target",
            task="tts-tiny",
            target={"metric": "score", "goal": ">= 0.5"},
            constraints={"params": "< 10M", "rtf": "< 1.0"},
            budget={"max_iterations": 10},
        )
        ctrl = CampaignController(spec, tmp_path / "c")
        res = ctrl.run(max_wall_s=100)
        assert res["status"] == "target_met"
        assert res["iteration_counter"] < 10

    def test_constraint_violation_fails_the_iteration(self, tmp_path):
        """M10 (default patience=0): a constraint violation is journaled as
        feedback and the loop keeps searching -- it does NOT crash the
        campaign.  The iteration is marked constraint_violation and the
        campaign runs to its budget."""
        spec = _spec(
            id="m6-violation",
            task="tts-tiny",
            target={"metric": "score", "goal": ">= 0.5"},
            constraints={"params": "< 0.000001M"},  # impossible: model > 0
            budget={"max_iterations": 2},
        )
        res = CampaignController(spec, tmp_path / "c").run(max_wall_s=100)
        # M21: the budget stop is no longer terminal ("stopped") -- the
        # critic extends or concludes; either way the iteration budget was
        # reached and each iteration is a recorded constraint_violation.
        assert res["status"] in ("stopped", "concluded", "exhausted")
        # M21: extension grants move the ceiling; pin the bound, not the count.
        assert res["iteration_counter"] <= 2 + 3 * 100
        statuses = [it["status"] for it in res["iterations"]]
        # M21: the campaign kept searching after the original ceiling; every
        # recorded iteration is still a constraint_violation.
        assert statuses and set(statuses) == {"constraint_violation"}
        # The critic steering hint was journaled for each violation.
        journal = (tmp_path / "c" / "journal.jsonl").read_text()
        # M21: the campaign kept searching past the original ceiling; one
        # feedback entry per violating iteration, not a fixed count.
        assert journal.count("constraint_violation_feedback") == len(statuses)

    def test_constraint_patience_exhausted_pauses(self, tmp_path):
        """An explicit on_constraint_violation.patience pauses the campaign
        after that many *consecutive* violations, with the reason named."""
        spec = _spec(
            id="m6-patience",
            task="tts-tiny",
            target={"metric": "score", "goal": ">= 0.5"},
            constraints={"params": "< 0.000001M"},
            budget={"max_iterations": 10},
            stop={"on_constraint_violation": {"patience": 2}},
        )
        with pytest.raises(Exception, match="hard constraint violated"):
            CampaignController(spec, tmp_path / "c").run(max_wall_s=100)
        state = json.loads((tmp_path / "c" / "state.json").read_text())
        assert state["status"] == "paused"
        journal = (tmp_path / "c" / "journal.jsonl").read_text()
        assert "2 consecutive constraint violations" in journal
        # Only 2 iterations ran: patience fired before the budget of 10.
        assert state["iteration_counter"] == 2

    def test_run_campaign_via_subprocess_cli(self, tmp_path):
        spec_path = tmp_path / "campaign.yaml"
        spec_path.write_text(
            yaml.safe_dump(
                _spec_dict(
                    id="m6-cli",
                    task="tts-tiny",
                    target={"metric": "score", "goal": ">= 0.5"},
                    constraints={"params": "< 10M", "rtf": "< 1.0"},
                    budget={"max_iterations": 2},
                )
            )
        )
        root = tmp_path / "root"
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "onit.cli",
                "research",
                "run",
                str(spec_path),
                "--root",
                str(root),
            ],
            capture_output=True,
            text=True,
            timeout=110,
        )
        assert r.returncode == 0, r.stderr
        out = json.loads(r.stdout)
        assert out["status"] == "target_met"
        assert out["iterations"] <= 2  # goal >= 0.5 met in one iteration
        assert (root / "ledger.csv").exists()
        assert (root / "bench" / "protocol.sha256").exists()

    def test_status_cli_reflects_state(self, tmp_path):
        root = tmp_path / "c"
        ctrl = CampaignController(self._spec(), root)
        ctrl.step()
        from onit.research import cli as research_cli

        args = type("A", (), {"root": str(root)})()
        import io, contextlib

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = research_cli.execute(
                type("A", (), {"research_command": "status", "root": str(root)})()
            )
        assert rc == 0
        state = json.loads(buf.getvalue())
        assert state["iteration_counter"] == 1


class TestStalledCampaignVisibility:
    """M10.1: a campaign whose process died mid-iteration must be visible as
    stalled, not silently "running" with zero progress in status/report."""

    def _spec(self, **over):
        return _spec(
            id="m10-stall",
            task="tts-tiny",
            target={"metric": "score", "goal": ">= 0.80"},
            constraints={"params": "< 10M", "rtf": "< 1.0"},
            budget={"max_iterations": 3},
            **over,
        )

    @_requires_torch
    def test_orphaned_iteration_recovered_on_reload(self, tmp_path):
        """An iteration left status=running with a score (process died after
        the bench but before finish) is failed as orphaned when a fresh
        controller loads the state."""
        root = tmp_path / "c"
        spec = self._spec()
        ctrl = CampaignController(spec, root)
        ctrl.step()
        # Simulate the kill: last iteration stuck at running WITH a score.
        st = ctrl.state
        assert st.data["iterations"][-1]["status"] != "running"  # sanity
        st.data["iterations"][-1]["status"] = "running"
        st.save()
        (root / "state.json").write_text((root / "state.json").read_text())

        ctrl2 = CampaignController(spec, root)
        it = ctrl2.state.data["iterations"][-1]
        assert it["status"] == "orphaned"
        journal = (root / "journal.jsonl").read_text()
        assert "iteration_orphaned" in journal
        # The campaign still runs to completion afterwards.
        res = ctrl2.run(max_wall_s=100)
        assert res["iteration_counter"] == 3

    @_requires_torch
    def test_heartbeat_written_each_iteration(self, tmp_path):
        ctrl = CampaignController(self._spec(), tmp_path / "c")
        ctrl.run(max_wall_s=100)
        hb = ctrl.state.data.get("heartbeat")
        assert hb and hb["iteration"] >= 1
        assert ctrl.state.heartbeat_age() < 60
        journal = (tmp_path / "c" / "journal.jsonl").read_text()
        assert "heartbeat" in journal

    @_requires_torch
    def test_report_flags_stale_running_campaign(self, tmp_path):
        ctrl = CampaignController(self._spec(), tmp_path / "c")
        ctrl.step()
        # Forge a long-dead heartbeat while status still says running.
        ctrl.state.data["heartbeat"] = {
            "ts": time.time() - 7200,
            "iteration": 1,
            "pid": 12345,
        }
        ctrl.state.save()
        report = ctrl.write_report()
        text = report.read_text()
        assert "not progressing" in text
        assert "research resume" in text
        # And a fresh campaign (recent heartbeat) is not flagged.
        root2 = tmp_path / "fresh"
        ctrl2 = CampaignController(self._spec(), root2)
        ctrl2.run(max_wall_s=100)
        text2 = ctrl2.write_report().read_text()
        assert "not progressing" not in text2

    @_requires_torch
    def test_report_lists_iterations(self, tmp_path):
        ctrl = CampaignController(self._spec(), tmp_path / "c")
        ctrl.run(max_wall_s=100)
        text = ctrl.write_report().read_text()
        assert "## Iterations" in text
        assert "| 1 |" in text
        assert "| 3 |" in text
