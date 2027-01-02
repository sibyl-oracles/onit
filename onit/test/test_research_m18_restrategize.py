"""M18: the critic must re-strategize, not repeat itself.

Regression tests for the campaign log where iterations 48-52 proposed the
identical lever (utmos -> epochs=6) every time: NullCritic ignored the
journal, failed optional deps were re-attempted on every resume chunk, and
the wall-guard checkpoint printed "loop stopped -- paused" like a quit.
"""

from __future__ import annotations

import json
from unittest import mock


from onit.research.critic import NullCritic
from onit.test.test_research_loop_m1_m6 import _spec as _base_spec


def _spec(**over):
    return _base_spec(**over)


class _FakeState:
    """Just enough of CampaignState for the critic: counter + journal."""

    def __init__(self, entries=None, prev_status=None, prev_metrics=None):
        self.data = {"iteration_counter": 0}
        self._entries = entries or []
        if prev_status is not None:
            self.data["iterations"] = [
                {"n": 1, "status": prev_status, "metrics": prev_metrics or {}}
            ]

    def journal_entries(self):
        return list(self._entries)


# ===========================================================================
# The critic reads the journal
# ===========================================================================


class TestCriticReadsJournal:
    def test_same_violation_does_not_repeat_the_same_lever(self):
        """iter 48-52 regression: utmos+wer violated -> epochs=6 every time."""
        c = NullCritic(_spec())
        # Journal says epochs=6 was already proposed for utmos.
        entries = [
            {
                "event": "hypothesis",
                "variable": "utmos",
                "params": {"variable": "utmos", "epochs": 6},
            }
        ]
        state = _FakeState(
            entries=entries,
            prev_status="constraint_violation",
            prev_metrics={"utmos": 1.05, "wer": 0.7},
        )
        raw = c.next_hypothesis(state, None)
        assert raw["params"] != {"variable": "utmos", "epochs": 6}, (
            "the critic re-proposed a lever the journal already tried"
        )
        assert raw["variable"] in ("utmos", "wer", "lr", "hidden", "epochs")

    def test_second_utmos_violation_advances_to_next_utmos_lever(self):
        c = NullCritic(_spec())
        entries = [
            {
                "event": "hypothesis",
                "variable": "utmos",
                "params": {"variable": "utmos", "epochs": 6},
            },
        ]
        state = _FakeState(
            entries=entries,
            prev_status="constraint_violation",
            prev_metrics={"utmos": 1.05},
        )
        raw = c.next_hypothesis(state, None)
        # The next untried utmos lever is the lr lever.  (M34: the stray
        # "variable" key no longer rides inside params -- it made
        # parse_hypothesis reject every violation-steered hypothesis.)
        assert raw["variable"] == "utmos"
        assert raw["params"] == {"lr": 3e-4}

    def test_no_violation_skips_tried_rotation_entries(self):
        c = NullCritic(_spec())
        entries = [
            {
                "event": "hypothesis",
                "variable": "epochs",
                "params": {"variable": "epochs", "epochs": 8},
            },
        ]
        state = _FakeState(entries=entries)
        raw = c.next_hypothesis(state, None)
        assert raw["params"] != {"variable": "epochs", "epochs": 8}

    def test_violated_key_is_not_part_of_the_lever(self):
        """The controller injects params['violated']; it must not make the
        same lever look untried (or tried) by canonicalization accident."""
        c = NullCritic(_spec())
        entries = [
            {
                "event": "hypothesis",
                "variable": "utmos",
                "params": {"variable": "utmos", "epochs": 6, "violated": ["utmos"]},
            }
        ]
        state = _FakeState(
            entries=entries,
            prev_status="constraint_violation",
            prev_metrics={"utmos": 1.05},
        )
        raw = c.next_hypothesis(state, None)
        assert raw["params"].get("epochs") != 6 or raw["variable"] != "utmos"

    def test_all_violation_levers_tried_falls_back_to_rotation(self):
        c = NullCritic(_spec())
        entries = [
            {
                "event": "hypothesis",
                "variable": "utmos",
                "params": {"variable": "utmos", "epochs": 6},
            },
            {
                "event": "hypothesis",
                "variable": "utmos",
                "params": {"variable": "utmos", "lr": 3e-4},
            },
            {
                "event": "hypothesis",
                "variable": "wer",
                "params": {"variable": "wer", "hidden": 192},
            },
            {"event": "hypothesis", "variable": "wer", "params": {"variable": "wer", "epochs": 10}},
            {"event": "hypothesis", "variable": "rtf", "params": {"variable": "rtf", "hidden": 96}},
            {
                "event": "hypothesis",
                "variable": "params_m",
                "params": {"variable": "params_m", "hidden": 96},
            },
        ]
        state = _FakeState(
            entries=entries,
            prev_status="constraint_violation",
            prev_metrics={"utmos": 1.05},
        )
        raw = c.next_hypothesis(state, None)  # must not raise
        assert raw["variable"]

    def test_state_without_journal_still_works(self):
        """The M0 test suite passes a bare namespace with no journal_entries;
        the critic must not crash on it."""
        c = NullCritic(_spec())
        state = type("S", (), {"data": {"iteration_counter": 0}})()
        raw = c.next_hypothesis(state, None)
        assert raw["variable"]

    def test_proposals_vary_across_violating_iterations(self):
        """The end-to-end property the log shows broken: a run of violating
        iterations must not see the same (variable, params) twice in a row
        while untried levers remain."""
        c = NullCritic(_spec())
        journal: list[dict] = []
        prev_metrics = {"utmos": 1.05, "wer": 0.7}
        seen = []
        for i in range(5):
            state = _FakeState(
                entries=journal,
                prev_status="constraint_violation" if i else None,
                prev_metrics=prev_metrics,
            )
            raw = c.next_hypothesis(state, None)
            key = (raw["variable"], json.dumps(raw["params"], sort_keys=True))
            assert key not in seen, f"iteration {i} repeated {key}"
            seen.append(key)
            journal.append({"event": "hypothesis", **raw})


# ===========================================================================
# Failed optional deps are cached, not re-attempted
# ===========================================================================


class TestDepsCacheFailedOptional:
    def _with_fake_task(self, monkeypatch):
        """A task manifest whose optional dep never installs (hermetic: the
        M34 env has utmosv2/jiwer really installed, which would mask the
        failure path)."""
        from onit.research import deps as deps_mod

        monkeypatch.setitem(
            deps_mod.TASK_DEPS,
            "tts-fake",
            {"required": [], "optional": {"fakemetric": "quality would be a proxy"}},
        )
        return "tts-fake"

    def test_failed_optional_not_reinstalled_on_resume(self, tmp_path, monkeypatch):
        from onit.research.deps import ensure_task_deps

        task = self._with_fake_task(monkeypatch)
        depjson = tmp_path / "deps.json"
        depjson.write_text(json.dumps({"failed": ["fakemetric"], "installed": [], "present": []}))
        events = []
        with (
            mock.patch("onit.research.deps.subprocess.run") as run,
            mock.patch("onit.research.deps._bootstrap_pip"),
        ):
            ensure_task_deps(
                task,
                root=tmp_path,
                progress=events.append,
            )
            # the failed optional dep must not run pip again
            specs = [
                (c.args[1] if len(c.args) > 1 else c.kwargs.get("pkg")) for c in run.call_args_list
            ]
            assert "fakemetric" not in [p for p in specs if p], (
                "a failed optional dep was re-attempted after resume"
            )
        phases = [(e.get("pkg"), e.get("phase")) for e in events if e.get("event") == "dep"]
        assert ("fakemetric", "proxy") in phases

    def test_first_failure_is_journaled_with_detail(self, tmp_path, monkeypatch):
        from onit.research.deps import ensure_task_deps

        task = self._with_fake_task(monkeypatch)
        proc = mock.Mock(returncode=1, stderr="no such package", stdout="")
        with (
            mock.patch("onit.research.deps.subprocess.run", return_value=proc),
            mock.patch("onit.research.deps._bootstrap_pip"),
            mock.patch("onit.research.deps._pip_available", return_value=True),
        ):
            ensure_task_deps(task, root=tmp_path, progress=lambda e: None)
        data = json.loads((tmp_path / "deps.json").read_text())
        assert "fakemetric" in data["failed"]


# ===========================================================================
# The wall-guard checkpoint is not a stop
# ===========================================================================


class TestGuardCheckpointLine:
    def test_guard_pause_is_not_worded_as_a_stop(self):
        from onit.ui.research_cmd import _progress_line

        line = _progress_line(
            {"event": "stop", "status": "paused", "reason": "wall clock guard (controller)"}
        )
        assert "loop stopped" not in line
        assert "checkpoint" in line or "resum" in line

    def test_real_stops_keep_the_stop_wording(self):
        from onit.ui.research_cmd import _progress_line

        line = _progress_line(
            {"event": "stop", "status": "stopped", "reason": "budget: max_iterations=50 reached"}
        )
        assert "loop stopped" in line
