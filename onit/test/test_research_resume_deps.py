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
"""M9 tests: task-dependency auto-install and campaign resume."""

import asyncio
import json

import pytest

from onit.research.deps import TASK_DEPS, _missing, ensure_task_deps
from onit.ui import commands


def _dispatch(text):
    return asyncio.run(commands.dispatch(None, text))


class TestDepsUnit:
    def test_missing_reports_only_real_gaps(self):
        assert _missing(["pytest", "no_such_pkg_xyz"]) == ["no_such_pkg_xyz"]

    def test_manifest_covers_shipped_tasks(self):
        assert set(TASK_DEPS) >= {"null", "tts-tiny", "tts-ljspeech"}
        assert "torch" in TASK_DEPS["tts-ljspeech"]["required"]
        # the real scorers are optional: their proxies are journaled, never fatal
        assert set(TASK_DEPS["tts-ljspeech"]["optional"]) == {"utmosv2", "jiwer"}

    def test_null_task_needs_nothing(self):
        out = ensure_task_deps("null")
        assert out["installed"] == [] and out["failed"] == []

    def test_install_and_proxy_paths(self, tmp_path, monkeypatch):
        calls = []

        class P:
            def __init__(self, rc):
                self.returncode = rc
                self.stderr = ""
                self.stdout = ""

        def fake_run(argv, **kw):
            calls.append(argv[-1])
            return P(0 if argv[-1] != "utmosv2" else 1)

        import onit.research.deps as deps

        monkeypatch.setattr(deps.subprocess, "run", fake_run)
        monkeypatch.setattr(deps, "_missing", lambda pkgs: list(pkgs))
        out = ensure_task_deps("tts-ljspeech", root=tmp_path, progress=lambda e: None)
        # torch/torchaudio/numpy "installed"; utmosv2 fails -> proxy, not fatal
        assert set(out["installed"]) >= {"torch", "torchaudio", "numpy"}
        assert "utmosv2" in out["failed"]
        assert any("utmos" in p for p in out["proxies"])
        # jiwer installs -> no proxy for wer
        assert not any("wer" in p for p in out["proxies"])
        journal = json.loads((tmp_path / "deps.json").read_text())
        assert journal["task"] == "tts-ljspeech"

    def test_required_failure_aborts(self, monkeypatch):
        import onit.research.deps as deps

        class P:
            returncode = 1
            stderr = "no wheels"

        monkeypatch.setattr(deps.subprocess, "run", lambda *a, **k: P())
        monkeypatch.setattr(deps, "_missing", lambda pkgs: list(pkgs))
        monkeypatch.setattr(deps, "_bootstrap_pip", lambda: None)
        with pytest.raises(RuntimeError, match="required packages failed"):
            ensure_task_deps("tts-tiny")

    def test_missing_pip_is_bootstrapped(self, monkeypatch):
        # A venv without the pip module ("No module named pip") must not fail
        # every install: ensurepip runs once, then pip installs proceed.
        import onit.research.deps as deps

        class P:
            def __init__(self, rc):
                self.returncode = rc
                self.stderr = ""
                self.stdout = ""

        calls: list[list[str]] = []
        bootstrapped = False

        def fake_run(argv, **kw):
            calls.append(list(argv))
            args = list(argv)
            # ensurepip (or uv) makes pip available from then on.
            if "ensurepip" in args:
                bootstrapped_after.append(True)
            # `pip --version` probe fails until ensurepip has run.
            if args[-2:-1] == ["pip"] and args[-1] == "--version":
                return P(0 if bootstrapped_after else 1)
            return P(0)

        bootstrapped_after: list[bool] = []

        monkeypatch.setattr(deps.subprocess, "run", fake_run)
        monkeypatch.setattr(deps, "_missing", lambda pkgs: list(pkgs))
        monkeypatch.setattr(deps.shutil, "which", lambda name: None)
        ensure_task_deps("tts-tiny")
        ensurepip_calls = [c for c in calls if "ensurepip" in c]
        assert ensurepip_calls, "bootstrap must run ensurepip when pip is missing"
        assert any("pip" in c and "install" in c for c in calls), "pip install ran"

    def test_bootstrap_failure_reports_pip_unavailable(self, tmp_path, monkeypatch):
        # When no bootstrap path works the error must name pip itself, not
        # a cryptic "required packages failed" with "No module named pip".
        import onit.research.deps as deps

        class P:
            returncode = 1
            stderr = "No module named pip"

        monkeypatch.setattr(deps.subprocess, "run", lambda *a, **k: P())
        monkeypatch.setattr(deps, "_missing", lambda pkgs: list(pkgs))
        monkeypatch.setattr(deps.shutil, "which", lambda name: None)
        with pytest.raises(RuntimeError, match="pip unavailable"):
            ensure_task_deps("tts-tiny", root=tmp_path, progress=lambda e: None)
        journal = json.loads((tmp_path / "deps.json").read_text())
        assert journal["bootstrap_failed"] is True
        assert "torch" in journal["failed"]

    def test_idempotent_present_packages_not_reinstalled(self, monkeypatch):
        import onit.research.deps as deps

        calls = []

        def fake_run(argv, **kw):
            calls.append(argv[-1])
            raise AssertionError("pip should not run for present packages")

        monkeypatch.setattr(deps.subprocess, "run", fake_run)
        monkeypatch.setattr(deps, "_missing", lambda pkgs: [])
        out = ensure_task_deps("tts-ljspeech")
        assert calls == [] and set(out["present"]) >= {"torch", "utmosv2", "jiwer"}


@pytest.fixture()
def paused_root(tmp_path):
    """A campaign paused mid-run: state exists with iterations done."""
    root = tmp_path / "root"
    _dispatch(
        f"\\research run docs/research-loop/campaign_null.yaml --root {root} --max-wall-s 0.01"
    )
    return root


class TestResume:
    def test_resume_named_root_continues(self, paused_root):
        state = json.loads((paused_root / "state.json").read_text())
        if state["status"] == "target_met":
            pytest.skip("smoke spec finished within the guard; nothing to resume")
        out = _dispatch(f"\\research resume {paused_root}")
        assert "Resuming" in out
        assert "Research campaign finished" in out

    def test_resume_target_met_is_reported_not_relaunched(self, tmp_path):
        root = tmp_path / "done"
        _dispatch(
            f"\\research run docs/research-loop/campaign_null.yaml --root {root} --max-wall-s 60"
        )
        out = _dispatch(f"\\research resume {root}")
        assert "already met its target" in out

    def test_resume_without_state(self, tmp_path):
        out = _dispatch(f"\\research resume {tmp_path}/empty")
        assert "no campaign state" in out

    def test_resume_picks_most_recent_campaign(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        monkeypatch.setenv("HOME", str(home))
        base = home / ".onit" / "research"
        for name, wall in (("old-camp", "0.01"), ("new-camp", "0.02")):
            d = base / name
            d.mkdir(parents=True)
            for f in ("state.json", "spec.json"):
                (d / f).write_text("{}")
        (base / "new-camp" / "state.json").write_text(
            json.dumps(
                {
                    "spec_id": "new-camp",
                    "phase": "iterate",
                    "iterations": [],
                    "spend": {"gpu_hours": 0.0, "usd": 0.0, "wall_s": 0.0},
                    "iteration_counter": 3,
                    "best": None,
                    "status": "paused",
                }
            )
        )
        # a valid spec so the resume actually launches
        (base / "new-camp" / "spec.json").write_text(
            json.dumps(
                {
                    "id": "new-camp",
                    "task": "null",
                    "target": {"metric": "nullscore", "goal": ">= 0.9"},
                    "constraints": {"params": "< 10M"},
                }
            )
        )
        # make old-camp older
        import os

        os.utime(base / "old-camp" / "state.json", (0, 0))
        out = _dispatch("\\research resume")
        # new-camp is the most recent; the run resumes from iteration 3
        assert "Resuming: iteration 3" in out

    def test_resume_with_no_campaigns(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        out = _dispatch("\\research resume")
        assert "no campaign under" in out


class TestRunResumeNote:
    def test_rerun_of_same_root_says_resuming(self, tmp_path):
        root = tmp_path / "root"
        first = _dispatch(
            f"\\research run docs/research-loop/campaign_null.yaml --root {root} --max-wall-s 0.01"
        )
        _ = first
        state = json.loads((root / "state.json").read_text())
        if state["status"] != "target_met":
            out = _dispatch(f"\\research run docs/research-loop/campaign_null.yaml --root {root}")
            assert "Resuming" in out
        else:
            out = _dispatch(
                f"\\research run docs/research-loop/campaign_null.yaml --root {root} --max-wall-s 60"
            )
            assert "Research campaign finished" in out
