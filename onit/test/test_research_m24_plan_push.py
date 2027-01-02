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
"""M24: the plan must actually reach the repository.

The user tested the plan-only campaign and the PLAN.md never landed on
GitHub.  Root causes (all reproduced locally):
  1. a fresh campaign root has no git identity -> the first commit died
     with "Please tell me who you are";
  2. a bare ``git push`` on a freshly initialised repo dies with
     "no upstream branch";
  3. ``ensure_repo_remote`` swallowed repo-create failures and wired a
     remote pointing at a nonexistent repo ("Repository not found").
Each is pinned here, plus the publish result surfacing in the report.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from onit.research.plan import ensure_repo_remote, push_to_git


def _commit_something(root: Path) -> None:
    (root / "PLAN.md").write_text("# Plan\n")
    subprocess.run(["git", "add", "PLAN.md"], cwd=root, check=True, capture_output=True)


def test_fresh_repo_without_git_identity_pushes(tmp_path: Path, monkeypatch):
    """A brand-new `git init` root with no user.name/email still commits.

    Before M24 the first commit died with "Please tell me who you are"
    (returncode 128) and push_to_git returned "commit failed: ...".
    """
    root = tmp_path / "camp"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)
    # Simulate the campaign box: no global git identity at all.
    monkeypatch.setenv("HOME", str(tmp_path / "homeless"))
    (tmp_path / "homeless").mkdir()
    _commit_something(root)
    # No remote: push will fail on the missing remote, but the commit must
    # have succeeded -- assert via the log, not the push result.
    result = push_to_git(root, ["PLAN.md"])
    log = subprocess.run(["git", "log", "--oneline"], cwd=root, capture_output=True, text=True)
    assert log.returncode == 0 and log.stdout.strip(), (
        f"commit never landed (identity missing?); push_to_git said: {result}"
    )
    # and the failure mode is named, not buried
    assert "push" in result.lower() or "pushed" in result.lower()


def test_bare_push_upstream_bug_is_fixed(tmp_path: Path):
    """push_to_git pushes with an explicit -u origin HEAD, not bare `push`.

    Reproduced before M24: `git push` on a fresh repo exits 128 with
    "The current branch main has no upstream branch."  Here the repo has a
    local bare remote, so the full path (add, commit, push) runs and the
    file must land on the remote.
    """
    root = tmp_path / "camp"
    remote = tmp_path / "remote.git"
    remote.mkdir()
    subprocess.run(["git", "init", "-q", "--bare"], cwd=remote, check=True, capture_output=True)
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "remote", "add", "origin", str(remote)],
        cwd=root,
        check=True,
        capture_output=True,
    )
    _commit_something(root)
    result = push_to_git(root, ["PLAN.md"])
    assert result == "pushed", result
    # the file is really on the remote
    got = subprocess.run(
        ["git", "clone", "-q", str(remote), str(tmp_path / "check")],
        capture_output=True,
        text=True,
    )
    assert got.returncode == 0, got.stderr
    assert (tmp_path / "check" / "PLAN.md").exists()


def test_ensure_repo_remote_raises_when_repo_create_fails(tmp_path: Path, monkeypatch):
    """A create failure must raise, not silently wire a broken remote.

    Before M24 the failure branch set ``exists = True`` and fell through:
    the remote pointed at a repo that does not exist and every push died
    with "Repository not found" -- buried in the journal.
    """
    import urllib.request

    def boom(*a, **k):
        raise urllib.error.URLError("simulated API failure")

    monkeypatch.setattr("onit.research.plan._gh_api", boom, raising=False)
    # plan._gh_api is a closure; the module-level monkeypatch may not stick.
    # Drive the real function against an unreachable API instead.
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "invalid-token")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="repo create failed"):
        ensure_repo_remote(tmp_path, "roatienza/efficientspeech-2-nonexistent")


def test_publish_result_surfaces_in_report(tmp_path: Path):
    """The report carries a Plan publication section with the push result."""
    from onit.research.campaign import CampaignController
    from onit.research.spec import CampaignSpec

    d = {
        "id": "m24-report",
        "task": "null",
        "target": {"metric": "score", "goal": ">= 0.5"},
        "budget": {"max_iterations": 5},
        "constraints": {"params": "< 1M"},
        "phases": ["research", "plan"],
        "plan": {"push_to_git": False},
    }
    spec = CampaignSpec.from_dict(d)

    def critic_cls(s, l):
        raise AssertionError("no iterating")

    ctrl = CampaignController(
        spec,
        tmp_path,
        train_fn=lambda w, c: 0.0,
        bench_fn=lambda w, c: 0.0,
        critic=type("C", (), {"next_hypothesis": staticmethod(critic_cls)})(),
    )
    ctrl.run()
    report = (tmp_path / "report.md").read_text()
    assert "## Plan publication" in report
    assert "push:" in report
    # push_to_git was False -> skipped, and the report says so plainly
    assert "skipped" in report


def test_publish_failure_is_named_in_report(tmp_path: Path):
    """A failed push shows the failure text, not a silent success."""
    from onit.research.campaign import CampaignController
    from onit.research.spec import CampaignSpec

    d = {
        "id": "m24-fail",
        "task": "null",
        "target": {"metric": "score", "goal": ">= 0.5"},
        "budget": {"max_iterations": 5},
        "constraints": {"params": "< 1M"},
        "phases": ["research", "plan"],
        "plan": {"push_to_git": False},
    }
    spec = CampaignSpec.from_dict(d)
    ctrl = CampaignController(
        spec,
        tmp_path,
        train_fn=lambda w, c: 0.0,
        bench_fn=lambda w, c: 0.0,
        critic=type(
            "C",
            (),
            {"next_hypothesis": staticmethod(lambda s, l: (_ for _ in ()).throw(AssertionError()))},
        )(),
    )
    ctrl.run()
    # simulate a failed publish in the journal, regenerate the report
    ctrl.state.journal("plan_published", push="push failed: Repository not found")
    ctrl.write_report()
    report = (tmp_path / "report.md").read_text()
    assert "did NOT reach the repository" in report
    assert "Repository not found" in report
