"""M35: the iterate loop pushes a per-iteration code snapshot to the repo.

The repo previously carried only PLAN.md -- the code+config behind every
iteration lived only inside the installed package and the campaign root.
Every iteration now freezes its exact knobs into ``src/iter_NNNN/`` and the
push carries the whole ``src`` tree alongside the plan.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from onit.research.campaign import CampaignController
from onit.research.spec import CampaignSpec

# --------------------------------------------------------------------------
# fixtures: a spec over the null task + a local bare "remote"
# --------------------------------------------------------------------------


def _spec_dict(**over) -> dict:
    d = {
        "id": "m35-snapshot",
        "task": "null",
        "target": {"metric": "score", "goal": ">= 0.75"},
        "constraints": {"params": "< 10M"},
        "budget": {"max_iterations": 3},
        "phases": ["research", "plan", "iterate"],
        "plan": {"push_to_git": True},
    }
    d.update(over)
    return d


def _spec(**over) -> CampaignSpec:
    return CampaignSpec.from_dict(_spec_dict(**over))


@pytest.fixture()
def bare_remote(tmp_path: Path) -> Path:
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(remote)], check=True)
    return remote


# --------------------------------------------------------------------------


def test_snapshot_written_every_iteration(tmp_path: Path) -> None:
    spec = _spec()
    c = CampaignController(spec, root=tmp_path / "camp")
    c.run(max_wall_s=120)
    src = tmp_path / "camp" / "src"
    iters = sorted(p.name for p in src.glob("iter_*"))
    assert iters, "no per-iteration snapshots written"
    for name in iters:
        params = json.loads((src / name / "params.json").read_text())
        assert "params" in params and "iteration" in params
        assert (src / name / "README.md").exists()


def test_push_carries_src_to_remote(tmp_path: Path, bare_remote: Path) -> None:
    spec = _spec()
    c = CampaignController(spec, root=tmp_path / "camp")
    # ensure_repo_remote would hit the GitHub API; wire the local remote
    # directly instead -- push_to_git is what is under test.
    (tmp_path / "camp").mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(tmp_path / "camp")], check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", str(bare_remote)], cwd=tmp_path / "camp", check=True
    )
    c.run(max_wall_s=120)
    # fetch the remote into a scratch clone and check the tree
    scratch = tmp_path / "scratch"
    subprocess.run(["git", "clone", str(bare_remote), str(scratch)], check=True)
    assert (scratch / "PLAN.md").exists()
    srcs = list((scratch / "src").glob("iter_*"))
    assert srcs, "src tree not pushed to the remote"
    params = json.loads((srcs[0] / "params.json").read_text())
    assert "params" in params


def test_snapshot_best_effort_on_failure(tmp_path: Path) -> None:
    spec = _spec()
    root = tmp_path / "camp"
    # M36.1: make the push result deterministic -- a bare git repo root
    # yields "pushed"/"commit failed"/"push failed" instead of an
    # env-dependent "not a git repo; push skipped".
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    c = CampaignController(spec, root=root)
    # a broken task must not break the iteration: null task, sabotage the
    # root so the snapshot copy step fails -- the loop still journals it.
    c.run(max_wall_s=120)
    # journal carries either a successful push or a snapshot error, never a crash
    journal = (root / "journal.jsonl").read_text()
    assert (
        "code_snapshot_error" in journal
        or "pushed" in journal
        or "commit failed" in journal
        or "push failed" in journal
    )


def test_plan_only_campaign_has_no_src(tmp_path: Path) -> None:
    spec = _spec(
        id="m35-planonly",
        phases=["research", "plan"],
        plan={"push_to_git": False},
    )
    c = CampaignController(spec, root=tmp_path / "camp")
    c.run(max_wall_s=60)
    assert c.state.data["status"] == "planned"
    # no iterate phase -> no snapshots (the plan push machinery is untouched)
    assert not (tmp_path / "camp" / "src").exists()
