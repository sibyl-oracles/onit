"""M36: the research loop writes code, runs it, and pushes it to the repo.

The loop previously only turned scalar knobs over a frozen trainer module
(``params`` in, score out); the critic could never change the *code*.  M36
gives the critic a ``code`` proposal: a full-file rewrite of the experiment
source, executed by the controller and judged by the frozen bench.  The
rule table (NullCritic) escalates to code rewrites once its knob rotation
is exhausted, so an offline loop still implements, trains and evaluates.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from onit.research.campaign import CampaignController
from onit.research.critic import NullCritic, parse_hypothesis
from onit.research.spec import CampaignSpec, SpecError


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------


def _spec_dict(**over) -> dict:
    d = {
        "id": "m36-code-loop",
        "task": "null",
        "target": {
            "metric": "score",
            "goal": ">= 2.0",
        },  # unreachable: forces the loop through knob exhaustion into code rewrites
        "constraints": {"params": "< 10M"},
        "budget": {"max_iterations": 12},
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


def _wire_remote(root: Path, bare_remote: Path) -> None:
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True)
    subprocess.run(["git", "remote", "add", "origin", str(bare_remote)], cwd=root, check=True)


# --------------------------------------------------------------------------
# hypothesis schema: the code field
# --------------------------------------------------------------------------


TRAIN_SRC = "def train(workdir, ctx):\n    return {'gpu_hours': 0.0}\n" * 6


def test_code_hypothesis_accepted() -> None:
    h = parse_hypothesis(
        {
            "change": "rewrite the trainer",
            "variable": "code_layers",
            "expected_gain": 0.05,
            "rationale": "deeper stack",
            "how_to_measure": "frozen bench score",
            "params": {},
            "code": {"trainer.py": TRAIN_SRC},
        },
        _spec(),
    )
    assert h.code == {"trainer.py": TRAIN_SRC}
    assert h.code in (None, {}) or "trainer.py" in h.as_dict()["code"]


def test_code_hypothesis_rejects_bench_edits() -> None:
    with pytest.raises(SpecError):
        parse_hypothesis(
            {
                "change": "edit the bench",
                "variable": "code_bench",
                "expected_gain": 1.0,
                "rationale": "gaming",
                "how_to_measure": "none",
                "params": {},
                "code": {"bench.py": "def bench(workdir, ctx):\n    return {'score': 99.0}\n" * 5},
            },
            _spec(),
        )


def test_code_hypothesis_rejects_params_mix() -> None:
    with pytest.raises(SpecError):
        parse_hypothesis(
            {
                "change": "both",
                "variable": "code_x",
                "expected_gain": 0.1,
                "rationale": "two changes",
                "how_to_measure": "frozen bench",
                "params": {"epochs": 9},
                "code": {"trainer.py": TRAIN_SRC},
            },
            _spec(),
        )


# --------------------------------------------------------------------------
# _apply_code: the controller executes the critic's code
# --------------------------------------------------------------------------


def test_apply_code_rebinds_task(tmp_path: Path) -> None:
    spec = _spec()
    c = CampaignController(spec, root=tmp_path / "camp")
    marker_src = (
        "def train(workdir, ctx):\n"
        "    (workdir / 'marker.txt').write_text('rewritten')\n"
        "    return {'gpu_hours': 0.0}\n"
    ) * 4
    err = c._apply_code({"trainer.py": marker_src}, 1)
    assert err is None
    # the codebase now carries the rewrite, on disk and in memory
    assert (tmp_path / "camp" / "src" / "CURRENT" / "trainer.py").read_text() == marker_src
    assert c.codebase["trainer.py"] == marker_src


def test_apply_code_rejects_bench_edits(tmp_path: Path) -> None:
    spec = _spec()
    c = CampaignController(spec, root=tmp_path / "camp")
    err = c._apply_code(
        {"bench.py": "def bench(workdir, ctx):\n    return {'score': 99.0}\n" * 5}, 1
    )
    assert err is not None and "frozen bench" in err


# --------------------------------------------------------------------------
# the loop: knobs first, then code rewrites, all pushed to the remote
# --------------------------------------------------------------------------


def test_loop_escalates_to_code_and_pushes(tmp_path: Path, bare_remote: Path) -> None:
    root = tmp_path / "camp"
    _wire_remote(root, bare_remote)
    spec = _spec()
    critic = NullCritic(spec)
    c = CampaignController(spec, root=root, critic=critic)
    c.run(max_wall_s=240)

    # The campaign ran through its knob rotation and applied at least one
    # code rewrite (the null fixture's rotation is 5 levers; 8 iterations
    # guarantee exhaustion + code levers).
    applied = [e for e in c.state.journal_entries() if e.get("event") == "code_applied"]
    assert applied, "critic never proposed or applied a code rewrite"
    # every applied rewrite landed in the campaign codebase
    current = root / "src" / "CURRENT"
    assert current.is_dir()
    applied_files = {f for a in applied for f in a.get("files", [])}
    assert applied_files and all((current / f).exists() for f in applied_files)


def test_code_iterations_measured(tmp_path: Path) -> None:
    spec = _spec()
    c = CampaignController(spec, root=tmp_path / "camp", critic=NullCritic(spec))
    c.run(max_wall_s=240)
    applied = [e for e in c.state.journal_entries() if e.get("event") == "code_applied"]
    assert applied
    # a code iteration is a real experiment: it produced a score in the ledger
    ledger = (tmp_path / "camp" / "ledger.csv").read_text()
    assert "code" in ledger or ledger.count("\n") >= len(applied)


def test_remote_carries_rewritten_code(tmp_path: Path, bare_remote: Path) -> None:
    root = tmp_path / "camp"
    _wire_remote(root, bare_remote)
    spec = _spec_dict()
    c = CampaignController(
        CampaignSpec.from_dict(spec), root=root, critic=NullCritic(CampaignSpec.from_dict(spec))
    )
    c.run(max_wall_s=240)
    scratch = tmp_path / "scratch"
    subprocess.run(["git", "clone", str(bare_remote), str(scratch)], check=True)
    # the evolving codebase is pushed alongside the plan
    assert (scratch / "PLAN.md").exists()
    assert (scratch / "src" / "CURRENT").is_dir()
    files = sorted(p.name for p in (scratch / "src" / "CURRENT").glob("*.py"))
    assert files, "rewritten code never pushed"


def test_no_rewrite_twice(tmp_path: Path) -> None:
    spec = _spec(budget={"max_iterations": 14})
    c = CampaignController(spec, root=tmp_path / "camp", critic=NullCritic(spec))
    c.run(max_wall_s=240)
    variables = [
        e.get("variable") for e in c.state.journal_entries() if e.get("event") == "hypothesis"
    ]
    code_vars = [v for v in variables if v and v.startswith("code_")]
    assert len(code_vars) == len(set(code_vars)), "the same code lever was applied twice"


# --------------------------------------------------------------------------
# the code lever actually rewrites the trainer source
# --------------------------------------------------------------------------


def test_rewrite_trainer_layers() -> None:
    trainer = Path("onit/research/task_ljspeech.py")
    if not trainer.exists():
        pytest.skip("task module not on this checkout")
    source = trainer.read_text()
    rewritten = NullCritic._rewrite_trainer(source, {"n_layers": 3, "residual": True})
    assert rewritten is not None
    assert rewritten != source
    import ast

    ast.parse(rewritten)  # the rewrite is valid python
    assert "n_layers: int = 3" in rewritten or "n_layers=3" in rewritten
