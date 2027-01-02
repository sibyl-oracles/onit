# Copyright 2025 Rowel Atienza. All rights reserved.
# Apache License 2.0.
"""M20: the plan must be present and pushed -- PLAN.md visibility.

The campaign ran 122 iterations with no PLAN.md in the repo the brief
asked for.  Three gaps: push_to_git defaulted off, the brief never
parsed the repo name, and every plan-write failure was swallowed by
``except: pass``.  These tests pin the fixes.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from onit.research.brief import parse_brief
from onit.research.plan import ensure_repo_remote, write_plan
from onit.research.spec import CampaignSpec


BRIEF = (
    "train a TTS model with UTMOSv2 >= 3.9, params < 1M, RTF < 1.0, "
    "WER less than 3%, use LJSpeech, create a private repo named "
    "roatienza/efficientspeech-2."
)


# -- the brief parser names the repository -----------------------------------


def test_brief_parses_private_repo_named() -> None:
    spec = parse_brief(BRIEF)
    assert spec["plan"]["repo"] == "roatienza/efficientspeech-2"
    assert spec["plan"]["push_to_git"] is True


def test_brief_without_repo_has_no_repo_key() -> None:
    spec = parse_brief("train a TTS model with UTMOSv2 >= 3.9")
    assert "repo" not in spec["plan"] or spec["plan"].get("repo") is None
    assert spec["plan"]["push_to_git"] is True


def test_brief_repo_variant_wordings() -> None:
    for wording in (
        "UTMOSv2 >= 3.9, repo named alice/xyz",
        "UTMOSv2 >= 3.9, repository named alice/xyz",
        "UTMOSv2 >= 3.9, private repo named alice/xyz",
    ):
        assert parse_brief(wording)["plan"]["repo"] == "alice/xyz", wording


# -- the spec carries the plan config through --------------------------------


def test_spec_defaults_push_to_git_true() -> None:
    spec = CampaignSpec.from_dict(
        {
            "id": "m20d",
            "target": {"metric": "utmos", "goal": ">= 3.9"},
            "constraints": {"utmos": ">= 3.9"},
        }
    )
    assert spec.plan.push_to_git is True
    assert spec.plan.repo is None


def test_spec_carries_repo() -> None:
    spec = CampaignSpec.from_dict(
        {
            "id": "m20c",
            "target": {"metric": "utmos", "goal": ">= 3.9"},
            "constraints": {"utmos": ">= 3.9"},
            "plan": {"push_to_git": True, "repo": "a/b"},
        }
    )
    assert spec.plan.repo == "a/b"


# -- PLAN.md is written and its failures are visible --------------------------


def _mini_state(tmp_path: Path):
    from onit.research.state import CampaignState

    return CampaignState(tmp_path, "m20")


class _StubCritic:
    """Minimal critic: one hypothesis, no state reads."""

    rotation = []

    def next_hypothesis(self, state, ledger):
        return {
            "variable": "epochs",
            "change": "6->8",
            "params": {"epochs": 8},
            "rationale": "stub",
        }


def test_write_plan_creates_plan_md(tmp_path: Path) -> None:
    spec = CampaignSpec.from_dict(
        {
            "id": "m20",
            "target": {"metric": "utmos", "goal": ">= 3.9"},
            "constraints": {"utmos": ">= 3.9"},
        }
    )
    state = _mini_state(tmp_path)
    path = write_plan(tmp_path, spec, state)
    assert path.exists()
    assert "# Plan: m20" in path.read_text()


def test_plan_error_is_journaled_not_swallowed(tmp_path: Path) -> None:
    """The controller must journal a plan failure, never eat it silently."""
    from onit.research.campaign import CampaignController

    spec = CampaignSpec.from_dict(
        {
            "id": "m20fail",
            "target": {"metric": "utmos", "goal": ">= 3.9"},
            "constraints": {"utmos": ">= 3.9"},
        }
    )
    ctrl = CampaignController(spec=spec, root=tmp_path, critic=_StubCritic())
    with (
        mock.patch("onit.research.plan.write_plan", side_effect=OSError("disk full")),
        mock.patch.object(type(ctrl), "_check_stop_rules"),
    ):
        try:
            ctrl.step()
        except Exception:
            pass
        entries = ctrl.state.journal_entries()
        plan_errors = [e for e in entries if e.get("event") == "plan_error"]
        assert plan_errors, "plan write failure must be journaled"


# -- the repo remote wiring ----------------------------------------------------


def test_ensure_repo_remote_sets_origin(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, capture_output=True)
    with (
        mock.patch.dict("os.environ", {"GITHUB_TOKEN": "t"}),
        mock.patch("urllib.request.urlopen") as ur,
    ):
        ur.return_value.__enter__.return_value.read.return_value = b"{}"
        result = ensure_repo_remote(tmp_path, "owner/efficientspeech-2")
    url = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert url == "https://github.com/owner/efficientspeech-2.git"
    assert "origin" in result


def test_ensure_repo_remote_is_idempotent(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, capture_output=True)
    env = {"GITHUB_TOKEN": "t"}
    with mock.patch.dict("os.environ", env), mock.patch("urllib.request.urlopen") as ur:
        ur.return_value.__enter__.return_value.read.return_value = b"{}"
        ensure_repo_remote(tmp_path, "owner/r1")
        again = ensure_repo_remote(tmp_path, "owner/r1")
    assert again == "remote ok"


def test_ensure_repo_remote_no_token_fails_loudly(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, capture_output=True)
    env = {"GITHUB_TOKEN": ""}
    with mock.patch.dict("os.environ", env, clear=False):
        # M24: a missing token must fail LOUDLY, not silently wire a broken
        # remote that makes every later push die with "Repository not
        # found".  The old contract (return a string, never raise) is the
        # bug the user hit: the plan never reached the repo and nothing
        # said why.
        with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
            ensure_repo_remote(tmp_path, "owner/r2")


def test_ensure_repo_remote_creates_missing_repo(tmp_path: Path) -> None:
    """A 404 on GET /repos must trigger a POST /user/repos create."""
    import subprocess
    import urllib.error

    subprocess.run(["git", "init"], cwd=tmp_path, capture_output=True)
    created: dict = {}

    def fake_urlopen(req, timeout=60):
        path = req.full_url
        if path.endswith("/repos/owner/r3"):
            raise urllib.error.HTTPError(path, 404, "nope", {}, None)
        if path.endswith("/user/repos"):
            created["post"] = json.loads(req.data.decode())
            resp = mock.Mock()
            resp.read.return_value = b"{}"
            resp.__enter__ = lambda s: resp
            resp.__exit__ = lambda s, *a: False
            return resp
        raise AssertionError(path)

    with (
        mock.patch.dict("os.environ", {"GITHUB_TOKEN": "t"}),
        mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
    ):
        ensure_repo_remote(tmp_path, "owner/r3")
    assert created["post"]["name"] == "r3"
    assert created["post"]["private"] is True
