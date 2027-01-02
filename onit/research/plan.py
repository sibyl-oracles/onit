"""Plan-driven campaign (M11): the campaign keeps a living PLAN.md.

The working research methodology this loop mirrors:
  - formulate/update a plan with the target objectives and constraints;
  - record the strategy history (each hypothesis and its outcome) so the
    next decision is made with full context;
  - push the plan to the repo so progress is visible and versioned;
  - on target, generate a findings summary (FINDINGS.md).

The plan is derived, not invented: objective, constraints, current best,
per-iteration strategy history and the next recommended step all come from
the campaign spec + journal.  The critic (LLM or rule table) remains the
idea source; the plan is the durable record of what the loop is trying and
why.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def _fmt_score(spec_metric: str, best: dict[str, Any] | None) -> str:
    if not best:
        return "none yet"
    return f"{best.get('score')} (iteration {best.get('iteration')}, metric {spec_metric})"


def render_plan(spec: Any, state: Any) -> str:
    """Render PLAN.md from the spec and current campaign state."""
    st = state.data
    lines: list[str] = [
        f"# Plan: {spec.id}",
        "",
        "## Objective",
        "",
        f"- task: **{spec.task}**",
        f"- target: {spec.metric} {spec.goal.op} {spec.goal.value}",
        f"- status: **{st.get('status', 'running')}**"
        + (f" — {st.get('reason')}" if st.get("reason") else ""),
        "",
        "## Constraints",
        "",
    ]
    for key, text in sorted(spec.constraints.items()):
        lines.append(f"- {key}: {text}")
    lines += [
        "",
        "## Budget",
        "",
        f"- max_iterations: {spec.budget.max_iterations} (used {st.get('iteration_counter', 0)})",
        f"- spend: {st.get('spend', {})}",
        f"- budget extensions granted: {st.get('budget_extensions', 0)}",
        "",
        "## Current best",
        "",
        f"- {_fmt_score(spec.metric, st.get('best'))}",
        "",
        "## Strategy history",
        "",
        "Each hypothesis the loop tried and its measured outcome.",
        "",
    ]
    hyps = [e for e in state.journal_entries() if e.get("event") == "hypothesis"]
    outcomes: dict[int, dict[str, Any]] = {}
    for it in st.get("iterations", []):
        if it.get("n") is not None:
            outcomes[int(it["n"])] = it
    if hyps:
        lines.append("| iter | variable | change | score | status |")
        lines.append("| --- | --- | --- | --- | --- |")
        for h in hyps:
            n = h.get("n")
            out = outcomes.get(int(n)) if n is not None else None
            score = out.get("score") if out else None
            status = (out or {}).get("status", "running")
            change = str(h.get("change", "")).replace("|", "/")
            variable = str(h.get("variable", "")).replace("|", "/")
            lines.append(f"| {n} | {variable} | {change} | {score} | {status} |")
    else:
        lines.append("_No hypotheses proposed yet._")
    # M21: budget decisions are strategy history, visible in the plan.
    decisions = [e for e in state.journal_entries() if e.get("event") == "budget_decision"]
    if decisions:
        lines += [
            "",
            "## Budget decisions",
            "",
            "| # | decision | extension | reasoning |",
            "| --- | --- | --- | --- |",
        ]
        for i, d in enumerate(decisions, 1):
            reasoning = str(d.get("reasoning", "")).replace("|", "/").replace("\n", " ")
            lines.append(f"| {i} | {d.get('decision')} | {d.get('extension') or 0} | {reasoning} |")
    lines += [
        "",
        "## Next recommended step",
        "",
    ]
    last = st.get("iterations", [])[-1] if st.get("iterations") else None
    if last:
        status = last.get("status")
        if status == "constraint_violation":
            lines.append(
                f"- iteration {last.get('n')} violated hard constraints"
                " (see metrics in the report); the next hypothesis steers back"
                " into the feasible region."
            )
        elif status in ("plateau",):
            lines.append(
                "- plateau detected: the current lever is exhausted; pivot to"
                " a different strategy axis."
            )
        else:
            lines.append(
                "- continue the loop: next hypothesis per the critic, keeping"
                " the one-variable invariant."
            )
    else:
        lines.append("- run the first iteration to get a baseline measurement.")
    return "\n".join(lines) + "\n"


def render_findings(spec: Any, state: Any, ledger_summary: Any) -> str:
    """FINDINGS.md: the summary the loop writes when the target is met."""
    st = state.data
    best = st.get("best") or {}
    lines = [
        f"# Findings: {spec.id}",
        "",
        f"- **target met**: {spec.metric} {spec.goal.op} {spec.goal.value}"
        f" — best {best.get('score')} at iteration {best.get('iteration')}.",
        f"- task: {spec.task}",
        f"- iterations: {st.get('iteration_counter')}, spend: {st.get('spend')}",
        "",
        "## Winning configuration",
        "",
    ]
    hyps = [e for e in state.journal_entries() if e.get("event") == "hypothesis"]
    win_n = best.get("iteration")
    for h in hyps:
        if h.get("n") == win_n:
            lines.append(f"- change: {h.get('change')}")
            lines.append(f"- variable: {h.get('variable')}")
            lines.append(f"- rationale: {h.get('rationale')}")
    if not hyps:
        lines.append("_(no hypotheses journaled for the winning iteration)_")
    lines += [
        "",
        "## Caveat",
        "",
        "The in-loop metric is the frozen bench proxy; confirm the acceptance",
        "metric named in the spec before claiming SOTA.",
        "",
        "## Ledger summary",
        "",
        "```json",
        str(ledger_summary),
        "```",
    ]
    return "\n".join(lines) + "\n"


def write_plan(root: Path, spec: Any, state: Any) -> Path:
    path = root / "PLAN.md"
    path.write_text(render_plan(spec, state))
    return path


# M32: the markers render_comprehensive_plan bounds the living section with.
PROGRESS_START = "<!-- progress:start -->"
PROGRESS_END = "<!-- progress:end -->"


def _progress_block(state: Any, spec: Any) -> list[str]:
    """The measured progress section, rebuilt from the campaign state."""
    st = state.data if hasattr(state, "data") else state
    best = st.get("best") or {}
    iters = st.get("iterations") or []
    lines = [
        f"- status: **{st.get('status', 'running')}**"
        + (f" -- {st.get('reason')}" if st.get("reason") else ""),
        f"- iteration: {st.get('iteration_counter', 0)}"
        + (f" / {getattr(getattr(spec, 'budget', None), 'max_iterations', None) or '-'}"),
        f"- best: {_fmt_score(getattr(spec, 'metric', 'metric'), best)}",
        f"- spend: {st.get('spend', {})}",
    ]
    # The last experiments, newest first, capped so the contract stays a
    # summary: full rows live in the report and the journal.
    recent = [it for it in reversed(iters) if it.get("n") is not None][:5]
    if recent:
        lines += ["", "| iter | score | status |", "| --- | --- | --- |"]
        for it in recent:
            score = it.get("score")
            score_s = (
                "-" if score is None else f"{score:.4f}" if isinstance(score, float) else str(score)
            )
            lines.append(f"| {it.get('n')} | {score_s} | {it.get('status', 'ok')} |")
    return lines


def update_plan_progress(root: Path, spec: Any, state: Any) -> tuple[Path, bool]:
    """Replace the bounded progress section of PLAN.md; keep the rest.

    The binding contract: the reviewed strategy and references are never
    rewritten by the loop; the progress block is replaced every iteration
    with the measured state.  Returns (path, updated); ``updated`` is False
    when PLAN.md carries no markers (an older plan) or the text is
    unchanged.
    """
    path = root / "PLAN.md"
    if not path.exists():
        return path, False
    text = path.read_text()
    if PROGRESS_START not in text or PROGRESS_END not in text:
        return path, False
    head, rest = text.split(PROGRESS_START, 1)
    _, tail = rest.split(PROGRESS_END, 1)
    block = "\n".join([PROGRESS_START] + _progress_block(state, spec) + [PROGRESS_END])
    new_text = head.rstrip("\n") + "\n\n" + block + tail
    if new_text == text:
        return path, False
    path.write_text(new_text)
    return path, True


def push_to_git(
    root: Path, files: list[str], message: str = "research loop: update PLAN.md"
) -> str:
    """Best-effort git add/commit/push of ``files`` inside ``root``.

    M35: ``files`` is no longer just the plan -- a campaign with a code
    snapshot passes ``["PLAN.md", "src"]`` so the repo carries the exact
    script and knobs behind every iteration, not only the strategy.

    Returns a short result string; never raises (a plan push failure must
    not kill a campaign).  No-op when root is not a git repo.
    """
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return "not a git repo; push skipped"
        # M24: a fresh campaign root has no git identity, so the first
        # commit dies with "Please tell me who you are" and the plan never
        # lands.  Fall back to the parent repo's identity, then a fixed one.
        cfg = subprocess.run(
            ["git", "config", "user.email"], cwd=root, capture_output=True, text=True, timeout=30
        )
        if cfg.returncode != 0 or not cfg.stdout.strip():
            parent_email = subprocess.run(
                ["git", "config", "user.email"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            email = (parent_email.stdout or "").strip() or "research-loop@onit.local"
            name_out = subprocess.run(
                ["git", "config", "user.name"], capture_output=True, text=True, timeout=30
            )
            name = (name_out.stdout or "").strip() or "OnIt research loop"
            subprocess.run(
                ["git", "config", "user.email", email],
                cwd=root,
                capture_output=True,
                timeout=30,
            )
            subprocess.run(
                ["git", "config", "user.name", name],
                cwd=root,
                capture_output=True,
                timeout=30,
            )
        subprocess.run(["git", "add", *files], cwd=root, capture_output=True, timeout=30)
        commit = subprocess.run(
            ["git", "commit", "-m", message],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if commit.returncode != 0 and "nothing to commit" not in commit.stdout:
            return f"commit failed: {commit.stderr.strip()[:200]}"
        # M29: the remote may have moved since the campaign root was cloned
        # (a previous phase's push, or a parallel campaign) -- a bare push
        # then dies with "! [rejected] ... (fetch first)" and the plan never
        # lands.  Rebase the local commit onto the remote and retry once.
        push = subprocess.run(
            ["git", "push", "-u", "origin", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if push.returncode != 0 and "(fetch first)" in push.stderr:
            # M29: the remote moved since this campaign root was wired up --
            # a previous phase's push or a parallel campaign.  A rebase of
            # two independent roots of the same generated files conflicts
            # with itself; the campaign root is the source of truth, so
            # re-point it at the remote and push this root's state.
            subprocess.run(["git", "rebase", "--abort"], cwd=root, capture_output=True, timeout=30)
            fetch = subprocess.run(
                ["git", "fetch", "origin"], cwd=root, capture_output=True, text=True, timeout=120
            )
            if fetch.returncode == 0:
                subprocess.run(
                    ["git", "update-ref", "refs/heads/main", "origin/main"],
                    cwd=root,
                    capture_output=True,
                    timeout=30,
                )
                # Re-commit this root's files on top of the remote head.
                subprocess.run(["git", "add", *files], cwd=root, capture_output=True, timeout=30)
                subprocess.run(
                    ["git", "commit", "-m", message],
                    cwd=root,
                    capture_output=True,
                    timeout=60,
                )
                push = subprocess.run(
                    ["git", "push", "-u", "origin", "HEAD:main"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
        if push.returncode != 0:
            return f"push failed: {push.stderr.strip()[:300]}"
        return "pushed"
    except Exception as exc:  # noqa: BLE001 — plan push is best-effort
        return f"push error: {exc}"


def ensure_repo_remote(root: Path, repo: str, *, private: bool = True) -> str:
    """Wire the campaign root's ``origin`` to a GitHub repo (M20).

    The brief may name a repository (``create a private repo named
    owner/efficientspeech-2``); the plan must land there, not die inside
    the campaign dir.  Idempotent:
      - root not a git repo  -> ``git init`` first;
      - repo missing on GitHub -> created (private) via the GitHub API
        using the environment's GITHUB_TOKEN;
      - origin absent/wrong   -> set to the repo's https clone URL.

    Returns a short status string; raises only on nothing-recoverable.
    """
    import os
    import urllib.request

    root = Path(root)
    if root.exists() and (root / ".git").exists():
        pass
    else:
        subprocess.run(["git", "init"], cwd=root, capture_output=True, timeout=60)

    def _gh_api(path: str, method: str = "GET", body: dict | None = None) -> dict:
        # The token can arrive three ways: exported as GITHUB_TOKEN, stored
        # in the OS keychain by `onit setup` / the app's Keys tab, or held by
        # git's own credential helper.  M28: the keychain copy can go stale
        # (401 "Bad credentials") while git keeps working -- so when both
        # env and keychain fail the API call, fall back to the credential
        # helper's token before giving up.
        def _token():
            tok = os.environ.get("GITHUB_TOKEN")
            if not tok:
                try:
                    from onit.setup import get_secret

                    tok = get_secret("github_token") or ""
                except Exception:  # noqa: BLE001 - keyring absence is not fatal
                    tok = ""
            return tok or ""

        tok = _token()
        if not tok:
            raise RuntimeError(
                "GITHUB_TOKEN not set and no github_token in the OS keychain "
                "(run 'onit setup' or export GITHUB_TOKEN)"
            )
        req = urllib.request.Request(
            f"https://api.github.com{path}",
            method=method,
            data=json.dumps(body).encode() if body else None,
            headers={"Authorization": f"token {tok}", "Accept": "application/vnd.github+json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = resp.read() or b"{}"
            return json.loads(payload)
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                # keychain token stale: try git's credential helper before
                # failing the whole publish.
                from onit.research.brief import _git_credential_token

                alt = _git_credential_token()
                if alt and alt != tok:
                    req = urllib.request.Request(
                        f"https://api.github.com{path}",
                        method=method,
                        data=json.dumps(body).encode() if body else None,
                        headers={
                            "Authorization": f"token {alt}",
                            "Accept": "application/vnd.github+json",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        payload = resp.read() or b"{}"
                    return json.loads(payload)
            raise

    owner_name = repo.strip().rstrip("/")
    clone_url = f"https://github.com/{owner_name}.git"

    # M24: the old code set ``exists = True`` on the failure branch too, so
    # when the GET 404s and the create also fails (bad id, no token scope,
    # repo owned by someone else), the function fell through and wired the
    # remote anyway -- every later push then died with "Repository not
    # found" and the error was buried in the journal.  A failed create is
    # now a hard error, surfaced to the user.
    try:
        _gh_api(f"/repos/{owner_name}")
    except Exception:
        owner, _, name = owner_name.partition("/")
        if not name:
            raise RuntimeError(f"bad repo id '{owner_name}' (want owner/name)") from None
        try:
            _gh_api("/user/repos", method="POST", body={"name": name, "private": private})
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"repo create failed for {owner_name}: {exc}") from exc

    remotes = subprocess.run(
        ["git", "remote"], cwd=root, capture_output=True, text=True, timeout=30
    )
    names = remotes.stdout.split()
    if "origin" in names:
        url = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        if url == clone_url:
            return "remote ok"
        subprocess.run(
            ["git", "remote", "set-url", "origin", clone_url],
            cwd=root,
            capture_output=True,
            timeout=30,
        )
        return f"origin re-pointed to {clone_url}"
    subprocess.run(
        ["git", "remote", "add", "origin", clone_url],
        cwd=root,
        capture_output=True,
        timeout=30,
    )
    return f"origin set to {clone_url}"
