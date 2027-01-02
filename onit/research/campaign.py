"""Campaign controller (plan 3, 5, 7): phases -> budget -> stop conditions.

The controller owns the loop invariants no matter what the model proposes
(plan 7):
  1. one variable changed per iteration (recorded in the journal);
  2. every score measured by the frozen bench, never by the proposer;
  3. budget ceilings kill the run, journaled;
  4. plateau / regression / target stop conditions evaluated per iteration;
  5. the critic may not relax constraints or redefine the metric.

Crash safety: state.json + journal.jsonl are updated atomically after every
step; a kill -9 mid-iteration leaves the previous consistent state and
``run`` resumes from it (M0 acceptance test).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from onit.research.runner import bench_null, train_null
from onit.research.spec import CampaignSpec
from onit.research.state import CampaignState

# M15: how many strategy pivots (plateau or regression) the loop may
# execute before it declares the campaign exhausted.  The manual loop
# tries lever after lever until something moves the metric; the auto-loop
# now does the same.  8 pivots = 8 distinct strategy axes tried.
PIVOT_LIMIT = 8

# M32: minimum wall-clock the campaign gets for the plan phase.  A guard
# shorter than this still buys the full plan phase -- the guard caps the
# iterate loop.
PLAN_PHASE_FLOOR_S = 600.0


from onit.research.plan import PROGRESS_START as _PROGRESS_START

# Back-compat re-export: modules that check for the binding-contract
# markers import PROGRESS_START from the controller (M32).
PROGRESS_START = _PROGRESS_START


class StopSignal(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


# Heartbeats older than this (with the stamped iteration still unfinished)
# mean the campaign process is gone or hung; the report says so (M10.1).
_STALE_S = 30 * 60


class CampaignController:
    """Deterministic orchestration of one research campaign."""

    def __init__(
        self,
        spec: CampaignSpec,
        root: Path,
        *,
        bench_fn: Callable[[Path, dict[str, Any]], float] | None = None,
        train_fn: Callable[[Path, dict[str, Any]], float] | None = None,
        critic: Any | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.spec = spec
        self.root = Path(root)
        self.state = CampaignState(self.root, spec.id)
        self._recover_orphaned_iterations()
        # M36: the evolving codebase.  ``self.codebase`` maps relative file
        # name -> current source for the experiment modules the critic may
        # rewrite.  It is seeded by _resolve_task from the task module and
        # updated by every accepted code hypothesis; the frozen bench is
        # never in it.  Must exist BEFORE _resolve_task seeds it.
        self.codebase: dict[str, str] = {}
        # Task resolution (M6): spec.task names a registry entry; the null
        # task stays the default and the fixture callables still win if the
        # caller injected them (back-compat with the M0 test suite).
        self.task = self._resolve_task()
        self._train_injected = train_fn
        self._bench_injected = bench_fn
        self._train = train_fn or self._train_default
        self._bench = bench_fn or self._bench_default
        # Critic (M2, M19): the LLM design agent when a model endpoint is
        # reachable (it reads the real experiment history and reasons about
        # what to try next); the deterministic rule table otherwise.  Both
        # are validated identically by the controller -- an injected critic
        # still wins outright for tests.
        if critic is not None:
            self.critic = critic
        else:
            from onit.research.critic import make_default_critic

            self.critic = make_default_critic(spec, root=self.root)
        # Consecutive hard-constraint-violating iterations (M10).  A
        # violation is feedback for the critic, not a fatal stop: the loop
        # keeps searching until the budget/plateau/regression rules stop it,
        # or `stop.on_constraint_violation.patience` (default 0 = never)
        # violations land back to back.
        self._violation_streak = 0
        # Metrics violated by the last measured iteration; the critic reads
        # this to aim its next hypothesis at the failing constraint.
        self._critic_violation: list[str] = []
        # M11: strategy pivots executed (plateau -> journal + lever demotion).
        self._pivot_count = 0
        # M34: how many iterations earlier launches already measured.  The
        # pivot rules compare the score tail against the best-before-window;
        # a resume that replays them against unchanged checkpointed scores
        # burns the PIVOT_LIMIT budget without running new experiments.
        self._evaluated_at_launch = len(
            [it for it in self.state.data.get("iterations", []) if it.get("score") is not None]
        )
        # M21: budget extensions granted by the critic.  A budget ceiling is
        # a strategy question, not a stop condition -- see _on_budget_stop.
        # The count lives in the checkpointed state: without persistence,
        # every resume would re-grant the extension budget from zero and
        # the cap would be fiction.
        self._extension_count = int(self.state.data.get("budget_extensions", 0))
        # M21: a budget extension raises the ceiling; the raised ceiling is
        # checkpointed in state.json because spec.json is re-read from disk
        # on every resume (spec edits should not be silently lost, but a
        # granted extension is a controller decision, not a spec edit).
        persisted_max = self.state.data.get("budget_max_iterations")
        if persisted_max and persisted_max > self.spec.budget.max_iterations:
            self.spec.budget.max_iterations = int(persisted_max)
        # Frozen bench + ledger (M4).  Created lazily on first step so a
        # campaign that is only introspected does not touch the disk.
        self._protocol = None
        self._ledger = None
        # Progress sink (Loop E in the text UI): called after every state
        # mutation worth showing while the controller iterates.  Fire and
        # forget -- a raising sink must never break a campaign, so callers
        # get an exceptions-swallowing wrapper (see _emit).
        self._progress = progress

    # -- progress emission --------------------------------------------------
    def _emit(self, event: str, **fields: Any) -> None:
        """Push one progress event to the sink, if any, and never raise.

        The campaign must survive a broken UI: the sink is the observer here,
        not a participant, and a text UI that cannot print is no reason to
        lose an experiment.
        """
        if self._progress is None:
            return
        try:
            self._progress({"event": event, "campaign": self.spec.id, **fields})
        except Exception:
            pass

    # -- crash recovery -----------------------------------------------------
    def _recover_orphaned_iterations(self) -> None:
        """Mark iterations left status="running" by a dead process.

        The crash-safety contract guarantees state.json is consistent, but
        the last iteration can be mid-flight when the process died (kill -9,
        OOM, closed terminal).  Such an entry has a score but status
        "running" forever -- the report then reads "running, best none" with
        no progress.  On (re)construction, any finished-score entry stuck at
        "running" is failed as ``orphaned`` so the ledger and stop rules see
        an honest history (M10.1).
        """
        changed = False
        for it in self.state.data["iterations"]:
            if it.get("status") == "running" and "score" in it:
                it["status"] = "orphaned"
                self.state.journal(
                    "iteration_orphaned",
                    n=it["n"],
                    score=it.get("score"),
                )
                changed = True
        if changed:
            self.state.save()

    # -- task resolution ----------------------------------------------------
    def _resolve_task(self) -> dict[str, Any] | None:
        name = getattr(self.spec, "task", "null")
        if not name or name == "null":
            # M36.1: the null fixture is also a codebase -- a code hypothesis
            # against ``null`` rewrites the fixture trainer module, so even
            # the offline test fixture exercises implement -> execute -> eval.
            try:
                from onit.research import tasks as _tasks

                task = _tasks.get_task("null")
                self._seed_codebase(task)
            except Exception:  # noqa: BLE001 -- seeding is best-effort
                return None
            return None
        try:
            from onit.research import tasks as _tasks  # registers on import

            task = _tasks.get_task(name)
            # M36: seed the critic-rewritable codebase from the task module
            # so a code hypothesis is a rewrite of the real running source.
            self._seed_codebase(task)
            return task
        except KeyError:
            return None

    def _seed_codebase(self, task: dict[str, Any] | None) -> None:
        """M36: copy the task's trainer module source into self.codebase."""
        if task is None:
            return
        try:
            fn = task.get("train")
            # A function's own __module__ (not type(fn).__module__ -- that is
            # 'builtins' for plain functions) names the module that defines
            # it; sys.modules[that].__file__ is the source on disk.
            mod = sys.modules.get(getattr(fn, "__module__", "")) if fn else None
            path = getattr(mod, "__file__", None) if mod else None
            # M36.1: seed from the durable tasks module file.  A previous
            # code hypothesis rebinds REGISTRY to a campaign-local module
            # (``campaign_code_*``); seeding from that copy would give a
            # fresh campaign a one-off test module instead of the real
            # trainer, and no code lever would ever render.
            if self.spec.task in ("", "null") or (
                mod and mod.__name__.startswith("campaign_code_")
            ):
                from onit.research import tasks as _tasks

                path = _tasks.__file__
            if path and Path(path).exists():
                self.codebase[Path(path).name] = Path(path).read_text()
        except Exception as exc:  # noqa: BLE001 -- codebase seeding is best-effort
            self.state.journal("codebase_seed_error", error=str(exc))

    def _train_default(self, workdir: Path, ctx: dict[str, Any]) -> float:
        if self.task is not None:
            result = self.task["train"](workdir, ctx)
            self._last_train_result = result
            return float(result.get("gpu_hours", 0.0))
        seed = ctx.get("seed", self.state.data["iteration_counter"])
        return train_null(workdir, int(seed))

    def _bench_default(self, workdir: Path, ctx: dict[str, Any]) -> float:
        if self.task is not None:
            return float(self.task["bench"](workdir, ctx)["score"])
        target = ctx.get("bench_target", "")
        if not target:
            target = _stable_target(self.spec.id, self.state.data["iteration_counter"])
        return bench_null(workdir, target)

    # -- M2/M4 helpers -------------------------------------------------------
    def _validated_hypothesis(self, raw: dict[str, Any]):
        from onit.research.critic import parse_hypothesis

        return parse_hypothesis(raw, self.spec)

    def _ledger_append(self, n: int, score: float, status: str = "ok", **metrics: Any) -> None:
        if self._ledger is None:
            from onit.research.bench import Ledger

            self._ledger = Ledger(self.root / "ledger.csv")
        self._ledger.append(
            ts=time.time(),
            iteration=n,
            metric=self.spec.metric,
            score=score,
            protocol_sha256=self.protocol.sha256,
            status=status,
            **metrics,
        )

    # Constraint keys the controller can check numerically, and the ledger
    # metric each maps to.  ``utmos``/``wer`` arrive with the M7 real task;
    # ``params``/``rtf`` with the M6 tiny task and the null fixture.
    _METRIC_KEYS = ("params", "rtf", "utmos", "wer")
    _METRIC_FIELD = {"params": "params_m", "rtf": "rtf", "utmos": "utmos", "wer": "wer"}

    def _constraint_violations(self, metrics: dict[str, Any]) -> list[str]:
        """Hard-constraint check from the plan: every pinned constraint with a
        measurable metric must hold -- params, rtf, utmos and wer (M7)."""
        violations: list[str] = []
        for key in self._METRIC_KEYS:
            text = self.spec.constraints.get(key)
            if not text:
                continue
            field = self._METRIC_FIELD[key]
            if field not in metrics:
                continue
            value = float(metrics[field])
            # 'WER less than 3%' / 'wer < 3 %' -> '< 0.03': a trailing percent
            # divides the cap by 100 so prose and metrics are comparable.
            import re as _re

            m = _re.fullmatch(r"\s*(<=|>=|<|>)\s*([\d.]+)\s*(%|M)?\s*", str(text), _re.IGNORECASE)
            if not m:
                continue
            op, cap, unit = m.group(1), float(m.group(2)), (m.group(3) or "").lower()
            if unit == "M":
                cap *= 1e6 if field != "params_m" else 1.0  # params_m is already in M
                cap = float(m.group(2))  # keep the M cap in the params_m scale
            elif unit == "%":
                cap /= 100.0
            ok = {
                "<": value < cap,
                "<=": value <= cap,
                ">": value > cap,
                ">=": value >= cap,
            }[op]
            if not ok:
                violations.append(f"{key}={value} violates '{text}'")
        return violations

    @property
    def protocol(self):
        """The frozen bench protocol, journaled on first use (M4)."""
        if self._protocol is None:
            from onit.research.bench import frozen_protocol_guard

            if self.task is not None:
                self._protocol = self.task["protocol"]
            else:
                from onit.research.bench import BenchProtocol

                self._protocol = BenchProtocol(
                    name="null-hash-distance",
                    metric=self.spec.metric,
                    describe=f"null task for campaign {self.spec.id}: "
                    "score = seed/(seed+1); frozen text.",
                    score_fn=lambda workdir, ctx: bench_null(
                        workdir,
                        ctx.get("bench_target")
                        or _stable_target(self.spec.id, self.state.data["iteration_counter"]),
                    ),
                )
            frozen_protocol_guard(
                self._protocol,
                self.root,
                # A shipped bench-bug fix may legitimately revise the frozen
                # protocol: the predecessor checksums it supersedes are
                # declared in code (protocol.supercedes), the revision is
                # appended to bench/protocol_revisions.log, and old ledger
                # rows keep their own protocol_sha256 so v1 scores are never
                # silently compared against v2.
                allow_revision=tuple(getattr(self._protocol, "supercedes", ()) or ()),
            )
            self.state.journal(
                "protocol_frozen",
                name=self._protocol.name,
                sha256=self._protocol.sha256,
            )
        return self._protocol

    # -- M11: strategy pivot -------------------------------------------------
    def _demote_rotation(self) -> None:
        """After a plateau, push the exhausted levers to the back of the
        critic's rotation so the next hypotheses explore fresh axes.

        Rotates the deterministic lever table: the NullCritic's own, or the
        fallback table inside an LLMCritic (the LLM reasons over the
        history; the lever table stays deterministic beneath it).  An
        injected critic with neither is left alone.
        """
        rot = getattr(self.critic, "rotation", None)
        if not rot and getattr(self.critic, "fallback", None) is not None:
            rot = getattr(self.critic.fallback, "rotation", None)
            target = self.critic.fallback
        else:
            target = self.critic
        if not rot:
            return
        n = max(1, self.spec.stop.plateau_window)
        target.rotation = list(rot[n:]) + list(rot[:n])
        self.state.journal(
            "rotation_demoted",
            demoted=[v for v, *_ in (list(rot[n:]) or [])],
            rotation=[v for v, *_ in target.rotation],
        )

    # -- M11/M20: the living plan --------------------------------------------
    # -- M36: the code-writing loop --------------------------------------------
    BENCH_FROZEN_MARKERS = ("def bench", "def _bench", "def score")

    def _apply_code(self, files: dict[str, str], n: int) -> str | None:
        """Apply a critic code proposal to the campaign codebase.

        Writes the rewritten source into ``root/src/CURRENT/``, reloads the
        task module from it, and updates the in-memory registry so the next
        ``train``/``bench`` call runs the critic's code.  Returns None on
        success, or an error string (the hypothesis is then failed).
        """
        import importlib.util

        code_dir = self.root / "src" / "CURRENT"
        code_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in files.items():
            # The bench is frozen by contract: a proposal that edits the
            # scoring path is rejected before it lands (belt over braces --
            # parse_hypothesis already rejects these).
            for marker in self.BENCH_FROZEN_MARKERS:
                if marker in content:
                    return f"{fname}: edits the frozen bench ({marker})"
            (code_dir / fname).write_text(content)
            self.codebase[fname] = content
        # Reload every rewritten file as a fresh module and rebind the task
        # registry entry.  A file that does not import fails here -- the
        # campaign keeps its previous, working code.
        if self.task is not None:
            new_task = dict(self.task)
        else:
            # M36.1: a null-task campaign rewrites the seeded tasks module;
            # start from the registry entry so a rewrite that does not define
            # train/bench cannot leave the task an empty dict (KeyError later).
            from onit.research import tasks as _tasks

            new_task = dict(_tasks.REGISTRY.get(self.spec.task or "null") or {})
        for fname in files:
            path = code_dir / fname
            spec = importlib.util.spec_from_file_location(f"campaign_code_{n}_{fname[:-3]}", path)
            if spec is None or spec.loader is None:
                return f"{fname}: could not build a module spec"
            try:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod  # M35 snapshot reads sys.modules
                spec.loader.exec_module(mod)
            except Exception as exc:  # noqa: BLE001 -- a broken rewrite is feedback
                return f"{fname}: import failed: {exc}"
            for key in ("train", "bench"):
                fn = getattr(mod, key, None)
                if callable(fn):
                    new_task[key] = fn
            proto = getattr(mod, "PROTOCOL", None) or getattr(mod, "_LJSPEECH_PROTOCOL", None)
            if proto:
                new_task["protocol"] = proto
        if self.task is not None or self.spec.task in ("", "null"):
            # M36.1: a null-task campaign rebinds too -- the rewritten module
            # supplies train/bench directly (the fixture callables are plain
            # functions, so the rebind makes the rewrite actually run).  The
            # REGISTRY entry is NOT overwritten: it is global state shared by
            # every campaign and test in the process, and a campaign-local
            # rewrite must not replace the canonical fixture for the next one.
            self.task = new_task
            self._train = self._train_default
            self._bench = self._bench_default
        st = self.state
        st.journal("code_applied", n=n, files=sorted(files))
        self._emit("code_applied", iteration=n, files=sorted(files))
        return None

    def _render_code_lever(self, lever: dict[str, Any]) -> dict[str, str] | None:
        """Render a rule-table code lever against the current codebase."""
        if not self.codebase:
            return None
        from onit.research.critic import NullCritic

        for fname, source in self.codebase.items():
            rewritten = NullCritic._rewrite_trainer(source, lever)
            if rewritten and rewritten != source:
                return {fname: rewritten}
        return None

    def _snapshot_code(self, iteration: int, ctx: dict[str, Any], score: Any = None) -> Path:
        """M35: freeze the code+config behind one iteration into ``src/``.

        The loop's training code lives inside the installed package
        (``task_ljspeech.py`` / ``tasks.py``); the repo previously carried
        only PLAN.md, so a campaign's iterations were unreproducible from
        the remote.  Each iteration now writes a small, self-contained
        snapshot into the campaign repo:

          ``src/iter_NNNN/params.json``   the exact knobs this run used
          ``src/iter_NNNN/README.md``     where the code lives + how to run
          ``src/CURRENT/train.py``        the effective training template,
                                          re-rendered with the current knobs

        Called after the bench (or on failure) and pushed with the plan.
        Best-effort: a snapshot failure is journaled, never fatal.
        """
        import shutil

        root = self.root
        try:
            d = root / "src" / f"iter_{iteration:04d}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "params.json").write_text(
                json.dumps({"iteration": iteration, "params": ctx, "score": score}, indent=2)
            )
            where = (
                f"onit/research/{getattr(self.spec, 'task', 'null')}.py"
                if getattr(self.spec, "task", None)
                else "onit/research/runner.py (null fixture)"
            )
            (d / "README.md").write_text(
                f"# Iteration {iteration} code snapshot\n\n"
                f"- Training code: installed package `{where}` (frozen template;\n"
                f"  the loop varies `params`, not source).  This file records\n"
                f"  the exact configuration so the run is reproducible:\n"
                f"  `{where}` + `params.json`.\n"
                f"- Artifact: `work/iter_{iteration:04d}/model.pt` (local only,\n"
                f"  too large for git).\n"
                f"- Metrics + protocol: `ledger.csv`, `bench.meta.json`.\n"
            )
            # The effective template: the task module's source, so the repo
            # shows what actually ran even without installing the package.
            if self.task is not None:
                fn = self.task.get("train")
                mod = sys.modules.get(getattr(fn, "__module__", "")) if fn else None
                if mod is not None and getattr(mod, "__file__", None):
                    cur = root / "src" / "CURRENT"
                    cur.mkdir(parents=True, exist_ok=True)
                    shutil.copy(mod.__file__, cur / "train.py")
            return d
        except Exception as exc:  # noqa: BLE001 - snapshot is best-effort
            self.state.journal("code_snapshot_error", error=str(exc))
            return root / "src"

    def _write_plan(self) -> Path:
        """Write/update PLAN.md in the campaign root (every iteration).

        M20: failures are journaled and emitted, never silently swallowed --
        a missing PLAN.md was invisible for 122 iterations because the
        ``except: pass`` around this call ate every error.  The git push is
        still best-effort (no network must not kill a campaign), but the
        local write is not: it now raises, and the journal says why.
        M32: when PLAN.md carries the binding-contract markers (the
        comprehensive plan does since M32), only the bounded progress
        section is replaced -- the reviewed strategy and references stay --
        and the whole file is re-pushed.
        """
        from onit.research.plan import (
            write_plan,
            update_plan_progress,
            push_to_git,
            ensure_repo_remote,
        )

        repo = getattr(self.spec.plan, "repo", None)
        if repo:
            try:
                ensure_repo_remote(self.root, repo)
            except Exception as exc:  # noqa: BLE001 -- remote setup is best-effort
                self.state.journal("plan_push", result=f"remote setup failed: {exc}")
                self._emit("plan_push", result=f"remote setup failed: {exc}")
        contract_path = self.root / "PLAN.md"
        is_contract = contract_path.exists() and PROGRESS_START in contract_path.read_text()
        if is_contract:
            path, updated = update_plan_progress(self.root, self.spec, self.state)
            # M32: a contract plan whose progress block is unchanged still
            # counts as written -- but if update_plan_progress could not
            # write (missing file raced away), fall back to the renderer.
            if not updated and not path.exists():
                path = write_plan(self.root, self.spec, self.state)
        else:
            path = write_plan(self.root, self.spec, self.state)
        if self.spec.plan.push_to_git:
            files = ["PLAN.md"]
            if (self.root / "src").is_dir():
                files.append("src")
            result = push_to_git(
                self.root,
                files,
                message=(
                    f"research loop: iter {self.state.data['iteration_counter']} plan+code snapshot"
                ),
            )
            self.state.journal("plan_push", result=result)
            self._emit("plan_push", result=result)
        return path

    def _write_findings(self) -> Path:
        """FINDINGS.md: the summary written when the target is met."""
        from onit.research.plan import render_findings, push_to_git
        from onit.research.bench import report as ledger_report
        import json as _json

        summary = _json.dumps(ledger_report(self.ledger), indent=2)
        path = self.root / "FINDINGS.md"
        path.write_text(render_findings(self.spec, self.state, summary))
        if self.spec.plan.push_to_git:
            files = ["FINDINGS.md"]
            if (self.root / "src").is_dir():
                files.append("src")
            push_to_git(self.root, files, message="research loop: findings + code snapshot")
        return path

    @property
    def ledger(self):
        if self._ledger is None:
            from onit.research.bench import Ledger

            self._ledger = Ledger(self.root / "ledger.csv")
        return self._ledger

    def write_report(self, path: Path | None = None) -> Path:
        """M6 report: state, best, ledger summary, stop reason (plan 6.9)."""
        from onit.research.bench import report as ledger_report

        path = path or (self.root / "report.md")
        st = self.state.data
        # Staleness (M10.1): "running" means nothing without a heartbeat --
        # a dead process leaves status "running" for days.  Age over
        # STALE_S with the heartbeat's iteration never finishing means the
        # campaign is not progressing; say so plainly.
        hb_age = self.state.heartbeat_age()
        stale = st["status"] == "running" and hb_age is not None and hb_age > _STALE_S
        status_line = f"- status: **{st['status']}**"
        if stale:
            status_line += (
                f" — **not progressing**: last heartbeat {hb_age / 3600.0:.1f} h ago"
                " (iteration"
                f" {st.get('heartbeat', {}).get('iteration')}); the campaign"
                " process is gone or hung. Rerun `\\research resume` to"
                " continue from the checkpoint."
            )
        iters = st["iterations"]
        lines = [
            f"# Campaign report: {self.spec.id}",
            "",
            status_line,
            f"- iterations: {st['iteration_counter']}",
            f"- best {self.spec.metric}: {st['best']['score']:.4f} (iteration {st['best']['iteration']})"
            if st.get("best")
            else "- best: none",
            f"- spend: {st['spend']}",
            f"- task: {getattr(self.spec, 'task', 'null')}"
            + (f" ({self.task['description']})" if self.task else ""),
            f"- bench protocol: {self.protocol.name} (sha {self.protocol.sha256[:12]}, frozen)",
            "",
            "## Iterations",
            "",
        ]
        if iters:
            lines.append("| n | change | score | status | metrics |")
            lines.append("| --- | --- | --- | --- | --- |")
            for it in iters[-20:]:
                m = it.get("metrics") or {}
                mtxt = ", ".join(f"{k}={v}" for k, v in sorted(m.items())) or "-"
                change = (it.get("change") or "-")[:60]
                score = it.get("score")
                score_txt = f"{score:.4f}" if isinstance(score, (int, float)) else "-"
                lines.append(
                    f"| {it['n']} | {change} | {score_txt} | {it.get('status', '-')} | {mtxt} |"
                )
        else:
            lines.append("_No iterations recorded yet._")
        # M24: the plan-publish result (RESEARCH.md/PLAN.md, git push) used
        # to live only in the journal; a failed push was invisible to the
        # user.  Surface it -- publish failures are the plan-only campaign's
        # whole deliverable failing, so they must be loud.
        publish_ev = None
        for entry in reversed(self.state.journal_entries()):
            if entry.get("event") == "plan_published":
                publish_ev = entry
                break
        if publish_ev is not None:
            push_res = publish_ev.get("push", "skipped")
            lines += [
                "",
                "## Plan publication",
                "",
                f"- research: `{publish_ev.get('research', '-')}`",
                f"- plan: `{publish_ev.get('plan', '-')}`",
                f"- push: **{push_res}**",
            ]
            if push_res != "pushed":
                lines += [
                    "",
                    "_The plan did NOT reach the repository. Fix the cause"
                    " above (remote, credentials, repo id) and rerun"
                    " `\\research resume` -- a plan-only campaign's"
                    " deliverable is the pushed plan._",
                ]
        lines += [
            "",
            "## Proxy-metric caveat",
            "",
            "The in-loop metric is a proxy (plan 6.5). A `target_met` status"
            " means the *proxy* goal is met; it must be confirmed by the"
            " acceptance metric named in the spec before any claim of SOTA.",
            "",
            "## Ledger summary",
            "",
            "```json",
            json.dumps(ledger_report(self.ledger), indent=2),
            "```",
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return path

    # -- the loop ----------------------------------------------------------
    def run(self, *, max_wall_s: float | None = None) -> dict[str, Any]:
        deadline = time.monotonic() + max_wall_s if max_wall_s else None
        constraint_violation: str | None = None
        # M23: phased rollout.  Without ``iterate`` in the spec's phases the
        # campaign is plan-only: research -> analysis -> comprehensive plan
        # -> push, then stop with status "planned".
        if "iterate" not in self.spec.phases:
            return self._run_plan_only()
        # M32: resume from any earlier stage the checkpoint recorded.  A
        # campaign that already published its plan (status "planned", e.g.
        # it was run when phases were plan-only, or interrupted between
        # publish and the first iteration) continues straight into the
        # iterate loop -- research and planning are not re-done.
        # M32: the plan phase (web + four LLM passes) takes a few minutes on
        # its own -- the wall guard exists to cap the *iterate* loop, not to
        # kill a campaign before it produced a plan.  Floor the deadline.
        if deadline is not None:
            deadline = max(deadline, time.monotonic() + PLAN_PHASE_FLOOR_S)
        if self.state.data.get("status") == "planned":
            if (self.root / "RESEARCH.md").exists():
                self._emit("resume", stage="iterate")
                self.state.set_status(
                    "running", "resuming: plan published, entering the iterate loop"
                )
            else:
                # M32: the plan was stopped before it published; redo the
                # plan phase, then continue into the iterate loop.
                self._emit("resume", stage="plan")
                self.state.set_status("running", "resuming: plan phase")
                handed = self._run_plan_only()
                if handed is not None:
                    return handed
        # M32: a fresh campaign with the iterate phase enabled still starts
        # at the beginning of the arc -- research and plan run first, then
        # the loop.  _run_plan_only returns None when it hands back to the
        # iterate loop, and a result (status planned) means plan-only.
        elif (self.root / "RESEARCH.md").exists() and self.state.data.get("phase") == "plan":
            self._emit("resume", stage="iterate")
            self.state.set_status("running", "resuming: plan published, entering the iterate loop")
        else:
            self._emit("phase", phase="research")
            handed = self._run_plan_only()
            if handed is not None:
                return handed
        try:
            while True:
                self.step()
                if self.state.data["status"] != "running":
                    self._emit(
                        "stop",
                        status=self.state.data["status"],
                        reason=self.state.data.get("reason", ""),
                    )
                    break
                if deadline and time.monotonic() > deadline:
                    self.state.set_status("paused", "wall clock guard (controller)")
                    break
        except StopSignal as stop:
            # With the default constraint_patience=0 a hard-constraint
            # violation never reaches here as a fatal stop: step() journals
            # it as feedback and keeps the loop alive (M10).  It only becomes
            # a StopSignal when an explicit patience budget is exhausted, and
            # then it is re-raised so the caller sees it (the plan: hard
            # constraints are never silently relaxed); the iteration and the
            # reason are already journaled.
            if "hard constraint violated" in stop.reason:
                self._emit("stop", status="hard_constraint_violation", reason=stop.reason)
                raise
            # M21: an iteration-budget stop is a strategy question, not a
            # terminal state.  Consult the critic: extend with a new plan
            # (and keep looping), or conclude with a final recommendation
            # (the honest terminal state).  A wall-clock stop is not
            # extendable -- granting iterations cannot buy back time -- so
            # it keeps the classic stop.  Any other stop keeps M10.
            if "max_iterations" in stop.reason:
                if self._on_budget_stop(stop.reason, deadline):
                    return self.run(max_wall_s=max_wall_s)
            # Preserve the specific stop status the step() already journaled
            # (plateau, paused); only a bare budget stop becomes "stopped".
            if self.state.data["status"] == "running":
                self.state.set_status("stopped", stop.reason)
            self._emit(
                "stop",
                status=self.state.data["status"],
                reason=stop.reason,
            )
        return self.state.data

    # -- M23: the plan-only campaign -----------------------------------------
    def _run_plan_only(self) -> dict[str, Any]:
        """research -> analyze -> comprehensive PLAN.md -> push -> stop.

        The first phase of the phased rollout: a campaign whose spec sets
        ``phases: [research, plan]`` behaves like the PhD student's first
        weeks -- read the literature, size the gap, write the plan, publish
        it -- and then stops.  It never trains anything: even a resumed
        plan-only campaign re-researches and re-plans (a plan is revised,
        not re-derived from nothing), it never iterates.
        """
        st = self.state
        st.set_phase("research")
        self._emit("phase", phase="research")
        from onit.research.planner import Planner, publish

        ask = getattr(self.critic, "ask", None)
        # M29: the planner's passes stream through the same progress sink as
        # the iteration events -- the user watches the research happen.
        planner = Planner(self.spec, ask=ask, root=self.root, progress=self._emit)
        plan = planner.run()
        self._emit(
            "plan_summary",
            llm_used=plan.get("llm_used", False),
            passes=plan.get("passes") or [],
            web_results=plan.get("web_results", 0),
            web_queries=plan.get("web_queries") or [],
            stages=len(plan.get("stages") or []),
            references=len(plan.get("sources") or []),
            errors=plan.get("planner_errors") or [],
        )
        st.journal(
            "plan_phase",
            llm_used=plan.get("llm_used", False),
            error=plan.get("planner_error"),
            stages=len(plan.get("stages") or []),
            passes=plan.get("passes") or [],
            web_results=plan.get("web_results", 0),
            web_queries=plan.get("web_queries") or [],
        )
        st.set_phase("plan")
        self._emit("phase", phase="plan")
        repo = getattr(self.spec.plan, "repo", None)
        result = publish(
            self.root,
            self.spec,
            plan,
            push=bool(self.spec.plan.push_to_git),
            repo=repo,
        )
        st.journal("plan_published", **result)
        self._emit("plan_published", **result)
        if "iterate" not in self.spec.phases:
            st.set_status(
                "planned",
                "plan-only campaign (phases=[research, plan]): the comprehensive"
                " plan is written and published; the iterate phase is not enabled"
                " yet.",
            )
            self._emit("stop", status="planned", reason=st.data.get("reason", ""))
            self.write_report()
            return st.data
        # M32: with ``iterate`` enabled (the default since the brief parser
        # started writing the full arc), PLAN.md is the binding contract --
        # the plan phase publishes it and the loop below updates its
        # progress block and re-pushes it every iteration.
        st.set_status("running", "plan published; iterating (PLAN.md is the binding contract)")
        self.write_report()
        return None

    # -- M21: the budget is a strategy decision -----------------------------
    def _on_budget_stop(self, reason: str, deadline: float | None) -> bool:
        """Handle budget exhaustion like a researcher would.

        Asks the critic for a BudgetDecision:
          - extend  -> journal the grant, raise max_iterations, return True
            (run() resumes the loop; a wall-clock deadline still applies so
            an extension cannot defeat the guard);
          - conclude -> the campaign stops with status "concluded" and the
            critic's recommendation journaled, surfaced in the report and
            the resume note -- the PhD-student "here is my final assessment"
            moment instead of a silent give-up.

        Returns True to continue the loop, False to accept the stop.
        """
        if "wall_clock" in reason:
            # Extensions buy iterations, not time: the wall-clock budget is
            # not the critic's to extend, so this stays a plain stop.
            self.state.journal(
                "budget_exhausted", reason=reason, decision="wall_clock_not_extendable"
            )
            return False
        if deadline is not None and time.monotonic() > deadline:
            # The wall guard owns the clock: never extend past it.
            self.state.journal("budget_exhausted", reason=reason, decision="wall_guard")
            self.state.set_status("paused", "wall clock guard (budget decision)")
            return False
        decision = self._critic_budget_decision()
        if decision is None:
            # The critic could not be asked (offline endpoint): keep the
            # classic stop, honestly journaled.
            self.state.journal("budget_exhausted", reason=reason, decision="critic_unavailable")
            return False
        self.state.journal(
            "budget_decision",
            decision=decision.action,
            extension=decision.extension,
            reasoning=decision.reasoning,
            next_strategy=decision.next_strategy,
            recommendation=decision.recommendation,
        )
        if decision.action == "extend" and decision.extension > 0:
            old = self.spec.budget.max_iterations
            self.spec.budget.max_iterations = (old or 0) + decision.extension
            self._extension_count += 1
            # Persisted: both the extension count (the cap) and the raised
            # ceiling (spec.json is reloaded on every resume and would
            # otherwise reset max_iterations, re-raising at once).
            self.state.data["budget_extensions"] = self._extension_count
            self.state.data["budget_max_iterations"] = self.spec.budget.max_iterations
            self.state.save()
            self.state.journal(
                "budget_extension",
                granted=decision.extension,
                new_max_iterations=self.spec.budget.max_iterations,
                extension_count=self._extension_count,
                next_strategy=decision.next_strategy,
            )
            # Back to running -- the ceiling moved, so resume.
            self.state.set_status("running", f"budget extended by {decision.extension}")
            self._write_plan_safe()
            return True
        # conclude: the honest terminal state.
        self.state.set_status(
            "concluded",
            decision.recommendation or decision.reasoning or reason,
        )
        self._emit(
            "stop",
            status="concluded",
            reason=decision.recommendation or decision.reasoning or reason,
        )
        # FINDINGS.md is the target-met summary; a concluded campaign did
        # not meet its target, so only the plan is refreshed.
        self._write_plan_safe()
        return False

    def _critic_budget_decision(self):
        """Ask the critic for a budget decision; None when no one answers."""
        from onit.research.critic import (
            LLMCriticBudget,
            NullCriticBudget,
        )

        rule = NullCriticBudget()
        # An LLM critic carries ``ask`` (the model callable); anything else
        # -- injected critics, the rule table -- goes through the rule
        # path unless it implements the decision itself.
        if hasattr(self.critic, "ask"):
            return LLMCriticBudget(self.critic, rule).decide_on_budget(
                self.state, self._extension_count, self.spec
            )
        if hasattr(self.critic, "decide_on_budget"):
            return self.critic.decide_on_budget(self.state, self._extension_count, self.spec)
        return rule.decide_on_budget(self.state, self._extension_count, self.spec)

    def _write_plan_safe(self) -> None:
        try:
            self._write_plan()
        except Exception as exc:  # noqa: BLE001
            self.state.journal("plan_error", error=str(exc))

    def step(self) -> int:
        """One loop iteration.  Raises StopSignal when a stop condition fires."""
        st = self.state
        b = self.spec.budget

        # Invariant 3: budget ceilings.
        if b.max_iterations and st.data["iteration_counter"] >= b.max_iterations:
            raise StopSignal(f"budget: max_iterations={b.max_iterations} reached")
        if b.wall_clock_s and st.data["spend"]["wall_s"] >= b.wall_clock_s:
            raise StopSignal("budget: wall_clock exhausted")

        # Stop rules on the score history.
        self._check_stop_rules()

        n = st.begin_iteration(f"iter-{st.data['iteration_counter'] + 1}")
        start = time.monotonic()
        workdir = self.root / "work" / f"iter_{n:04d}"
        self._emit("iteration_begin", iteration=n, change=st.data["iterations"][-1]["change"])
        # M11/M20: refresh the living plan before every experiment so the
        # plan always reflects the current strategy state.  A plan write
        # failure is journaled (visible) but does not break the experiment.
        try:
            self._write_plan()
        except Exception as exc:  # noqa: BLE001
            self.state.journal("plan_error", error=str(exc))

        # M2: the critic proposes the ONE change; the schema is validated and
        # a malformed or metric-relaxing proposal is journaled and retried as
        # a no-change re-ask (invariant 5) rather than crashing the loop.
        hypothesis = None
        raw = None
        try:
            raw = self.critic.next_hypothesis(st, self.ledger)
            # M36.1: the critic sees the codebase so its rule table can skip
            # code levers that cannot render against this trainer.
            for critic_obj in (self.critic, getattr(self.critic, "fallback", None)):
                if critic_obj is not None and hasattr(critic_obj, "codebase"):
                    critic_obj.codebase = dict(self.codebase)
            if self._critic_violation and hasattr(raw, "get"):
                raw = dict(raw)
                raw.setdefault("params", {})
                if isinstance(raw["params"], dict):
                    raw["params"] = dict(raw["params"])
                    # M34: the violation list rides OUTSIDE params -- the
                    # schema (invariant: scalar params only) rejects a list
                    # inside params, and before this fix every violation-
                    # steered hypothesis was rejected wholesale, so the loop
                    # trained with NO change while claiming to steer.
                    raw["violated"] = list(self._critic_violation)
                raw["rationale"] = (
                    f"{raw.get('rationale', '')} [prior iteration violated: "
                    f"{', '.join(self._critic_violation)} -- steer to fix it]"
                ).strip()
            hypothesis = self._validated_hypothesis(raw)
        except Exception as exc:  # SpecError or a broken critic
            st.journal("hypothesis_rejected", error=str(exc))
        finally:
            self._critic_violation = []
        # M36.1: a rule-table code proposal names a lever; the controller owns
        # the codebase, so it renders the actual rewrite BEFORE validation.
        # (The render used to be gated on ``hypothesis is None``, but a lever
        # proposal with empty params validates cleanly -- so the rewrite was
        # never attached and the iteration silently trained with NO change.)
        if (
            raw is not None
            and raw.get("code_lever")
            and hypothesis is not None
            and not hypothesis.code
        ):
            rendered = self._render_code_lever(raw["code_lever"])
            if rendered:
                try:
                    hypothesis = self._validated_hypothesis({**raw, "code": rendered})
                except Exception as exc:  # noqa: BLE001 -- rejected rewrites are feedback
                    st.journal("hypothesis_rejected", error=str(exc))
            else:
                # The lever does not apply to this trainer: fall back to the
                # scalar lever this rotation would have taken instead of
                # spending an iteration on an empty hypothesis.
                st.journal("code_lever_unrenderable", lever=raw["code_lever"])
                hypothesis = None  # the empty params={} proposal must not run
        if hypothesis is not None:
            st.journal("hypothesis", n=n, **hypothesis.as_dict())

        # Invariant 1/2: one change, measured by the frozen bench.
        train_ctx: dict[str, Any] = {"seed": st.data["iteration_counter"]}
        code_iteration = False
        if hypothesis is not None:
            if hypothesis.code:
                # M36: this iteration's ONE change is source code, not knobs.
                # Materialize the rewrite into the campaign's codebase, reload
                # the module from disk, and journal the diff.  A rewrite that
                # fails to load is a failed hypothesis: journaled, iteration
                # marked code_error, loop continues (never fatal).
                code_iteration = True
                err = self._apply_code(hypothesis.code, n)
                if err:
                    wall = time.monotonic() - start
                    self._emit(
                        "iteration_end",
                        iteration=n,
                        score=float("nan"),
                        status="code_error",
                        reason=err,
                    )
                    st.finish_iteration(
                        n, float("nan"), status="code_error", metrics={"reason": err}
                    )
                    st.journal("code_error", n=n, error=err)
                    self._ledger_append(n, float("nan"), status="code_error")
                    return n
            train_ctx.update(hypothesis.params)
        # Heartbeat (M10.1): stamp liveness before the (possibly long) train
        # call so a stalled or killed run is visible in status/report.
        self.state.heartbeat()
        gpu = self._train(workdir, train_ctx)
        train_result = getattr(self, "_last_train_result", None) or {}
        bench_ctx: dict[str, Any] = {"bench_target": self.spec.raw.get("bench_target", "")}
        score = self._bench(workdir, bench_ctx)
        wall = time.monotonic() - start
        # M35: freeze the code+config this iteration used into the repo's
        # src/ tree; pushed together with the plan (best-effort, journaled).
        try:
            self._snapshot_code(n, train_ctx, score)
        except Exception as exc:  # noqa: BLE001
            self.state.journal("code_snapshot_error", error=str(exc))

        # M3: when the task declares a sandbox envelope, every experiment
        # command runs through it; a kill is journaled as a failed iteration
        # (status sandbox_killed) and the loop continues.
        envelope = (self.spec.raw.get("sandbox") or {}) if hasattr(self.spec, "raw") else {}
        if envelope.get("command"):
            from onit.research.sandbox import SandboxLimit, run_sandboxed

            result = run_sandboxed(
                list(envelope["command"]),
                limit=SandboxLimit.from_dict(envelope),
                cwd=workdir,
            )
            if result["killed"] or result["returncode"] != 0:
                self._emit(
                    "iteration_end",
                    iteration=n,
                    score=float("nan"),
                    status="sandbox_killed",
                    reason=result["reason"],
                )
                st.finish_iteration(
                    n,
                    float("nan"),
                    status="sandbox_killed",
                    metrics={"reason": result["reason"]},
                )
                st.journal(
                    "sandbox_kill",
                    n=n,
                    **{k: result[k] for k in ("returncode", "killed", "reason")},
                )
                if envelope.get("stop_on_kill"):
                    raise StopSignal(f"sandbox: {result['reason']}")
                return n
            wall = result["wall_s"]

        # M4: every score enters the ledger with the frozen protocol checksum
        # and the constraint-relevant measurements, so any number can be
        # traced to the exact ruler that produced it.
        metrics = {}
        if self.task is not None:
            try:
                detail = self.task["bench"](workdir, bench_ctx)
                metrics = {
                    k: detail[k]
                    for k in ("params_m", "rtf", "quality", "held_ce", "utmos", "wer")
                    if k in detail
                }
                # Constraint check (plan 6.5): a hard-constraint violation is
                # journaled and the iteration is failed regardless of score.
                # M10: a violation is *feedback*, not a stop signal -- the
                # streak counter decides whether the campaign may continue.
                violated = self._constraint_violations(metrics)
                if violated:
                    reason = f"hard constraint violated: {', '.join(violated)}"
                    self._emit(
                        "iteration_end",
                        iteration=n,
                        score=score,
                        status="constraint_violation",
                        violated=list(violated),
                    )
                    st.finish_iteration(n, score, status="constraint_violation", metrics=metrics)
                    self._ledger_append(n, score, status="constraint_violation", **metrics)
                    self._violation_streak += 1
                    patience = self.spec.stop.constraint_patience
                    if patience and self._violation_streak >= patience:
                        self.state.set_status(
                            "paused",
                            f"{self._violation_streak} consecutive constraint violations",
                        )
                        raise StopSignal(reason)
                    st.journal(
                        "constraint_violation_feedback",
                        n=n,
                        streak=self._violation_streak,
                        patience=patience,
                        reason=reason,
                    )
                    # Steer the critic at the violated metrics before the
                    # next hypothesis is chosen (invariant 5 intact: the
                    # constraints themselves are never relaxed).
                    self._critic_violation = list(violated)
                    # M12: a violating iteration is still a real measurement
                    # of the frozen bench.  The M10 code returned before
                    # add_spend and never touched best, so a campaign whose
                    # target doubles as a constraint (utmos >= 4.3) spent 30
                    # iterations with best=- and spend 0 -- nothing the stop
                    # rules or the plan could see.  Record the spend and the
                    # measured score (status stays constraint_violation, so
                    # target_met can never fire off a violating score).
                    st.add_spend(gpu_hours=gpu, wall_s=wall)
                    prev_best = st.data["best"]
                    if prev_best is None or score > prev_best["score"]:
                        st.data["best"] = {"score": score, "iteration": n}
                        st.save()
                    return n
                # Non-violating iteration: reset the consecutive-violation
                # streak -- patience counts *consecutive* violations only.
                self._violation_streak = 0
            except StopSignal:
                raise
            except Exception:
                pass  # non-torch tasks: no extra metrics
        self._ledger_append(n, score, **metrics)

        st.finish_iteration(n, score)
        st.add_spend(gpu_hours=gpu, wall_s=wall)
        best = st.data["best"] or {}
        self._emit(
            "iteration_end",
            iteration=n,
            score=score,
            status="ok",
            best=best.get("score"),
            best_is_new=best.get("iteration") == n,
            spend=dict(st.data["spend"]),
        )

        # M12: a violating iteration's score must never satisfy the target
        # (the score is measured, but the iteration failed its constraints);
        # the M10 test pins this -- params violated while score >= goal is
        # NOT success.  The violation branch returns early, so reaching here
        # with `_critic_violation` still set means THIS iteration violated.
        if self.spec.goal.met(score) and not self._critic_violation:
            st.set_status(
                "target_met",
                f"{self.spec.metric}={score:.4f} {self.spec.goal}",
            )
            # M11/M20: on target, generate the findings summary and refresh
            # the plan; each is journaled on failure, never silently eaten.
            try:
                self._write_findings()
            except Exception as exc:  # noqa: BLE001
                self.state.journal("findings_error", error=str(exc))
            try:
                self._write_plan()
            except Exception as exc:  # noqa: BLE001
                self.state.journal("plan_error", error=str(exc))
            return n

        if b.max_iterations and st.data["iteration_counter"] >= b.max_iterations:
            raise StopSignal(f"budget: max_iterations={b.max_iterations} reached")
        return n

    def _check_stop_rules(self) -> None:
        """Stop rules over the score history (called at the top of step()).

        M34: pivot rules (plateau / regression) are floored inside -- they
        fire only when at least half the window was measured by the current
        launch, so a resume cannot re-fire a pivot on unchanged checkpointed
        scores (the bug that exhausted a campaign at iteration 21 without
        running new experiments).
        """
        rules = self.spec.stop
        scores = self.state.scores
        best = self.state.data["best"]

        if rules.on_target and best and self.spec.goal.met(best["score"]):
            # M12: `best` may now carry a constraint_violation iteration's
            # score (violations are measurements).  A best that came from a
            # violating iteration does not satisfy the target.
            best_it = next(
                (
                    i
                    for i in reversed(self.state.data["iterations"])
                    if i.get("n") == best.get("iteration")
                ),
                None,
            )
            if best_it is None or best_it.get("status") != "constraint_violation":
                self.state.set_status("target_met", f"best={best['score']:.4f}")
                raise StopSignal("target met (recovered from state)")

        # M11: plateau is a pivot, not a stop, unless the user opted out via
        # stop.on_plateau.window with pivot disabled... the default loop
        # journals a strategy_pivot and keeps searching -- a plateau means
        # the current lever is exhausted, not that the task is unsolvable.
        window = scores[-rules.plateau_window :]
        plateau = (
            len(scores) >= rules.plateau_window
            and max(window) - min(window) < 1e-9
            and (best is None or max(window) <= best["score"] + 1e-9)
        )
        if plateau and rules.plateau_pivot:
            # M11: plateau is a pivot, not a stop.  A flat window means the
            # current lever is exhausted, not that the task is unsolvable:
            # journal the pivot, demote the exhausted levers so the critic
            # rotates onto a fresh strategy axis, and keep the loop alive.
            self.state.journal(
                "strategy_pivot",
                window=rules.plateau_window,
                scores=list(window),
                reason=f"no improvement in {rules.plateau_window} iterations",
            )
            self._pivot_count += 1
            self._demote_rotation()
            return None
        if plateau:
            # M15: a plateau is a strategy problem, not a task problem -- the
            # loop journals the pivot and keeps searching rather than giving
            # up.  The manual loop would try the next lever here; so does the
            # auto-loop.  The pivot count is capped (PIVOT_LIMIT) so a truly
            # exhausted campaign still terminates instead of grinding to
            # max_iterations with identical scores.
            self.state.journal(
                "strategy_pivot",
                window=rules.plateau_window,
                scores=list(window),
                reason=f"no improvement in {rules.plateau_window} iterations",
            )
            self._pivot_count += 1
            self._demote_rotation()
            if self._pivot_count >= PIVOT_LIMIT:
                self.state.set_status(
                    "exhausted",
                    f"no lever improved the metric after {self._pivot_count} pivots",
                )
                raise StopSignal(
                    f"exhausted: {self._pivot_count} pivots, no lever moved the metric"
                )
            return None

        if len(scores) >= rules.regression_patience:
            tail = scores[-rules.regression_patience :]
            best_before = (
                max(scores[: -rules.regression_patience])
                if scores[: -rules.regression_patience]
                else None
            )
            # M34: the pivot floor -- a pivot counts only when at least half
            # the window was measured by THIS launch.  Without it, every
            # resume re-fires the same regression pivot on unchanged
            # checkpointed scores and burns the pivot budget to exhaustion
            # without a single new experiment.
            new_scores = len(scores) - max(0, self._evaluated_at_launch)
            if new_scores < max(1, (rules.regression_patience + 1) // 2):
                return None
            if best_before is not None and all(s < best_before for s in tail):
                # M15: a regression is a strategy problem, not a task
                # problem -- the same logic that pivots a plateau applies
                # here.  Journal the regression and keep searching instead
                # of pausing the campaign; the pivot count still terminates
                # a truly exhausted loop.
                self.state.journal(
                    "strategy_pivot",
                    kind="regression",
                    window=rules.regression_patience,
                    scores=list(tail),
                    best_before=best_before,
                    reason=f"{rules.regression_patience} consecutive regressions",
                )
                self._pivot_count += 1
                self._demote_rotation()
                if self._pivot_count >= PIVOT_LIMIT:
                    self.state.set_status(
                        "exhausted",
                        f"no lever improved the metric after {self._pivot_count} pivots",
                    )
                    raise StopSignal(
                        f"exhausted: {self._pivot_count} pivots, no lever moved the metric"
                    )
                return None


def _stable_target(campaign_id: str, iteration: int) -> str:
    """A per-campaign deterministic hash prefix used as the bench target."""
    return f"{abs(hash(campaign_id)) & 0xFFFFFFFF:08x}"


def run_campaign(
    spec_path: str | Path,
    root: str | Path | None = None,
    *,
    max_wall_s: float | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    from onit.research.spec import CampaignSpec as _Spec

    spec = _Spec.load(spec_path)
    root = Path(root) if root else Path.home() / ".onit" / "research" / spec.id
    root.mkdir(parents=True, exist_ok=True)
    # Persist the resolved spec so `onit research report` can reconstruct the
    # controller from the campaign root alone (plan 6.9).
    (root / "spec.json").write_text(json.dumps(spec.raw, sort_keys=True))
    controller = CampaignController(spec, root, progress=progress)
    result = controller.run(max_wall_s=max_wall_s)
    controller.write_report()
    return result
