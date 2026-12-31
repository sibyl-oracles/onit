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

import time
from pathlib import Path
from typing import Any, Callable

from onit.research.runner import bench_null, train_null
from onit.research.spec import CampaignSpec, validate_hypothesis
from onit.research.state import CampaignState


class StopSignal(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class CampaignController:
    """Deterministic orchestration of one research campaign."""

    def __init__(
        self,
        spec: CampaignSpec,
        root: Path,
        *,
        bench_fn: Callable[[Path, dict[str, Any]], float] | None = None,
        train_fn: Callable[[Path, dict[str, Any]], float] | None = None,
    ) -> None:
        self.spec = spec
        self.root = Path(root)
        self.state = CampaignState(self.root, spec.id)
        # The null task is the default (M0).  Real tasks replace these.
        self._train = train_fn or self._train_null
        self._bench = bench_fn or self._bench_null

    # -- null task defaults ------------------------------------------------
    def _train_null(self, workdir: Path, ctx: dict[str, Any]) -> float:
        seed = ctx.get("seed", self.state.data["iteration_counter"])
        return train_null(workdir, int(seed))

    def _bench_null(self, workdir: Path, ctx: dict[str, Any]) -> float:
        target = ctx.get("bench_target", "")
        if not target:
            target = _stable_target(self.spec.id, self.state.data["iteration_counter"])
        return bench_null(workdir, target)

    # -- the loop ----------------------------------------------------------
    def run(self, *, max_wall_s: float | None = None) -> dict[str, Any]:
        deadline = time.monotonic() + max_wall_s if max_wall_s else None
        try:
            while True:
                self.step()
                if self.state.data["status"] != "running":
                    break
                if deadline and time.monotonic() > deadline:
                    self.state.set_status("paused", "wall clock guard (controller)")
                    break
        except StopSignal as stop:
            # Preserve the specific stop status the step() already journaled
            # (plateau, paused); only a bare budget stop becomes "stopped".
            if self.state.data["status"] == "running":
                self.state.set_status("stopped", stop.reason)
        return self.state.data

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

        # Invariant 1/2: one change, measured by the frozen bench.
        train_ctx: dict[str, Any] = {"seed": st.data["iteration_counter"]}
        gpu = self._train(workdir, train_ctx)
        bench_ctx: dict[str, Any] = {"bench_target": self.spec.raw.get("bench_target", "")}
        score = self._bench(workdir, bench_ctx)
        wall = time.monotonic() - start

        st.finish_iteration(n, score)
        st.add_spend(gpu_hours=gpu, wall_s=wall)

        if self.spec.goal.met(score):
            st.set_status(
                "target_met",
                f"{self.spec.metric}={score:.4f} {self.spec.goal}",
            )
            return n

        if b.max_iterations and st.data["iteration_counter"] >= b.max_iterations:
            raise StopSignal(f"budget: max_iterations={b.max_iterations} reached")
        return n

    def _check_stop_rules(self) -> None:
        rules = self.spec.stop
        scores = self.state.scores
        best = self.state.data["best"]

        if rules.on_target and best and self.spec.goal.met(best["score"]):
            self.state.set_status("target_met", f"best={best['score']:.4f}")
            raise StopSignal("target met (recovered from state)")

        window = scores[-rules.plateau_window:]
        if (
            len(scores) >= rules.plateau_window
            and max(window) - min(window) < 1e-9
            and (best is None or max(window) <= best["score"] + 1e-9)
        ):
            self.state.set_status(
                "plateau",
                f"no improvement in {rules.plateau_window} iterations",
            )
            raise StopSignal(f"plateau: {rules.plateau_window} flat iterations")

        if len(scores) >= rules.regression_patience:
            tail = scores[-rules.regression_patience:]
            best_before = max(scores[:-rules.regression_patience]) if scores[:-rules.regression_patience] else None
            if best_before is not None and all(s < best_before for s in tail):
                self.state.set_status(
                    "paused",
                    f"{rules.regression_patience} consecutive regressions",
                )
                raise StopSignal("regression patience exceeded")


def _stable_target(campaign_id: str, iteration: int) -> str:
    """A per-campaign deterministic hash prefix used as the bench target."""
    return f"{abs(hash(campaign_id)) & 0xFFFFFFFF:08x}"


def run_campaign(
    spec_path: str | Path,
    root: str | Path | None = None,
    *,
    max_wall_s: float | None = None,
) -> dict[str, Any]:
    from onit.research.spec import CampaignSpec as _Spec

    spec = _Spec.load(spec_path)
    root = Path(root) if root else Path.home() / ".onit" / "research" / spec.id
    controller = CampaignController(spec, root)
    return controller.run(max_wall_s=max_wall_s)
