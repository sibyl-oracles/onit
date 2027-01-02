"""Campaign state: crash-safe, journal-backed (plan 6.4).

``state.json`` is rewritten atomically (tmp + os.replace) after every mutation,
and every iteration is appended to ``journal.jsonl``.  A kill -9 at any point
leaves the previous consistent state and the full history on disk; the
controller resumes from ``state.json`` and re-derives stop conditions from the
journal.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


class CampaignState:
    """Controller state: iterations, results, budget spend, phase."""

    def __init__(self, root: Path, spec_id: str) -> None:
        self.root = Path(root)
        self.state_path = self.root / "state.json"
        self.journal_path = self.root / "journal.jsonl"
        self.data: dict[str, Any] = {
            "spec_id": spec_id,
            "phase": "iterate",
            "iterations": [],  # [{n, change, score, metrics, status, ts}]
            "spend": {"gpu_hours": 0.0, "usd": 0.0, "wall_s": 0.0},
            "iteration_counter": 0,
            "best": None,  # {score, iteration}
            "status": "running",  # running | target_met | plateau | paused | stopped
        }
        self._load()

    # -- persistence ------------------------------------------------------
    def _load(self) -> None:
        if self.state_path.exists():
            loaded = json.loads(self.state_path.read_text())
            # M33: a state.json from an older or hand-written checkpoint may
            # lack keys the controller expects (e.g. ``iterations``).  Keep
            # the recorded values, fill the rest from the schema -- resuming
            # must never crash on a stale checkpoint.
            for key, default in self.data.items():
                loaded.setdefault(key, json.loads(json.dumps(default)))
            self.data = loaded

    def save(self) -> None:
        _atomic_write_json(self.state_path, self.data)

    def journal(self, event: str, **fields: Any) -> None:
        record = {"ts": time.time(), "event": event, **fields}
        _append_jsonl(self.journal_path, record)

    def journal_entries(self) -> list[dict[str, Any]]:
        """Read the journal back (plan rendering, M11)."""
        path = self.journal_path
        if not path.exists():
            return []
        out = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def heartbeat(self) -> None:
        """Stamp "the controller is alive, iteration N is in flight".

        Written at the start of every train call; a report/status can then
        tell a healthy mid-iteration campaign from one whose process died
        days ago while status still says "running" (M10.1).
        """
        it = self.data["iterations"][-1] if self.data["iterations"] else None
        self.data["heartbeat"] = {
            "ts": time.time(),
            "iteration": it["n"] if it else None,
            "pid": os.getpid(),
        }
        self.save()
        self.journal("heartbeat", iteration=it["n"] if it else None)

    def heartbeat_age(self) -> float | None:
        """Seconds since the last heartbeat; None if never written."""
        hb = self.data.get("heartbeat")
        return time.time() - float(hb["ts"]) if hb and hb.get("ts") else None

    # -- mutations (each save()s; cheap at campaign scale) ----------------
    def begin_iteration(self, change: str) -> int:
        self.data["iteration_counter"] += 1
        n = self.data["iteration_counter"]
        self.data["iterations"].append(
            {"n": n, "change": change, "status": "running", "ts": time.time()}
        )
        self.save()
        self.journal("iteration_begin", n=n, change=change)
        return n

    def finish_iteration(
        self,
        n: int,
        score: float,
        status: str = "ok",
        metrics: dict[str, Any] | None = None,
    ) -> None:
        entry = self.data["iterations"][-1]
        assert entry["n"] == n
        entry.update({"score": score, "status": status, "metrics": metrics or {}})
        import math

        best = self.data["best"]
        if (
            best is None
            and status == "ok"
            and isinstance(score, (int, float))
            and math.isfinite(score)
        ):
            self.data["best"] = {"score": score, "iteration": n}
        elif (
            best is not None
            and status == "ok"
            and isinstance(score, (int, float))
            and math.isfinite(score)
            and score > best["score"]
        ):
            self.data["best"] = {"score": score, "iteration": n}
        self.save()
        self.journal("iteration_end", n=n, score=score, status=status)

    def add_spend(self, gpu_hours: float = 0.0, usd: float = 0.0, wall_s: float = 0.0) -> None:
        spend = self.data["spend"]
        spend["gpu_hours"] += gpu_hours
        spend["usd"] += usd
        spend["wall_s"] += wall_s
        self.save()

    def set_phase(self, phase: str) -> None:
        self.data["phase"] = phase
        self.save()
        self.journal("phase", phase=phase)

    def set_status(self, status: str, reason: str = "") -> None:
        self.data["status"] = status
        if reason:
            self.data["reason"] = reason
        self.save()
        self.journal("status", status=status, reason=reason)

    # -- reads -------------------------------------------------------------
    @property
    def scores(self) -> list[float]:
        import math

        # M12: constraint_violation iterations carry a real frozen-bench
        # score too.  Excluding them left the stop rules blind when every
        # iteration violated (e.g. the target metric pinned as a constraint):
        # `scores` stayed empty, plateau/regression never fired, and the loop
        # ground to max_iterations looking like it had done nothing.
        return [
            it["score"]
            for it in self.data["iterations"]
            if it.get("status") in ("ok", "constraint_violation")
            and isinstance(it.get("score"), (int, float))
            and math.isfinite(it["score"])
        ]

    def recent_scores(self, window: int) -> list[float]:
        return self.scores[-window:]
