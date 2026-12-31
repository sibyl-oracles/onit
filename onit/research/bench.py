"""Benchmark protocol (plan 6.5, M4): the ruler the campaign scores with.

Invariants the module enforces by construction:
  1. the protocol is *frozen* before the first experiment: its checksum is
     journaled and every subsequent run must recompute the same checksum;
  2. scores come from the protocol, never from the proposer: a run whose
     ``protocol.sha256`` does not match is rejected;
  3. every score is appended to ``ledger.csv`` with the protocol checksum,
     so any later number can be traced to the exact protocol version.

A task registers a protocol as a callable ``(workdir, ctx) -> float`` plus a
``describe()`` that returns a stable text blob -- the blob is what is
checksummed, so a change in the protocol text is a frozen-protocol violation.
"""

from __future__ import annotations

import csv
import hashlib
import time
from pathlib import Path
from typing import Any, Callable

LEDGER_COLUMNS = [
    "ts",
    "iteration",
    "metric",
    "score",
    "protocol_sha256",
    "params_m",
    "rtf",
    "status",
    "notes",
]

ScoreFn = Callable[[Path, dict[str, Any]], float]


class ProtocolFrozenViolation(RuntimeError):
    """The protocol text changed after the first journaled run."""


def protocol_checksum(description: str) -> str:
    return hashlib.sha256(description.encode()).hexdigest()


class BenchProtocol:
    """A named, frozen, checksummed benchmark protocol."""

    def __init__(
        self,
        name: str,
        metric: str,
        describe: str,
        score_fn: ScoreFn,
        *,
        supercedes: tuple[str, ...] = (),
    ) -> None:
        self.name = name
        self.metric = metric
        self.describe = describe
        self.score_fn = score_fn
        self.sha256 = protocol_checksum(describe)
        # Predecessor checksums this protocol version explicitly supersedes
        # (a shipped bench-bug fix).  Resuming a campaign frozen on one of
        # these is allowed and journaled; anything else is a violation.
        self.supercedes = tuple(supercedes)

    def score(
        self, workdir: Path, ctx: dict[str, Any], *, expected_sha: str | None = None
    ) -> float:
        if expected_sha and expected_sha != self.sha256:
            raise ProtocolFrozenViolation(
                f"protocol {self.name}: checksum mismatch "
                f"(state expects {expected_sha[:12]}, current {self.sha256[:12]})"
            )
        return float(self.score_fn(workdir, ctx))


class Ledger:
    """Append-only CSV of every score the campaign ever produced."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="") as fh:
                csv.writer(fh).writerow(LEDGER_COLUMNS)

    def append(self, **row: Any) -> None:
        with self.path.open("a", newline="") as fh:
            csv.writer(fh).writerow([row.get(c, "") for c in LEDGER_COLUMNS])

    def rows(self) -> list[dict[str, str]]:
        with self.path.open(newline="") as fh:
            return list(csv.DictReader(fh))

    def best(self, metric: str | None = None) -> dict[str, str] | None:
        rows = [r for r in self.rows() if r["status"] == "ok"]
        if metric:
            rows = [r for r in rows if r["metric"] == metric]
        if not rows:
            return None
        return max(rows, key=lambda r: float(r["score"]))


def frozen_protocol_guard(
    protocol: BenchProtocol, root: Path, *, allow_revision: tuple[str, ...] = ()
) -> str:
    """Journal the protocol checksum once; thereafter require it to match.

    Returns the checksum.  Raises ProtocolFrozenViolation if the campaign
    already journaled a different checksum -- i.e. someone edited the bench
    mid-campaign, and no score produced after that may be compared.

    Exception: an *explicit, code-shipped revision*.  ``allow_revision``
    lists predecessor checksums the shipped code itself declares superseded
    (e.g. a bench bug that scored ground truth instead of model output).
    Resuming under a revised protocol re-arms the marker, journals
    ``protocol_revised`` with both checksums, and leaves the old ledger rows
    untouched -- scores from the old protocol are never compared as if they
    came from the new one, because every ledger row carries its own
    protocol_sha256.
    """
    marker = root / "bench" / "protocol.sha256"
    marker.parent.mkdir(parents=True, exist_ok=True)
    if marker.exists():
        recorded = marker.read_text().strip()
        if recorded and recorded != protocol.sha256:
            if recorded in allow_revision:
                marker.write_text(protocol.sha256)
                rev = root / "bench" / "protocol_revisions.log"
                with rev.open("a") as fh:
                    fh.write(f"{time.time()}\t{recorded}\t->\t{protocol.sha256}\t{protocol.name}\n")
                return protocol.sha256
            raise ProtocolFrozenViolation(
                f"bench protocol was edited mid-campaign: journaled "
                f"{recorded[:12]}, current {protocol.sha256[:12]}"
            )
        return recorded or protocol.sha256
    marker.write_text(protocol.sha256)
    return protocol.sha256


def report(ledger: Ledger) -> dict[str, Any]:
    """A compact summary for the campaign report."""
    rows = ledger.rows()
    ok = [r for r in rows if r["status"] == "ok"]
    scores = [float(r["score"]) for r in ok]
    return {
        "runs": len(rows),
        "ok": len(ok),
        "best": max(scores) if scores else None,
        "last": scores[-1] if scores else None,
        "protocol_sha256": ok[-1]["protocol_sha256"][:12] if ok else None,
    }
