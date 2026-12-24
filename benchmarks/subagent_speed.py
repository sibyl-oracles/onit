"""Measure whether subagents are faster than one agent doing everything.

Runs the SAME independent subtasks through the real serving path two ways:

  solo      one chat() run whose instruction contains every subtask. The one
            agent works through them in its own turns.
  subagents the subagent mechanism itself: one nested chat() per subtask,
            gathered concurrently -- exactly what spawn_subagent does when the
            parent batches its calls in one turn (docs/SUBAGENTS.md). Driving
            the fan-out directly keeps the comparison mechanical: it measures
            the concurrency win, not whether a given model chose to delegate.

  auto      (optional, --with-auto) one chat() run whose prompt invites
            delegation without ordering it, to see what the model does on its
            own. Interpretive, not apples-to-apples.

Usage:
    python -m benchmarks.subagent_speed --tier smoke
    python -m benchmarks.subagent_speed --host http://localhost:8000/v1 \
        --model qwen3-27b --subtasks 3 --runs 2
    ONIT_BENCH_HOST=... python -m benchmarks.subagent_speed --dry-run

Writes JSON to benchmarks/data/subagent_speed/<stamp>.json and prints a table.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config as bench_config

# Three deliberately independent research subtasks (no shared facts, so there
# is no data dependency that would force serial execution). Each asks for a
# bounded answer: long enough that a solo agent spends real turns, short
# enough that a run finishes in minutes, not tens of minutes.
DEFAULT_SUBTASKS = (
    "Summarize how HTTPS certificate revocation works: CRLs, OCSP, and OCSP "
    "stapling. Say in one sentence which is fastest and why. Keep the answer "
    "under 200 words.",
    "Explain the difference between optimistic and pessimistic concurrency "
    "control in databases, with one real-world example of each. Keep the "
    "answer under 200 words.",
    "Explain what a bloom filter is, what it is used for, and its one "
    "trade-off, in under 200 words.",
)


def _serving(args: argparse.Namespace) -> dict:
    """Resolve host/model like the rest of the benchmark suite: env wins,
    then the agent's config, then the local-vLLM default."""
    serving = bench_config.resolve_serving()
    if args.host:
        serving["host"] = args.host
    if args.model:
        serving["model"] = args.model
    return serving


async def _one_run(serving: dict, instruction: str, label: str) -> dict:
    """One chat() run; returns {label, seconds, chars, ok, error}."""
    from onit.model.serving.chat import chat

    started = time.perf_counter()
    try:
        answer = await chat(
            host=serving["host"],
            host_key=serving.get("host_key", "EMPTY"),
            model=serving.get("model"),
            instruction=instruction,
            think=bool(serving.get("think", False)),
            tools=None,  # no registry: a plain Q&A run, one answer, no tools
            harness_tools=False,
            verbose=False,
        )
    except Exception as exc:  # a failed child must not sink the measurement
        return {
            "label": label,
            "seconds": round(time.perf_counter() - started, 2),
            "chars": 0,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}"[:300],
        }
    seconds = round(time.perf_counter() - started, 2)
    answer = answer or ""
    return {
        "label": label,
        "seconds": seconds,
        "chars": len(answer),
        "answer_text": answer,
        "ok": bool(answer.strip()),
        "error": None if answer.strip() else "empty answer",
    }


def _sections_answered(answer: str, count: int) -> int:
    """How many of the numbered subtasks a solo answer visibly addressed,
    judged by its section markers (``1.`` / ``1)`` / ``## 1`` ...)."""
    import re

    found = set()
    for n in range(1, count + 1):
        # ``\b`` (not ``[.)]``) so markdown headers like "## 1 HTTPS" count
        # too; the digit still must start a line, so "page 12" does not.
        if re.search(rf"(?m)^\s*(#+\s*)?{n}\b", answer):
            found.add(n)
    return len(found)


async def _solo(serving: dict, subtasks: list[str]) -> dict:
    """One agent, every subtask in one instruction."""
    instruction = (
        "Answer each of the following questions. Write them in order, one "
        "after the other, each as its own clearly numbered section.\n\n"
        + "\n\n".join(f"{i}. {t}" for i, t in enumerate(subtasks, start=1))
    )
    result = await _one_run(serving, instruction, "solo")
    # The answer text rides back on the result dict so the section count does
    # not depend on module-global state.
    result["subtasks_answered"] = (
        _sections_answered(result["answer_text"], len(subtasks)) if result["ok"] else 0
    )
    return result


async def _subagents(serving: dict, subtasks: list[str], max_parallel: int = 0) -> dict:
    """The subagent mechanism: one nested run per subtask, gathered
    concurrently -- the same gathered fan-out the parent's one-turn batch of
    spawn_subagent calls rides (docs/SUBAGENTS.md). ``max_parallel`` caps how
    many run at once (the same role max_concurrent_subagents plays in chat())."""
    coros = [_one_run(serving, task, f"subagent-{i}") for i, task in enumerate(subtasks, start=1)]
    if max_parallel and max_parallel < len(coros):
        sem = asyncio.Semaphore(max_parallel)

        async def _bounded(coro):
            async with sem:
                return await coro

        coros = [_bounded(c) for c in coros]
    runs = await asyncio.gather(*coros)
    ok = [r for r in runs if r["ok"]]
    return {
        "label": "subagents",
        "seconds": max((r["seconds"] for r in runs), default=0.0),
        "chars": sum(r["chars"] for r in runs),
        "ok": all(r["ok"] for r in runs),
        "error": "; ".join(r["error"] for r in runs if r["error"]) or None,
        "runs": runs,
        "subtasks_answered": len(ok),
        "subtasks_total": len(subtasks),
    }


async def _auto(serving: dict, subtasks: list[str]) -> dict:
    """One run whose prompt invites delegation without ordering it. Whether
    the model spawns subagents is its call -- this measures what it does."""
    instruction = (
        "Work through these independent questions. You may handle them any "
        "way you see fit:\n\n" + "\n\n".join(f"{i}. {t}" for i, t in enumerate(subtasks, start=1))
    )
    return await _one_run(serving, instruction, "auto")


def _pair_table(pairs: list[dict] | dict, row: int = 0) -> str:
    """Render one (or a list of) solo-vs-subagent pair(s)."""
    if isinstance(pairs, dict):
        pairs = [pairs]
    lines = [
        f"{'run':>4} | {'solo s':>8} | {'sub s':>8} | {'speedup':>7} | "
        f"{'solo ok':>7} | {'sub ok':>7}"
    ]
    lines.append("-" * len(lines[0]))
    for i, p in enumerate(pairs):
        sp = p["speedup"]
        lines.append(
            f"{row + i if row else p['run']:>4} | {p['solo_seconds']:>8.1f} | "
            f"{p['subagent_seconds']:>8.1f} | {sp:>6.2f}x | "
            f"{p['solo_answered']:>3}/{p['subtasks_total']:<3} | "
            f"{p['subagent_answered']:>3}/{p['subtasks_total']:<3}"
        )
    return "\n".join(lines)


async def measure(args: argparse.Namespace) -> dict:
    serving = _serving(args)
    subtasks = list(DEFAULT_SUBTASKS[: args.subtasks])
    if args.dry_run:
        print(f"[dry-run] host={serving['host']} model={serving.get('model')}")
        for i, t in enumerate(subtasks, 1):
            print(f"[dry-run] subtask {i}: {t[:70]}...")
        return {"dry_run": True}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pair_results: list[dict] = []
    for r in range(1, args.runs + 1):
        solo = await _solo(serving, subtasks)
        sub = await _subagents(serving, subtasks, args.max_parallel)
        # Solo is the baseline: speedup = solo wall / subagent wall. The
        # subagent wall is the slowest child, because the fan-out ends when
        # the last child returns.
        pair_results.append(
            {
                "run": r,
                "solo_seconds": solo["seconds"],
                "subagent_seconds": sub["seconds"],
                "speedup": round(solo["seconds"] / sub["seconds"], 2) if sub["seconds"] else None,
                "solo_answered": solo["subtasks_answered"],
                "subagent_answered": sub["subtasks_answered"],
                "subtasks_total": len(subtasks),
            }
        )
        print(_pair_table(pair_results[-1], row=len(pair_results)))

    if args.with_auto:
        auto = await _auto(serving, subtasks)
    else:
        auto = None

    speeds = [p["speedup"] for p in pair_results if p["speedup"]]
    summary = {
        "stamp": stamp,
        "host": serving["host"],
        "model": serving.get("model"),
        "think": serving.get("think", False),
        "subtasks": subtasks,
        "runs": pair_results,
        "auto": auto,
        "median_speedup": statistics.median(speeds) if speeds else None,
        "verdict": None,
    }
    if speeds:
        m = statistics.median(speeds)
        if m > 1.25:
            summary["verdict"] = (
                f"subagents win: median {m:.2f}x faster on {len(subtasks)} independent subtasks"
            )
        elif m < 0.8:
            summary["verdict"] = f"solo wins: median {1 / m:.2f}x slower for subagents"
        else:
            summary["verdict"] = f"no meaningful difference (median {m:.2f}x)"

    out_dir = Path(bench_config.__file__).parent / "data" / "subagent_speed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stamp}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\n{summary['verdict']}\nsaved: {out}")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", help="override the eval host (ONIT_BENCH_HOST wins)")
    p.add_argument("--model", help="override the eval model (ONIT_BENCH_MODEL wins)")
    p.add_argument("--subtasks", type=int, default=3, choices=(1, 2, 3))
    p.add_argument("--runs", type=int, default=2)
    p.add_argument(
        "--with-auto",
        action="store_true",
        help="also run one model-discretion run (not comparable)",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--max-parallel",
        type=int,
        default=0,
        help="cap concurrent subagent children (0 = all at once). "
        "On a rate-limiting cloud endpoint (Ollama cloud "
        "answers 429 under parallel load), set this to the "
        "endpoint's real concurrency; the comparison stays "
        "fair because solo is unaffected either way.",
    )
    args = p.parse_args()
    summary = asyncio.run(measure(args))
    return 0 if summary.get("dry_run") or summary.get("verdict") else 1


if __name__ == "__main__":
    sys.exit(main())
