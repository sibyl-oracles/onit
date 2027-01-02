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
"""``\\research`` \u2014 the research loop (Loop E) inside the text chat session.

The campaign controller already exists as a CLI subcommand
(``onit research run``, :mod:`onit.research.cli`).  This module does not
re-implement any of it; it is a thin surface over the same entry points so a
campaign can be started, watched and reported without leaving the chat:

- ``\\research run <campaign.yaml> [--root DIR] [--max-wall-s N]``
- ``\\research status [DIR]``
- ``\\research report [DIR]``
- ``\\research start [STATEMENT]`` / ``\\research stop`` -- start or stop a
- research campaign (M26 user-facing verbs; ``mode on|off`` still works).
  on, the prompt shows the mode and the goal, and every message typed is
  routed to the model as a research brief (state the problem, onit does the
  rest).

Two decisions worth writing down:

**Blocking, with a guard.**  ``run_campaign`` is a synchronous call that can
run for hours by design (the plan's budget section).  ``dispatch()`` runs on
the session's event loop, so the run is pushed onto a worker thread via
``asyncio.to_thread`` \u2014 the chat stays responsive for ``\\research status``
\u2014 and, unless the caller passes ``--max-wall-s`` explicitly, a default guard
of 300 s is applied.  The guard is a UI courtesy, not a budget: the campaign
resumes from ``state.json`` on the next ``\\research run`` with the same spec.

**Default root from the spec id.**  Same rule as the CLI: no ``--root`` means
``~/.onit/research/<campaign-id>/``, so a campaign started in chat resumes
from the CLI and the other way round with no flags to remember.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from ..research.cli import _campaign_root as _cli_campaign_root

# The default wall guard per run_campaign chunk when the user did not pick
# one.  Not the campaign's budget -- the spec's ``budget.wall_clock`` (and the
# stop conditions) own that.  A chunk that hits the guard checkpoints and is
# auto-relaunched by the caller (see _run), so a training iteration that
# outlives five minutes is measured, not abandoned at "paused" forever.
DEFAULT_MAX_WALL_S = 300.0
# Auto-relaunch bound: chunks per dispatch.  48 x 300 s = 4 h of continuous
# progress before the run yields back to the user with a paused note.
MAX_CHUNKS = 48

USAGE = (
    "\\research start <TASK + GOALS + CONSTRAINTS>  Start a research campaign.\n"
    "  \\research stop                            Stop the running campaign.\n"
    "  \\research run <campaign.yaml> [--root DIR] [--max-wall-s N]  "
    "Start (or resume) a campaign.\n"
    "  \\research status [DIR]                    Show campaign state as JSON.\n"
    "  \\research report [DIR]                    Write and show report.md.\n"
    "  \\research resume [DIR]                   Resume a checkpointed campaign.\n"
    "  (\\research mode on|off still works as an alias for start|stop.)"
)


def _parse(arg: str) -> tuple[str, list[str]]:
    """Split '\\research' arguments into (verb, rest).

    shlex, not split(): spec paths are quoted as often as they are not.
    """
    try:
        parts = shlex.split(arg.strip())
    except ValueError as e:
        return "error", [f"could not parse arguments: {e}"]
    if not parts:
        return "help", []
    return parts[0].lower(), parts[1:]


def _flags(tokens: list[str]) -> tuple[list[str], dict[str, str], list[str]]:
    """Split tokens into positionals, --flag value pairs, and errors."""
    pos: list[str] = []
    flags: dict[str, str] = {}
    errors: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("--"):
            name = t[2:]
            if i + 1 >= len(tokens):
                errors.append(f"--{name} needs a value")
                i += 1
                continue
            flags[name] = tokens[i + 1]
            i += 2
        else:
            pos.append(t)
            i += 1
    return pos, flags, errors


def _default_root(spec: str) -> Path:
    """The CLI's rule for where a campaign root defaults to."""
    return _cli_campaign_root(type("Args", (), {"spec": spec, "root": None})())


def _reset_stale_checkpoint(root: Path, new_spec: dict[str, Any]) -> str:
    """Archive an existing checkpoint when mode-on re-declares the campaign.

    M14: ``\\research mode on`` declares a campaign.  A ``state.json``
    already in the default root belongs to a previous run of it -- possibly
    under an older target, possibly left ``paused`` with a dead history
    (iteration 30, best -, spend 0).  Resuming that checkpoint replays the
    old score history: the stop rules fire on scores the new declaration
    never produced, before any fresh iteration, and the launch "stops
    without doing anything".  So mode-on always archives the old checkpoint
    aside (never deleted: the journal is the campaign's record) and starts
    at iteration 1; ``\\research run``/``resume`` remain the way to continue
    an existing campaign deliberately.
    """
    if not (root / "state.json").exists():
        return ""
    import time as _time

    stamp = _time.strftime("%Y%m%d-%H%M%S")
    archived = []
    for name, arch in (
        ("state.json", f"state.{stamp}.json"),
        ("journal.jsonl", f"journal.{stamp}.jsonl"),
    ):
        src = root / name
        if src.exists():
            src.rename(root / arch)
            archived.append(arch)
    return (
        "\nReset:   prior campaign state archived ("
        + ", ".join(archived)
        + ") -- mode on starts fresh; use \\research resume to continue "
        "the archived campaign instead."
    )


def _latest_campaign_root() -> Path | None:
    """Most recently updated campaign root under ~/.onit/research/.

    A root counts when it holds any campaign file (state.json, spec.json or
    campaign.yaml) -- not just a checkpoint -- so an auto-launch that aborted
    at dependency install is still discoverable by resume/status.
    """
    base = Path.home() / ".onit" / "research"
    if not base.is_dir():
        return None
    roots = [
        d
        for d in base.glob("*")
        if d.is_dir()
        and any((d / n).exists() for n in ("state.json", "spec.json", "campaign.yaml"))
    ]
    if not roots:
        return None
    return max(roots, key=lambda d: max(p.stat().st_mtime for p in d.iterdir()))


def _fmt_status(state: dict) -> str:
    """The fields a person actually checks, in the order they check them."""
    best = state.get("best") or {}
    spend = state.get("spend") or {}
    lines = [
        f"campaign : {state.get('spec_id')}",
        f"status   : {state.get('status')}",
        f"phase    : {state.get('phase')}",
        f"iteration: {state.get('iteration_counter')}",
        f"best     : {best.get('score') if best else '-'}"
        + (f" (iteration {best.get('iteration')})" if best else ""),
        f"spend    : {spend.get('gpu_hours', 0)} gpu-h, ${spend.get('usd', 0)}, "
        f"{spend.get('wall_s', 0):.0f}s wall",
    ]
    return "\n".join(lines)


def _plan_completion_summary(root: Path) -> str:
    """The detailed summary printed when a plan-only campaign finishes (M29).

    Reads the state and the two artifacts rather than replaying events, so
    it stays true after a resume: what was researched, how many excerpts
    and references the plan rests on, how many stages, where it published.
    """
    lines = ["research: campaign complete -- summary"]
    try:
        import json as _json

        state = _json.loads((root / "state.json").read_text())
    except Exception:  # noqa: BLE001 -- summary is best-effort
        state = {}
    phase = state.get("phase") or "?"
    status = state.get("status") or "?"
    lines.append(f"  status: {status} (phase: {phase})")
    passes: list = []
    refs = stages = excerpts = 0
    repo = push = None
    for e in state.get("journal") or []:
        ev = e.get("event")
        if ev == "plan_phase":
            passes = e.get("passes") or []
            excerpts = e.get("web_results") or 0
        elif ev == "plan_published":
            r = e.get("result") or e
            repo = r.get("repo") or r.get("remote")
            push = r.get("push")
        elif ev == "plan_summary":
            refs = e.get("references") or 0
            stages = e.get("stages") or 0
    lines.append(
        f"  research: {excerpts} excerpts gathered; passes run:"
        f" {', '.join(str(p) for p in passes) or 'none'}"
    )
    lines.append(f"  plan: {stages} stages, {refs} numbered references")
    for name in ("RESEARCH.md", "PLAN.md"):
        f = root / name
        if f.exists():
            lines.append(f"  artifact: {root / name} ({f.stat().st_size} bytes)")
    if push or repo:
        lines.append(f"  published: {repo or 'remote'} -- {push}")
    lines.append("  next: review RESEARCH.md/PLAN.md; extend the spec's phases to enable iterating")
    return "\n".join(lines)


def _progress_line(event: dict) -> str | None:
    """One text-UI line for a controller progress event, or None to skip.

    Deliberately terse and score-first: while a campaign runs the user is
    watching a loop, not reading prose -- the same shape as the tool-call /
    tool-result stream an ordinary task prints.
    """
    ev = event.get("event")
    n = event.get("iteration")
    if ev == "iteration_begin":
        change = event.get("change") or ""
        return f"research: iteration {n} started ({change})"
    # M34: the strategy stream -- the critic's hypothesis, the violation
    # feedback and the pivots are the events that show *why* the loop is
    # doing what it does.  They were mapped nowhere before and dropped
    # silently, which is why the campaign looked like it trained randomly.
    if ev == "hypothesis":
        variable = event.get("variable") or "?"
        params = event.get("params") or {}
        clean = {k: v for k, v in params.items() if k not in ("variable", "violated")}
        return f"research: hypothesis iter {n} -- change {variable} {clean or ''}".rstrip()
    if ev == "constraint_violation_feedback":
        return (
            f"research: iter {n} constraint feedback (streak "
            f"{event.get('streak', 0)}/{event.get('patience', 0)}): "
            f"{event.get('reason') or ''}"
        )
    if ev == "strategy_pivot":
        kind = event.get("kind") or "plateau"
        return (
            f"research: strategy pivot ({kind}) -- {event.get('reason') or ''}"
            " -- rotating to a fresh lever"
        )
    if ev == "iteration_end":
        parts = [f"research: iteration {n}"]
        score = event.get("score")
        status = event.get("status", "ok")
        if status != "ok":
            parts.append(f"{status}")
            reason = event.get("reason")
            if reason:
                parts.append(f"({reason})")
            violated = event.get("violated")
            if violated:
                parts.append(f"violates {', '.join(violated)}")
        elif isinstance(score, (int, float)):
            parts.append(f"score={score:.4f}")
        best = event.get("best")
        if event.get("best_is_new") and best is not None:
            parts.append(f"new best {best:.4f}")
        spend = event.get("spend") or {}
        gpu = spend.get("gpu_hours", 0.0)
        wall = spend.get("wall_s", 0.0)
        parts.append(f"[{gpu:.2f} gpu-h, {wall:.0f}s]")
        return " ".join(parts)
    if ev == "stop":
        # M18: the per-chunk wall guard pauses the campaign so the caller can
        # auto-relaunch it -- that is a checkpoint, not a quit.  Naming it a
        # stop made every guard chunk look like the loop gave up.
        if event.get("status") == "paused" and "wall clock guard" in (event.get("reason") or ""):
            return "research: guard checkpoint -- auto-resuming"
        return f"research: loop stopped -- {event.get('status')}" + (
            f" ({event.get('reason')})" if event.get("reason") else ""
        )
    if ev == "dep":
        pkg, phase = event.get("pkg"), event.get("phase")
        if pkg and phase:
            return f"research: deps {phase}: {pkg}"
    # M26: the plan-only phases stream events too -- the campaign used to
    # run research -> plan -> publish in total silence because the lines
    # below were missing and _make_sink dropped every event that had no
    # mapping here.
    if ev == "phase":
        return f"research: phase {event.get('phase')}"
    if ev == "resume":
        # M32: a resumed campaign says which stage it continues from.
        stage = event.get("stage") or "?"
        if stage == "iterate":
            return "research: resume -- plan published, entering the iterate loop"
        return f"research: resume -- continuing from the {stage} phase"
    if ev == "plan_push":
        return f"research: plan push -- {event.get('result')}"
    if ev == "plan_research":
        # M29: the planner's passes stream as they run, like tool calls do.
        # M30: the web pass also streams per-query progress, so the search
        # (up to a minute of silent network time) is visible.
        stage = event.get("stage") or "?"
        if stage == "web":
            if event.get("query"):
                if event.get("error"):
                    return f"research: literature search -- '{event['query']}' failed ({event['error']})"
                return (
                    f"research: literature search -- '{event['query']}' "
                    f"-- {event.get('results', 0)} hits ({event.get('done', 0)} total)"
                )
            return (
                f"research: literature search -- {event.get('results', 0)} excerpts"
                f" from {event.get('queries', 0)} queries"
            )
        return f"research: pass {stage} -- running"
    if ev == "plan_summary":
        # M29: one honest line about what the research phase produced.
        return (
            f"research: plan draft -- {event.get('stages', 0)} stages,"
            f" {event.get('references', 0)} references,"
            f" {event.get('web_results', 0)} excerpts"
            f" (passes: {', '.join(event.get('passes') or []) or 'none'})"
        )
    if ev == "plan_published":
        r = event.get("result") or {}
        where = r.get("repo") or r.get("remote") or "campaign root"
        push = str(r.get("push") or "")
        note = "pushed" if push == "pushed" else f"push: {push or 'written locally'}"
        return f"research: plan published ({note} -> {where})"
    if ev == "launch":
        # M30: the launch steps stream too -- the user sees the work from the
        # first second instead of waiting in silence for the first phase.
        phase = event.get("phase")
        if phase == "brief":
            task = event.get("task")
            return f"research: launch -- parsing brief" + (f" (task: {task})" if task else "")
        if phase == "repo_named":
            return f"research: launch -- repository {event.get('repo')}"
        if phase == "repo_resolved":
            err = event.get("error")
            if err:
                return f"research: launch -- repository {event.get('repo')} -- {err}"
            return f"research: launch -- repository resolved to {event.get('repo')}"
        if phase == "spec":
            return f"research: launch -- spec written to {event.get('path')}"
    return None


def _heartbeat_line(state: dict) -> str | None:
    """One proactive status line from the checkpointed state (M32)."""
    best = state.get("best") or {}
    spend = state.get("spend") or {}
    parts = [
        f"research: status -- {state.get('status', '?')} ({state.get('phase', '?')})",
        f"iteration {state.get('iteration_counter', 0)}",
    ]
    if best:
        parts.append(f"best {best.get('score')}")
    spend = spend or {}
    parts.append(
        f"[{float(spend.get('gpu_hours') or 0.0):.2f} gpu-h,"
        f" {float(spend.get('wall_s') or 0.0):.0f}s]"
    )
    return " | ".join(parts)


def _make_sink(chat_ui, ui_loop):
    """A progress sink that hops controller-thread events onto the UI loop.

    Fire and forget: a UI that cannot print must never break a campaign.
    """

    def _sink(event: dict) -> None:
        if chat_ui is None:
            return
        line = _progress_line(event)
        if line is None:
            return

        def _show() -> None:
            try:
                chat_ui.notice(line, level="info")
            except Exception:
                pass

        ui_loop.call_soon_threadsafe(_show)

    return _sink


async def cmd_research(agent, arg: str) -> str:
    """Entry point for the text UI's ``\\research`` command."""
    verb, tokens = _parse(arg)

    if verb == "help" or not arg.strip():
        return (
            "The research loop (docs/research-loop/RESEARCH_LOOP_PLAN.md, Loop E) from inside "
            "the session.\n" + USAGE
        )

    # M26: ``start`` is the user-facing verb for a brief-set campaign
    # (``mode on`` remains an alias); ``stop`` existed and is unchanged.
    if verb == "start":
        verb = "mode"
        tokens = ["on"] + tokens
        # M31: say so the moment the verb lands.  The old flow printed
        # nothing until the brief parser, the GitHub owner lookup and the
        # dependency install had all finished -- a couple of silent minutes
        # -- and then dropped one multi-line preamble.  The status line goes
        # to the UI now, before any of that work starts.
        chat_ui_early = getattr(agent, "chat_ui", None) if agent is not None else None
        if chat_ui_early is not None and tokens[1:]:
            try:
                chat_ui_early.notice("research: campaign starting -- parsing brief", level="info")
            except Exception:  # noqa: BLE001 -- the reply carries the status too
                pass
    if verb in ("run", "status", "report", "mode", "stop", "resume"):
        pass
    elif verb == "error":
        return "\\research: " + (tokens[0] if tokens else "bad arguments")
    else:
        return f"\\research: unknown command '{verb}'.\n{USAGE}"

    # -- stop ---------------------------------------------------------------
    # Cancels the auto-launched loop task (M8).  The controller checkpoints
    # state.json after every step, so the campaign resumes with \research run.
    if verb == "stop":
        task = getattr(agent, "research_task", None) if agent is not None else None
        if task is None:
            return "\\research stop: no running campaign to stop."
        if task.done():
            return "\\research stop: the campaign already finished."
        task.cancel()
        return (
            "\\research stop: cancelling the campaign.\n"
            "State is checkpointed; \\research resume (or \\research run"
            " <spec>) continues it."
        )

    # -- mode --------------------------------------------------------------
    # Research-loop mode is session state, not a campaign run: it flips the
    # prompt into research mode and routes prose to the model as a brief.
    # It needs the agent handle; the tests dispatch with agent=None and only
    # exercise the campaign verbs, so mode without an agent is refused.
    if verb == "mode":
        if agent is None:
            return "\\research mode: no session to hold the mode (agent is None)."
        from . import research_mode as _rm

        if not tokens:
            return "\\research start: give the task, goals and constraints.\n" + USAGE
        switch = tokens[0].lower()
        if switch == "off":
            if _rm.turn_off(agent):
                if getattr(agent, "chat_ui", None) is not None:
                    agent.chat_ui.research_mode = None
                # M8: a mode-off with an auto-launched loop running cancels
                # it -- mode off means "I am done with this research loop",
                # and a silently-running campaign behind a plain prompt is
                # not what the user asked for.  State stays checkpointed.
                task = getattr(agent, "research_task", None)
                if task is not None and not task.done():
                    task.cancel()
                    agent.research_task = None
                    return (
                        "Research-loop mode OFF. Loop cancelled (state is "
                        "checkpointed; \\research run <spec> resumes it). "
                        "Prompt back to the plain one."
                    )
                return "Research-loop mode OFF. Prompt back to the plain one."
            return "Research-loop mode was already off."
        if switch != "on":
            return f"\\research mode: unknown switch '{tokens[0]}'.\\n{USAGE}"
        brief = " ".join(tokens[1:]).strip()
        if not brief:
            return (
                "\\research start: state the task, goals and constraints, e.g.\n"
                "  \\research start train a TTS model with MOS >= 4.3, "
                "params < 10M, RTF < 1.0"
            )
        mode = _rm.turn_on(agent, brief)
        if getattr(agent, "chat_ui", None) is not None:
            agent.chat_ui.research_mode = mode

        # M8 auto-launch: when the brief carries a parsable goal + constraints,
        # mode-on writes the campaign spec and starts the loop immediately --
        # the user stated the problem, the loop runs; they no longer have to
        # shepherd the model through "now write the spec, now run it".  A
        # brief that does not parse keeps the old chat-driven behavior (the
        # preamble routes prose to the model) and reports why.
        launch_error = ""
        spec_path = None
        chat_ui = getattr(agent, "chat_ui", None)
        reset_note = ""
        # M30: the launch preamble streams through the same sink the campaign
        # events use, so the user sees the work the moment it starts instead
        # of waiting in silence for the first phase event.  The sink is
        # created before the brief parse: parse_brief_phased resolves a bare
        # repo name against GitHub (a network call) and that must be visible.
        import asyncio as _asyncio

        _launch_loop = _asyncio.get_running_loop()
        launch_sink = _make_sink(chat_ui, _launch_loop)
        if chat_ui is not None:
            from ..research.spec import SpecError

            try:
                from ..research.brief import parse_brief_phased

                # M23: brief-set campaigns are plan-only until the iterate
                # phase is enabled later (phased rollout, user's call).
                spec_dict = parse_brief_phased(brief, progress=launch_sink)
                import yaml

                root = Path.home() / ".onit" / "research" / spec_dict["id"]
                root.mkdir(parents=True, exist_ok=True)
                spec_path = root / "campaign.yaml"
                # M14: an existing checkpoint here belongs to the previous
                # brief; archive it when the campaign identity changed.
                reset_note = _reset_stale_checkpoint(root, spec_dict)
                spec_path.write_text(yaml.safe_dump(spec_dict, sort_keys=False))
                launch_sink({"event": "launch", "phase": "spec", "path": str(spec_path)})
            except SpecError as exc:
                launch_error = str(exc)
                spec_path = None

        if spec_path is None:
            return (
                "Research-loop mode ON.\n"
                f"Goal:   {brief}\n\n"
                + (
                    f"Auto-launch skipped: {launch_error}\n"
                    "State the goal as 'metric >= value, params < NM, ...' or\n"
                    "run '\\research run <campaign.yaml>' with a hand-written\n"
                    "spec.\n\n"
                    if launch_error
                    else ""
                )
                + "Now just state the problem and constraints in plain prose -- each\n"
                "message is sent to the model as a research brief, and the model\n"
                "writes the campaign spec, runs the loop and iterates until the\n"
                "target beats the SOTA or a stop condition fires.\n"
                "The prompt shows the mode and the goal while it is on.\n"
                "\\research stop cancels it."
            )

        # M9: a real task needs real packages.  Missing deps are installed
        # (pip) *before* the loop starts so the campaign does not burn
        # iterations on ModuleNotFoundError.  A required dep that fails to
        # install aborts the launch (the spec stays written -- rerunning the
        # same command resumes, not restarts); an optional scorer that fails
        # downgrades that metric to its journaled proxy (M7 invariant) and
        # the reply says so.
        import asyncio

        parsed = None
        from ..research.spec import CampaignSpec

        parsed = CampaignSpec.from_dict(__import__("yaml").safe_load(spec_path.read_text()))
        dep_note = ""
        if parsed.task and parsed.task != "null":
            try:
                from ..research.deps import ensure_task_deps

                # M30: the dependency install streams its own events; give it
                # the same sink so "research: deps present: torch" shows up.
                deps = await asyncio.to_thread(
                    ensure_task_deps, parsed.task, root=spec_path.parent, progress=launch_sink
                )
            except Exception as exc:
                from . import research_mode as _rm2

                _rm2.turn_off(agent)
                if getattr(agent, "chat_ui", None) is not None:
                    agent.chat_ui.research_mode = None
                return (
                    "Research-loop mode ON -- launch aborted at dependency install.\n"
                    f"Goal:   {brief}\n"
                    f"Spec:   {spec_path}\n"
                    f"Error:  {exc}\n\n"
                    "Rerun the same \\research start command to resume, or run\n"
                    "\\research resume to continue from the written spec without\n"
                    "re-parsing the brief.  (pip's output for the failure is in\n"
                    f"{spec_path.parent / 'deps.json'}.)"
                )
            if deps["proxies"]:
                dep_note = (
                    "\nNote: "
                    + "; ".join(deps["proxies"])
                    + " -- scored as journaled proxies until installed."
                )

        # The loop runs on a worker thread; the task handle lives on the agent
        # so \research stop / mode off can cancel it.  Progress streams to the
        # UI through the same sink \research run uses.
        import asyncio

        ui_loop = asyncio.get_running_loop()
        sink = _make_sink(chat_ui, ui_loop)

        def _run():
            from ..research.campaign import run_campaign

            return run_campaign(spec_path, str(spec_path.parent), progress=sink)

        task = asyncio.create_task(asyncio.to_thread(_run))
        agent.research_task = task

        def _done(fut) -> None:
            # Surface a crashed loop in the UI; a cancelled one is the user
            # stopping it and needs no message.  M29: a finished plan-only
            # campaign ends with a detailed summary, not silence.
            if fut.cancelled():
                return
            exc = fut.exception()
            if exc is not None and chat_ui is not None:
                try:
                    chat_ui.notice(f"research: loop crashed -- {exc}", level="error")
                except Exception:
                    pass
                return
            if chat_ui is not None:
                try:
                    chat_ui.notice(_plan_completion_summary(spec_path.parent), level="info")
                except Exception:
                    pass

        task.add_done_callback(_done)

        # M31: the long preamble was the launch's only output and it arrived
        # only after brief parsing + owner resolution + dependency install.
        # Those steps now stream their own lines through the sink, so the
        # preamble is a compact status card: what is running, where, how to
        # stop it.
        return (
            "Research-loop mode ON -- campaign auto-launched.\n"
            f"Goal:   {brief}\n"
            f"Spec:   {spec_path}\n"
            f"Task:   {parsed.task}  target {parsed.metric} {parsed.goal}\n"
            f"Root:   {spec_path.parent}\n"
            "Status: launching (streams below); \\research stop cancels." + reset_note + dep_note
        )

    pos, flags, errors = _flags(tokens)
    if errors:
        return "\\research: " + "; ".join(errors) + "\n" + USAGE

    if verb == "status" or verb == "report":
        if flags.get("root") or pos:
            root = Path(flags.get("root") or pos[0]).expanduser()
        else:
            # No argument: fall back to the most recently updated campaign
            # root under ~/.onit/research/ (same rule \research resume uses),
            # so a launch that aborted before the first checkpoint -- or one
            # that finished days ago -- is still discoverable.
            root = _latest_campaign_root()
            if root is None:
                return (
                    f"\\research {verb}: no campaign under "
                    f"{Path.home() / '.onit' / 'research'}.\n"
                    "Start one with \\research start <task + goals + constraints>."
                )
        state_path = root / "state.json"
        if not state_path.exists():
            # A campaign may exist without state.json: an auto-launch that
            # aborted at dependency install writes campaign.yaml/spec.json
            # but never a checkpoint.  Report what IS there instead of a
            # bare "no state".
            listing = ", ".join(sorted(p.name for p in root.iterdir())) if root.is_dir() else "-"
            return (
                f"\\research {verb}: no campaign state (state.json) at {root}.\n"
                f"Files present: {listing}.\n"
                "This looks like a launch that aborted before the first\n"
                "checkpoint (e.g. dependency install failed).  Fix the deps\n"
                "and rerun \\research start <brief> or \\research resume."
            )
        import json

        state = json.loads(state_path.read_text())
        if verb == "status":
            return _fmt_status(state)
        # report: ask the controller to (re)write report.md, then show it.
        from ..research.campaign import CampaignController
        from ..research.spec import CampaignSpec

        spec_path = root / "spec.json"
        if not spec_path.exists():
            return f"\\research report: no spec.json at {root}"
        spec = CampaignSpec.load(spec_path)
        controller = CampaignController(spec, root)
        path = controller.write_report()
        return f"Report written to {path}\n\n{path.read_text()}"

    resume_note = ""

    # -- resume (M9) ---------------------------------------------------------
    # Continue a checkpointed campaign without retyping the spec path: with
    # no argument it resumes the most recently updated campaign root under
    # ~/.onit/research/; with a directory it resumes that one.  A campaign
    # whose state already says target_met is reported, not relaunched.
    if verb == "resume":
        if pos:
            root = Path(pos[0]).expanduser()
        else:
            root = _latest_campaign_root()
            if root is None:
                return (
                    "\\research resume: no campaign under "
                    f"{Path.home() / '.onit' / 'research'}.\n"
                    "Start one with \\research start <task + goals + constraints>."
                )
        state_path = root / "state.json"
        if not state_path.exists():
            # No checkpoint: a launch that aborted at dependency install
            # wrote the spec but never iterated.  Resume from the spec (a
            # fresh start by the checkpoint's definition -- zero iterations
            # completed), which is exactly what the user wants.
            spec_path = (
                root / "campaign.yaml" if (root / "campaign.yaml").exists() else root / "spec.json"
            )
            if not spec_path.exists():
                return f"\\research resume: no campaign state at {root}"
            pos = [str(spec_path)]
            flags.setdefault("root", str(root))
            resume_note = (
                "\nResuming: no checkpoint (0 iterations completed) -- "
                "starting from the written spec."
            )
        else:
            import json as _rjson

            prev = _rjson.loads(state_path.read_text())
            status = prev.get("status", "?")
            if status == "target_met":
                return (
                    "\\research resume: the campaign already met its target "
                    f"(iteration {prev.get('iteration_counter')}, best "
                    f"{(prev.get('best') or {}).get('score')}).\n"
                    "\\research report shows the write-up."
                )
            # M23: a plan-only campaign (phases without ``iterate``) that
            # already published its plan has nothing to resume -- the
            # iterate phase is not enabled yet.  Surface the plan instead
            # of silently rerunning.
            if status == "planned":
                plan_path = root / "PLAN.md"
                # M32: iterate enabled?  The planned campaign continues from
                # its published plan straight into the iterate loop (the
                # controller skips research/plan on resume).  Only a
                # genuinely plan-only spec still bounces.
                iterate_on = False
                try:
                    import yaml as _yaml

                    _spec_data = (
                        _yaml.safe_load((root / "campaign.yaml").read_text())
                        if (root / "campaign.yaml").exists()
                        else {}
                    )
                    iterate_on = "iterate" in (_spec_data or {}).get("phases", [])
                except Exception:
                    iterate_on = False
                if iterate_on and (root / "RESEARCH.md").exists():
                    # M32: resume means "continue from the last stage" --
                    # the plan is published, so the loop continues into the
                    # iterate phase (the shared run tail below launches it).
                    resume_note = (
                        "\nResuming from the published plan: entering the"
                        " iterate phase (PLAN.md is the binding contract)."
                    )
                else:
                    # M33: a spec written by a pre-M32 brief still says
                    # phases=[research, plan].  Resume means "continue from
                    # the last stage", so upgrade the spec to the full arc
                    # instead of bouncing with "extend the spec's phases".
                    # Plan-only remains available by editing the spec by
                    # hand -- but a resume is an explicit request to go on.
                    spec_yaml = root / "campaign.yaml"
                    if spec_yaml.exists():
                        try:
                            import yaml as _yaml2

                            _data = _yaml2.safe_load(spec_yaml.read_text()) or {}
                            _phases = list(_data.get("phases") or [])
                            if "iterate" not in _phases:
                                _phases.append("iterate")
                                _data["phases"] = _phases
                                spec_yaml.write_text(_yaml2.safe_dump(_data, sort_keys=False))
                        except Exception:
                            _data = None
                        if _data is not None:
                            resume_note = (
                                "\nResuming from the published plan: the spec's"
                                " phases upgraded to [research, plan, iterate]"
                                " -- entering the iterate phase (PLAN.md is the"
                                " binding contract)."
                            )
                            pos = [str(spec_yaml)]
                            flags.setdefault("root", str(root))
                    else:
                        note = (
                            "\\research resume: the campaign is plan-only"
                            " (phases=[research, plan]) and its plan is"
                            " published.\n"
                            f"Plan:   {plan_path if plan_path.exists() else '(missing)'}\n"
                            "The iterate phase is not enabled yet -- extend"
                            " the spec's phases to run experiments."
                        )
                        if plan_path.exists():
                            try:
                                text = plan_path.read_text()
                                head = "\n".join(text.splitlines()[:12])
                                note += "\n\n" + head
                            except Exception:
                                pass
                        return note
            # M21: a concluded campaign has a written recommendation in its
            # journal; resuming it would burn iterations against a decided
            # outcome, so surface the conclusion instead of silently rerunning.
            if status == "concluded":
                rec = ""
                try:
                    for line in (root / "journal.jsonl").read_text().splitlines()[::-1]:
                        entry = _rjson.loads(line)
                        if (
                            entry.get("event") == "budget_decision"
                            and entry.get("action") == "conclude"
                        ):
                            rec = str(entry.get("recommendation", "")).strip()
                            break
                except Exception:
                    rec = ""
                note = f"\\research resume: the campaign concluded at iteration {prev.get('iteration_counter')}.\n"
                if rec:
                    note += f"Recommendation: {rec}\n"
                note += "\\research report shows the write-up."
                return note
            spec_path = (
                root / "campaign.yaml" if (root / "campaign.yaml").exists() else root / "spec.json"
            )
            if not spec_path.exists():
                return f"\\research resume: no spec at {spec_path}"
            # falls through to the shared run tail with this root forced
            pos = [str(spec_path)]
            flags.setdefault("root", str(root))
            if not resume_note:
                resume_note = (
                    f"\nResuming: iteration {prev.get('iteration_counter', 0)}, status {status}."
                )

    # verb == "run"
    if not pos:
        return "\\research run: give a campaign spec path.\n" + USAGE
    spec = pos[0]
    spec_path = Path(spec).expanduser()
    if not spec_path.is_file():
        return f"\\research run: no such spec file: {spec_path}"

    # Resume-awareness: a campaign root that already holds state.json means
    # this run continues a checkpointed campaign, not a fresh one.
    import json as _json

    root_probe = Path(flags.get("root") or str(_default_root(str(spec_path))))
    # M33: the resume branch already wrote its own note -- do not overwrite
    # it with the generic probe note.
    if not resume_note and (root_probe / "state.json").exists():
        try:
            _prev = _json.loads((root_probe / "state.json").read_text())
            resume_note = (
                f"\nResuming: iteration {_prev.get('iteration_counter', 0)}, "
                f"status {_prev.get('status', '?')}."
            )
        except Exception:
            resume_note = "\nResuming from the checkpointed state."
    # M33: keep spec.json in step with the upgraded campaign.yaml -- run()
    # rewrites it from spec.raw on every launch, so a stale phases there
    # would resurrect the plan-only spec on the next resume.
    if spec_path.suffix != ".json":
        try:
            import yaml as _yaml3

            _spec_yaml = _yaml3.safe_load(spec_path.read_text()) or {}
            if isinstance(_spec_yaml.get("phases"), list):
                root_probe.joinpath("spec.json").write_text(_json.dumps(_spec_yaml, sort_keys=True))
        except Exception:
            pass

    root = flags.get("root") or str(_default_root(str(spec_path)))
    import asyncio

    max_wall_s = flags.get("max-wall-s")
    try:
        if max_wall_s is not None:
            guard = float(max_wall_s)
        else:
            guard = DEFAULT_MAX_WALL_S
    except ValueError:
        return f"\\research run: --max-wall-s must be a number, got '{max_wall_s}'"

    # Live progress (Loop E in the text UI): while the controller iterates on
    # its worker thread, each iteration is echoed into the session like an
    # ordinary run event -- the user sees the loop move instead of a silent
    # block.  The sink hops threads because run_campaign runs on a worker
    # thread and the UI owns the loop.
    chat_ui = getattr(agent, "chat_ui", None) if agent is not None else None
    import asyncio

    ui_loop = asyncio.get_running_loop()
    _sink = _make_sink(chat_ui, ui_loop)

    # M32: the proactive heartbeat.  Every HEARTBEAT_S the loop prints the
    # checkpointed status on its own -- the user never has to type
    # ``\research status`` to see where a long-running experiment is.  It
    # reads state.json (written atomically after every step), so the
    # heartbeat cannot corrupt anything and costs nothing on the worker.
    import asyncio as _aio
    import json as _hbjson

    HEARTBEAT_S = 60.0
    state_path = Path(root) / "state.json"

    async def _heartbeat() -> None:
        last_line: str | None = None
        while True:
            await _aio.sleep(HEARTBEAT_S)
            try:
                state = _hbjson.loads(state_path.read_text())
            except Exception:
                continue
            line = _heartbeat_line(state)
            if line is None or line == last_line:
                continue
            last_line = line
            try:
                chat_ui.notice(line, level="info")
            except Exception:
                pass

    hb_task = chat_ui is not None and _aio.create_task(_heartbeat()) or None

    def _run():
        from ..research.deps import ensure_task_deps
        from ..research.spec import CampaignSpec as _CS

        # M9: install the task's missing packages before iterating, so the
        # loop does not burn iterations on ModuleNotFoundError.
        try:
            ensure_task_deps(_CS.load(spec_path).task, root=Path(root), progress=_sink)
        except Exception as exc:
            raise RuntimeError(f"dependency install failed: {exc}") from exc

        from ..research.campaign import run_campaign

        return run_campaign(spec_path, root, max_wall_s=guard, progress=_sink)

    # M13: the guard is a UI courtesy, not the campaign's budget.  A chunk
    # that returns "paused" on the guard is auto-relaunched here, on the
    # worker thread, so one dispatch carries the campaign until a real stop
    # condition fires (target met, budget exhausted, plateau pivot out of
    # moves) instead of handing the user a "run \research run again" note
    # every five minutes.  Each chunk checkpoints state.json, so an
    # interruption anywhere still resumes exactly where it stopped.
    try:
        result = await asyncio.to_thread(_run)
        if max_wall_s is None:
            # M34: any "paused" checkpoint is relaunchable, not just the wall
            # guard's.  A paused left by a regression/constraint-patience
            # stop is a strategy checkpoint: the critic has the feedback in
            # the journal and the next launch tries a fresh lever.  Only
            # relaunch while the state keeps advancing (progress check
            # below); a campaign that pauses at the same iteration twice
            # without progress is done.
            for _chunk in range(MAX_CHUNKS - 1):
                if result.get("status") != "paused":
                    break
                _iter_before = _hbjson.loads(state_path.read_text()).get("iteration_counter", 0)
                result = await asyncio.to_thread(_run)
                try:
                    _iter_after = _hbjson.loads(state_path.read_text()).get("iteration_counter", 0)
                except Exception:
                    _iter_after = _iter_before
                if _iter_after <= _iter_before:
                    break
    finally:
        # M32: the proactive heartbeat stops with the campaign -- it belongs
        # to this run only, and a cancelled or failed run must not leave it
        # spinning against a frozen state.json.
        if hb_task is not None:
            hb_task.cancel()

    import json

    # The guard note only belongs to a run the guard actually cut short —
    # a campaign that met its target or stopped on its own budget was not.
    note = ""
    if max_wall_s is None and result.get("status") == "paused":
        note = (
            f"\n(Paused after {MAX_CHUNKS} guard-chunks "
            f"({guard * MAX_CHUNKS / 3600:.1f} h of continuous progress) "
            "\u2014 the campaign is checkpointed; run \\research run again to resume.)"
        )
    # M34: the finish banner must reflect the *current* checkpoint, not the
    # state at launch.  A campaign that relaunched through several guard
    # chunks (M13/M34) leaves `result` describing the first chunk; the last
    # state.json on disk is what the user needs to see.
    try:
        final_state = _hbjson.loads(state_path.read_text())
        if isinstance(final_state, dict) and final_state.get("spec_id"):
            result = final_state
    except Exception:
        pass
    return (
        "Research campaign finished.\n"
        + _fmt_status(result)
        + note
        + (resume_note if resume_note else "")
        + f"\nArtifacts: {root}"
        + f"\nJournal:   {Path(root) / 'journal.jsonl'}"
    )
