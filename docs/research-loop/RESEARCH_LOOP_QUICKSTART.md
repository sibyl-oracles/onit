# Research Loop Quick Start (Loop E) — improving a target task or model

**Open the text UI, state the problem and the constraints. Onit does the rest
until the target beats the SOTA.**

**Date**: December 31, 2026 · **Status**: machinery built and tested (87
research-loop tests, M0–M6), and the loop is drivable from inside the text
UI — mode on, prose in, loop runs. Not yet demonstrated: a full M6 TTS
campaign run to target, or a campaign that beats a published SOTA in a
human evaluation (the in-loop score is a proxy, §6). **This is the current
focus of the project.**

> **Not to be confused with self-improvement.** The research loop improves an
> *external* target — a model, a dataset, a codebase — against a numeric
> target. Onit's **self-improvement** (improving onit's *own harness*: the
> "dream" consolidation pass, self tool coding, Loops A–D) is a separate,
> immature track — see
> [`../self-improvement/SELF_IMPROVEMENT_QUICKSTART.md`](../self-improvement/SELF_IMPROVEMENT_QUICKSTART.md).

Implements [`RESEARCH_LOOP_PLAN.md`](RESEARCH_LOOP_PLAN.md) (Loop E).
Companion: [`../self-improvement/SELF_IMPROVEMENT_QUICKSTART.md`](../self-improvement/SELF_IMPROVEMENT_QUICKSTART.md) covers
Loops A–D (improving onit's *own harness*; Loop E improves an *external ML
system* — a model, a dataset, a codebase).

---

## 1. The whole thing in the text UI (the recommended path)

Start onit's text UI, then:

**Step 1 — turn on research-loop mode and state the problem in one line:**

```
\research mode on train a TTS model with MOS >= 4.3, params < 10M, RTF < 1.0
```

**Step 2 — the prompt confirms the mode and carries the goal:**

```
⟳research·train a TTS model with MOS >= 4.3… ✎
```

**Step 3 — that's it: the loop starts itself.** A brief with a parsable goal
and constraints (`metric >= value, params < NM, RTF < 1.0, WER < 3%`) is
translated into a `campaign.yaml` on mode-on and the campaign is launched
immediately on a worker task — no shepherding, no "now say start". The
campaign root is the usual `~/.onit/research/<campaign-id>/` (the id is a
slug of the brief's first words), and progress streams into the chat as the
loop iterates:

```
Research-loop mode ON -- campaign auto-launched.
Goal:   train a TTS model with UTMOSv2 >= 4.3, params < 1M, RTF < 1.0, WER less than 3%, use LJSpeech
Spec:   /home/you/.onit/research/train-a-tts-model/campaign.yaml
Task:   tts-ljspeech  target utmos >= 4.3

ℹ  research: deps installing: torch
ℹ  research: deps installed: torch
ℹ  research: iteration 1 started (iter-1)
ℹ  research: iteration 1 score=4.21 not better than best 4.25 [0.31 gpu-h, 41m]
```

**Dependencies install themselves (M9).**  Before the loop starts, onit
checks the task's package manifest (`onit/research/deps.py`) and pip-installs
what is missing — `numpy`/`torch`/`torchaudio` for `tts-ljspeech`, from the
CPU wheel index on Linux.  Required packages failing to install abort the
launch with the spec already written (rerunning resumes).  The real scorers
(`utmosv2`, `jiwer`) are attempted but **optional**: when they cannot be
installed the bench scores a journaled proxy instead — never presented as a
real UTMOS/WER — and the mode-on reply names which metrics are proxies.  What
was installed is journaled to `deps.json` in the campaign root.

Two control verbs while it runs:

```
\research status            checkpointed state, best, spend (safe mid-run)
\research stop              cancel the loop (state is checkpointed; \research resume continues it)
\research resume            continue a checkpointed or interrupted campaign
\research mode off          back to plain chat -- also cancels a running loop
```

A brief **without** a parsable `metric op value` keeps the old chat-driven
behavior — mode-on says `Auto-launch skipped: <why>` and each message you
type is routed to the model as a research brief instead.

**Step 4 — talk. Onit does the rest.** While mode is on, each message is
routed to the model as a research brief: it restates the goal for
confirmation, adjusts the campaign, and iterates — propose one change →
train under the budget sandbox → score on the frozen bench → record —
until the target beats the SOTA or a stop condition fires. It tells you
which stop fired and where the artifacts are.

Every loop event — iteration start, score (with new-best flag, spend and
elapsed time), sandbox kills and constraint violations, and the final stop
condition — prints to the chat as it happens; the run is never silent
between start and finish.

**Step 5 — check on it (works while mode is on):**

```
\research status            current phase, iteration, best score, spend
\research report            rewrites + shows report.md
\research mode off          back to plain chat
```

That's it. The model owns the judgment; the controller code owns the loop
invariants (§5), so "onit does the rest" does not mean "onit is free to
loosen its own constraints."

---

### 1.1 Prefer explicit control? `\research run` takes a spec file

If you already have a `campaign.yaml` (§3), skip mode entirely:

```
\research run campaigns/sota_tts.yaml --max-wall-s 300
\research status
\research report
```

Same loop, same default root (`~/.onit/research/<campaign-id>/`) — a
campaign started in chat resumes from the CLI and the other way round.

**You see progress live, not just at the end.** The controller streams an
event to the chat at every phase of the loop — same print path ordinary
run events use — so a running campaign is never silent:

```
ℹ  research: iteration 1 started (iter-1)
ℹ  research: iteration 1 score=0.5000 new best 0.5000 [0.00 gpu-h, 2s]
ℹ  research: iteration 2 score=0.6667 new best 0.6667 [0.05 gpu-h, 12s]
ℹ  research: loop stopped -- target_met (bench=0.9231 >= 0.9)
```

An iteration that fails instead of scoring shows why:

```
ℹ  research: iteration 3 sandbox_killed (exceeded 1.0 gpu-h)
ℹ  research: iteration 4 constraint_violation (violates params < 10M)
```

The end-of-run summary still prints after. The sink is fire-and-forget: if
the UI ever fails to print, the campaign itself keeps running.

Without an explicit `--max-wall-s`, the UI applies a 300 s guard so a
forgotten session can't quietly own the machine: the run checkpoints as
`paused` and re-running the same command resumes it. The guard is a
courtesy, not a budget; for a long unattended campaign pass a real
`--max-wall-s` or run from the CLI.

---

## 2. The same thing from the CLI (no UI needed)

```bash
# smoke: deterministic null fixture, target met in 9 iterations, <60 s
python -m onit.cli research run docs/research-loop/campaign_null.yaml --root /tmp/qs_null --max-wall-s 60
# real spec
python -m onit.cli research run campaigns/sota_tts.yaml
python -m onit.cli research status ~/.onit/research/<id>
python -m onit.cli research report ~/.onit/research/<id>
```

Kill any run and re-run the same command: the controller rebuilds from
`state.json` + `journal.jsonl` and resumes without losing an iteration.

### 2.1 Interrupted or incomplete campaigns: `resume`, not `restart`

Campaign state is checkpointed atomically after **every** step
(`state.json` + `journal.jsonl` in the campaign root, plus `deps.json`
for what was installed).  A crash, a killed process, `\research stop`,
mode-off, or the 300 s UI guard all leave a consistent checkpoint.

```
\research resume            # most recently updated campaign under ~/.onit/research/
\research resume <DIR>      # a specific campaign root
```

`resume` needs no spec path: it reads the checkpointed spec and state,
says what it is continuing (`Resuming: iteration 7, status paused`),
keeps the installed dependencies (`deps.json`, idempotent — present
packages are never reinstalled), and reruns the same budget/stop rules.
A campaign whose state already says `target_met` is reported, not
relaunched.  Re-running `\research run <spec> --root <dir>` (or the
same `\research mode on` brief) resumes too; the reply states it.

---

## 3. What "the problem and constraints" look like

Whether you say it in prose (§1) or write it as YAML, it's the same three
parts — a **numeric target**, **hard constraints**, and a **budget**:

```yaml
id: tts-edge-v1
task: tts
target:
  metric: utmos
  goal: ">= 4.3"          # beat published SOTA in the size class
constraints:
  params: "< 10M"
  rtf: "< 1.0"            # real-time factor on edge CPU
budget:
  max_iterations: 40
  wall_clock: 14d
sota:                     # citation-gated: every number carries a source URL
  - name: Matcha-TTS
    params: 32.1
    rtf: 0.0199
    score: null           # unverifiable → excluded from headroom
    metric: MOS
    source: https://arxiv.org/abs/2309.03199
```

In prose mode the model writes this file for you; you can read it back at
`~/.onit/research/<campaign-id>/spec.json`. Improving an **existing** model
instead of designing one? Add a `base:` block (repo, weights, baseline
scores) — the base is scored on your ruler first and each iteration trains
from a copy.

---

## 4. What happens on each run

| Phase | What onit does | Gate |
|---|---|---|
| 0 — Scout | cited SOTA table; states the headroom | every number cited |
| 0.5 — Baseline | base model scored on your ruler | base satisfies constraints |
| 1 — Design | dataset plan, architecture, bench protocol; critic-reviewed | claims trace to citations |
| 2 — Build | dataset + splits frozen before training | holdout unreachable from the loop |
| 3 — Iterate | one change → train → score → ledger | constraint violation kills the iteration |
| 4 — Finalize | holdout once, constraint audit, demo + smoke test, `report.md` | failing demo never ships |

Stop conditions — the only exits: **target met, plateau, regression,
budget exhausted, or user interrupt** (checkpoint + resume).

---

## 5. What the controller enforces no matter what the model says

1. One variable per iteration (that is what makes attribution possible).
2. Holdout is touched exactly once, in Phase 4.
3. Every scored number comes from `bench.py`, never from the model's claims.
4. Budget is a hard ceiling; over-budget runs are killed and journaled.
5. Constraints can only be tightened by the user, never by the agent.
6. The ledger is append-only; results are superseded, never deleted.
7. Stop conditions are the only exits.

## 6. The proxy caveat (read before quoting any result)

The in-loop metric (e.g. UTMOS) is an **objective proxy** — no human
listening test runs inside the loop. Claiming a SOTA-beating result means
running the human evaluation **after** Phase 4, outside the loop, on the
frozen protocol. The loop runs unattended; the claim does not.
