# Self-Improvement Quick Start — the Research Loop (Loop E)

**State the problem and the constraints. Onit does the rest until the target
is met.**

**Date**: December 31, 2026 · **Status**: machinery built and tested (87
research-loop tests, M0–M6). The TTS campaign runs end-to-end. What has *not*
been demonstrated is a campaign that beats a published SOTA system in a human
evaluation — the in-loop score is a proxy (§9).

Implements [`RESEARCH_LOOP_PLAN.md`](RESEARCH_LOOP_PLAN.md) (Loop E).
Companion: [`LEARN_LOOP_QUICKSTART.md`](LEARN_LOOP_QUICKSTART.md) covers
Loops A–D (improving onit's *own harness*; Loop E improves an *external ML
system* — a model, a dataset, a codebase).

---

## 1. The loop in one paragraph

You write a small `campaign.yaml`: a **numeric target** (`utmos >= 4.3`),
**hard constraints** (`params < 10M`, `rtf < 1.0`), and a **budget**. Onit
then runs — scout SOTA → design → build → iterate (propose one change → train
under a budget sandbox → bench on a frozen protocol → record) → finalize —
and never stops until one of these fires:

| Stop condition | Trigger |
|---|---|
| `on_target`    | goal met on the frozen bench (plan §7 invariant 7) |
| `on_plateau`   | no improvement for N consecutive iterations |
| `on_regression`| N consecutive regressions → pause + report |
| budget         | max iterations / wall clock / USD exhausted |
| user interrupt | SIGINT → checkpoint + resume token |

The controller is deterministic orchestration code; the model is consulted
only at decision points (plan §3) — code owns the loop, model owns the
judgment.

## 2. Two-minute smoke test

```bash
python -m onit.cli research run docs/campaign_null.yaml --root /tmp/qs_null --max-wall-s 60
```

The `null` task is a deterministic torch-free fixture (`bench = n/(n+1)`),
so the target `>= 0.9` is met on iteration 9:

```json
{"status": "target_met", "iterations": 9, "best": {"score": 0.9, "iteration": 9}}
```

Kill it any time and re-run the same command: the controller rebuilds from
`state.json` + `journal.jsonl` and resumes without losing an iteration
(plan §6.4).

## 2.5 From inside the text UI

The same loop runs without leaving a chat session — the `\research` command
wraps `onit research run/status/report`:

```
\research run docs/campaign_null.yaml --root /tmp/qs_tui --max-wall-s 60
\research status /tmp/qs_tui
\research report /tmp/qs_tui
```

`\research run` returns a summary (status, iterations, best, spend), writes
`report.md` at the end, and prints where the journal lives. Notes:

- **Default root**: omit `--root` and the campaign lives at
  `~/.onit/research/<campaign-id>/` — the same rule as the CLI, so a campaign
  started in chat resumes from the CLI and the other way round.
- **UI guard**: without an explicit `--max-wall-s`, the UI applies a 300 s
  guard so a forgotten session doesn't quietly own the machine. That's a
  courtesy, not a budget — the run is checkpointed (`paused`), and re-running
  the same `\research run` resumes from `state.json`. Pass `--max-wall-s` (or
  run it from the CLI) for a long unattended campaign.
- **`\research status [DIR]`** shows status, phase, iteration count, best
  score and spend; **`\research report [DIR]`** rewrites and displays
  `report.md`. Both accept `--root DIR` in place of the positional path.

### 2.5.1 Research-loop mode: state the goal, onit does the rest

You don't have to write a campaign.yaml yourself. Turn on research-loop mode
and speak the problem:

```
\research mode on train a TTS model with MOS >= 4.3, params < 10M, RTF < 1.0
```

While the mode is on:

- **the prompt shows it**: the input line reads
  `⟳research·train a TTS model with MOS >= 4.3… ✎ ` — the mode marker plus
  the goal, so the next line is never typed into the wrong kind of session.
- **every message is a research brief**: what you type is sent to the model
  prefixed with a research-loop preamble (restate the goal, write the
  campaign spec, run the loop, iterate, stop on target/plateau/regression/
  budget, and report where the artifacts are). State the problem and
  constraints in plain prose; the model writes the spec and drives the loop
  until the target beats the SOTA or a stop condition fires.
- **`\research mode off`** ends it; the prompt returns to the plain one.

Mode is session state, not a campaign run — it ends with the session. A
campaign the model started in mode is checkpointed under
`~/.onit/research/<campaign-id>/` and resumable with `\research run` or from
the CLI, with or without the mode on.

## 3. The minimal campaign spec

Every field the plan §4 makes load-bearing; validation refuses to start
without a numeric target, a parsable goal, and at least one hard constraint.

```yaml
id: tts-edge-v1
task: tts
target:
  metric: utmos          # primary metric, must be numeric
  goal: ">= 4.3"         # e.g. beat published SOTA in the size class
constraints:
  params: "< 10M"
  rtf: "< 1.0"           # real-time factor on edge CPU
  hardware: "edge (RPi4-class CPU or better)"
budget:
  max_iterations: 40
  wall_clock: 14d
  max_usd: 200
stop:
  on_target: true
  on_plateau: { window: 5 }
  on_regression: { patience: 3 }
sota:                    # citation-gated: every number carries a source URL
  - name: Matcha-TTS
    params: 32.1
    rtf: 0.0199
    score: null          # unverifiable → marked verified:false,
    metric: MOS          #   excluded from headroom — never silently trusted
    source: https://arxiv.org/abs/2309.03199
```

Run it:

```bash
python -m onit.cli research run campaigns/sota_tts.yaml
```

Multi-metric targets: `goal` may reference several benchmark scores; every
metric named must be in the frozen protocol, and the critic must propose
changes that do not regress any row (Pareto improvement, plan §4.1).

## 4. What happens on each run (plan §5)

| Phase | What onit does | Gate |
|---|---|---|
| 0 — Scout | SOTA survey → scored, cited table (`sota.md`); states the headroom. Frozen; `--rescout` to refresh | every number cited; unverified excluded from headroom |
| 0.5 — Baseline | if `base:` is set, the base model is scored **on your ruler** — never reuse the paper's numbers | base must satisfy constraints before iterating |
| 1 — Design | `design.md`: dataset plan, architecture + param math, recipe, bench protocol, demo sketch. Critic-reviewed once | every claim traces to the SOTA table or a citation |
| 2 — Build | `dataset.py`: download, license audit, preprocessing; train/dev/holdout split frozen **before** training; `src/` is a git repo | holdout is physically unreachable from the loop |
| 3 — Iterate | critic proposes **one** change → implement as a diff → train under `sandbox.py` → score via `bench.py` → record to ledger | hard-constraint violation kills the iteration and re-raises |
| 4 — Finalize | holdout evaluated **once**; constraint audit; demo build + smoke test; `report.md` | a demo that fails its smoke test is never shipped |

## 5. Start from your own model (plan §4.1)

Add a `base:` block and Phases 1–2 shrink from creation to verification:

```yaml
base:
  repo: https://github.com/me/my-tts      # code + training recipe
  weights: models/base.pt                 # must satisfy constraints as-is
  baseline_scores: bench/my_model_scores.yaml
```

Rules: the base is scored first on the campaign's own frozen protocol
(Phase 0.5); its constraint compliance (params, RTF on target hardware) is
verified before iteration starts; "beats SOTA on all benchmarks" means every
metric row in the SOTA table, each with its measured baseline; the base is
immutable — each iteration trains from a copy.

## 6. Inspect a run

```bash
python -m onit.cli research status ~/.onit/research/<id>
python -m onit.cli research report ~/.onit/research/<id>   # writes report.md
```

Artifacts (plan §6.4) in `~/.onit/research/<id>/`:

```
state.json      current state (atomic writes)
journal.jsonl   append-only: every iteration, proposal, kill, score
ledger.csv      every score + protocol checksum + params + rtf
protocol.txt    frozen bench text; editing it → ProtocolFrozenViolation
report.md       written on stop (or on demand)
demo/           best checkpoint packaged as a runnable demo app
```

## 7. What the controller enforces no matter what the model says (plan §7)

1. One variable per iteration — that is what makes attribution possible.
2. Holdout is touched exactly once, in Phase 4.
3. Every scored number comes from `bench.py`, never from the model's claims.
4. Budget is a hard ceiling; over-budget runs are killed and journaled.
5. Constraints can only be tightened by the user, never by the agent.
6. The ledger is append-only; results are superseded, never deleted.
7. Stop conditions are the only exits: target, plateau, budget, or user
   interrupt.

The critic is forbidden from proposing metric relaxations or constraint
changes — the spec validator rejects such hypotheses (plan §6.2), so the
primary metric cannot be gamed by "optimizing the judge".

## 8. Registered tasks and the CLI

```bash
python -m onit.cli research --help     # run / status / report
```

Out of the box: `null` (the <60 s smoke fixture, §2) and `tts-tiny` (a real
torch GRU acoustic predictor with a frozen bench protocol). Custom tasks
subclass the task interface in `onit/research/tasks.py` and register in the
task registry; unknown task names are a hard error at start, not
mid-campaign.

## 9. The proxy caveat (read before quoting any result)

The in-loop metric (e.g. UTMOS) is an **objective proxy**. No human listening
test runs inside the loop. `report.md` and the ledger both carry this caveat;
if you plan to claim a SOTA-beating result, run the human evaluation outside
the loop, after Phase 4, and cite the frozen protocol. This is plan §6.5's
human-oversight boundary: the loop runs unattended, the claim does not.

## 10. One-sentence version

Write `campaign.yaml` with a numeric goal and hard constraints, run
`python -m onit.cli research run <spec>.yaml`, and onit loops
scout → design → build → iterate → finalize until the target is met, a stop
condition fires, or the budget is exhausted — with every score measured on a
frozen ruler, every change journaled, and the proxy caveat attached.
