# The Research Loop (Loop E) — OnIt as an Autonomous ML Research Campaign

Status: **plan, M0–M6 implemented and tested; current focus of the project**
(Loop E). Companion to [../self-improvement/SELF_IMPROVEMENT_PLAN.md](../self-improvement/SELF_IMPROVEMENT_PLAN.md),
which covers Loops A–D (**self-improvement**: improving the *harness* itself —
the "dream" consolidation pass, self tool coding — a built-but-immature track
that is not the current focus). Loop E improves a **target task**
— onit designs, trains, benchmarks and iterates on an ML system until a
user-supplied target is met.

**Terminology, used consistently across the docs in this folder:**

| Term | Means | Status |
|---|---|---|
| **Research loop** (Loop E) | onit improving an external target (model, dataset, codebase) against a numeric target | current focus; M0–M6 built and tested; quick start: [`RESEARCH_LOOP_QUICKSTART.md`](RESEARCH_LOOP_QUICKSTART.md) |
| **Self-improvement** (Loops A–D) | onit improving its own harness (memory, reflection, skills; the `dream` pass; self tool coding) | built but immature — A/B unrun, not the current focus; quick start: [`../self-improvement/SELF_IMPROVEMENT_QUICKSTART.md`](../self-improvement/SELF_IMPROVEMENT_QUICKSTART.md) |

## 1. Problem statement

Given a target model class (e.g. "a TTS model") and hard constraints (e.g. must
run on edge devices, <10M parameters, RTF < 1.0), onit must:

- survey the SOTA in that space and identify the headroom;
- design the dataset and its preprocessing;
- choose and implement the model architecture;
- run training, with checkpointing and early stopping;
- define and run the benchmarking protocol and scoring;
- build a demo app;
- **loop**: read the score, hypothesize, change one thing, re-run — and never
  stop until the target is met or the stop conditions in §7 fire.

This is not the same problem as Loops A–D. Those loops mutate onit's own
prompts, playbooks and skills, scored by A/B harness benchmarks. Loop E mutates
an *external artifact* (a codebase, a dataset, a trained model), scored by a
task benchmark. The machinery differs; the philosophy (ruler first, one
variable per iteration, evidence over opinion) is inherited.

## 2. Why a plan, not a direct build

The AI Scientist / Autoresearch literature (Sakana AI; Karpathy) converges on
one lesson: autonomous ML research works when the **search space is narrow, the
metric is numeric and ungamable, and every experiment has a fixed budget**.
Unbounded "figure out what it takes to beat SOTA" agents fail by drifting,
regression-hiding, and metric-gaming. The design below therefore pins four
things before any LLM reasoning happens: the target spec, the benchmark
harness, the budget, and the loop invariant (§7).

## 3. Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  Campaign Controller  (onit/research/campaign.py)                │
│  - campaign.yaml spec → phases → budget → stop conditions        │
│  - persistent state: onit/research/state.json (crash-safe)       │
└───────┬──────────────────────────────────────────────────────────┘
        │ spawns / orchestrates
        ▼
┌────────────────────┐  ┌─────────────────────┐  ┌─────────────────┐
│ SOTA Scout         │  │ Design Agent        │  │ Experiment      │
│ (paper/code search,│  │ (dataset, arch,     │  │ Runner          │
│  headroom calc)    │  │  training recipe)   │  │ (sandboxed run, │
└────────────────────┘  └─────────────────────┘  │  budget meter)  │
                                                 └─────────────────┘
        ┌────────────────────┐  ┌─────────────────────┐  ┌─────────────────┐
        │ Scorer             │  │ Analyst / Critic    │  │ Demo Builder    │
        │ (protocol exec,    │  │ (reads results,     │  │ (gradio/fastapi │
        │  SOTA table,       │  │  proposes ONE next  │  │  app, packaged) │
        │  anti-gaming)      │  │  change)            │  │                 │
        └────────────────────┘  └─────────────────────┘  └─────────────────┘
```

All of these are onit **subagents** (`docs/SUBAGENTS.md`): short-lived, nested
runs with their own context, spawned by the controller. The controller itself is
a long-lived loop process, not an LLM conversation — it is deterministic
orchestration code, with the LLM called only at decision points. This is the
same philosophy as `onit/learn/actuator.py` and `runner.py`: code owns the
loop, model owns the judgment.

### 3.1 Directory layout

```
onit/research/
    __init__.py        # campaign() entry point, wired into CLI: onit research run
    campaign.py        # controller: load spec, run phases, enforce budget/stop
    spec.py            # campaign.yaml schema + validation (target, constraints, budget)
    sota.py            # SOTA scout: search, extract SOTA table, compute headroom
    design.py          # design agent: dataset plan, arch, recipe → design.md + code stubs
    dataset.py         # dataset build + preprocessing, versioned, checksummed
    train.py           # training runner: wraps user training script, budget meter
    bench.py           # benchmark protocol execution + scoring
    critic.py          # analyst: read results → one ranked hypothesis per iteration
    demo.py            # demo app builder + smoke test
    state.py           # campaign state: iterations, results, budget, artifacts
    sandbox.py         # resource limits: cgroups/CPU/time/disk caps per experiment
```

Artifacts live under a campaign root (default `~/.onit/research/<campaign-id>/`):

```
state.json          # controller state, crash-safe, append-only journal
sota.md             # SOTA survey + scored table + headroom statement
design.md           # current design; every change is a diff on this file
dataset/            # built dataset + MANIFEST.json (sources, checksums, splits)
src/                # the model code (git-initialized per campaign)
runs/<iter>/        # per-iteration: config, logs, checkpoints, metrics.json
bench/              # benchmark definitions and frozen SOTA references
demo/               # demo app
ledger.csv          # every experiment: config-hash, metric, cost, duration
```

## 4. The campaign spec (`campaign.yaml`)

The user pins the target; onit never relaxes it silently.

```yaml
id: tts-edge-v1
task: text-to-speech
target:
  metric: utmos            # primary metric, must be numeric
  goal: ">= 4.3"           # e.g. beat published SOTA in class
  sota_reference: bench/sota_tts.yaml   # frozen citations
constraints:
  params: "< 10M"
  rtf: "< 1.0"             # real-time factor on edge CPU
  hardware: "raspberry-pi-5"
  license: "data must be CC-BY or public domain"
budget:
  max_iterations: 60
  max_gpu_hours: 200
  max_usd: 500             # optional cloud cost meter
  wall_clock: 14d
stop:
  on_target: true          # stop when target met
  on_plateau: {patience: 8, window: 5}   # no improvement in 5 iters → stop
  on_regression: {patience: 3}           # 3 consecutive regressions → pause + report
demo: {framework: gradio, port: 7860}
```

Validation (`spec.py`) rejects specs without a numeric `target.metric`, a
`goal`, and at least one hard constraint — those three make the loop
well-posed.

### 4.1 Warm start — improving an existing model instead of designing one

`campaign.yaml` accepts an optional `base:` block. When present, Phases 1–2
(design, dataset build) shrink to *verification* rather than creation:

```yaml
base:
  repo: https://github.com/me/my-tts        # code + training recipe
  weights: runs/ckpt-42.pt                  # optional starting checkpoint
  arch: vits-8m                             # must satisfy constraints as-is
  baseline_scores: bench/my_model_scores.yaml   # your model measured on the SAME protocol
```

Rules that make "start from my model, beat SOTA on all benchmarks" work:

1. **Score the base model first, on your own ruler** (Phase 0.5). Published
   scores from the original paper are never reused — hardware, splits and
   metric versions differ. The baseline in the ledger is always a number
   measured by `bench.py` under this campaign's frozen protocol.
2. **Verify the base satisfies the hard constraints before iteration starts**
   (params, RTF on the target hardware). If it doesn't, the campaign reports
   the gap immediately instead of iterating for weeks on an infeasible base.
3. **"Beats SOTA on all benchmarks" means all metrics in the SOTA table**,
   each with its own measured baseline. The loop stops when *every* metric
   row clears its goal; the controller treats metrics as a vector, and the
   critic must propose changes that do not regress any row (a
   Pareto-improvement requirement, or an explicit trade-off declaration the
   user pre-approved in `stop:`).
4. **One variable per iteration still applies** — fine-tuning the base with
   small deltas (data mix, LR schedule, distillation, quantization-aware
   training) is the natural iteration granularity and fits the ledger model
   perfectly. Warm starts typically converge faster than cold campaigns.
5. **The base is immutable.** Each iteration trains from a copy; the original
   checkpoint and its measured baseline are frozen artifacts for the final
   comparison and the `report.md`.

## 5. Phases

### Phase 0 — Scout (SOTA survey)
`sota.py` uses onit's existing search/fetch tools to: enumerate SOTA models for
the task class; extract their reported metrics, parameter counts, hardware, and
licenses into `bench/sota_<task>.yaml`; state the **headroom** ("SOTA in class
X is 4.35 UTMOS at 8M params; our target 4.3 is 0.05 below SOTA, achievable
under constraints Y"). Output is a scored table, not prose. The scout must cite
every number; unverifiable numbers are marked unverified and excluded from the
headroom calculation. `sota.md` is frozen after review — iterations reference
it but the campaign does not re-scout every loop (too expensive, too drift-prone);
a `--rescout` flag exists for explicit refresh.

### Phase 1 — Design
The design subagent produces `design.md`: dataset plan (sources, size, license
audit, preprocessing), architecture choice with parameter budget math, training
recipe (optimizer, schedule, augmentation), benchmark protocol (metrics beyond
the primary: RTF on the target hardware, intelligibility, robustness), and the
demo sketch. **Rule: every claim in design.md must trace to either the SOTA
table or a citation.** The design is reviewed once by a critic subagent before
any code is written (cheap rejection of incoherent plans).

### Phase 2 — Build (dataset + code)
`dataset.py` executes the dataset plan: download, verify licenses and checksums,
preprocess, split (train/dev/holdout frozen **before** any training), write
`MANIFEST.json`. The holdout is write-once: the experiment code physically
cannot reach it (same enforcement idea as `onit/learn/eval.py`
`assert_outside_agent_surface`). `src/` is initialized as a git repo so every
architecture/recipe change is a diff.

### Phase 3 — Iterate (the loop)
Each iteration is exactly:

1. **Critic** reads `ledger.csv` + latest `runs/<i>/metrics.json` and proposes
   **one** change (architecture tweak, data augmentation, LR schedule, loss
   term…), ranked by expected gain vs cost. One variable per iteration —
   this is what makes attribution possible.
2. **Implement**: controller applies the change as a diff on `src/` +
   `design.md`; config is written to `runs/<i>/config.yaml`.
3. **Train** under `sandbox.py` budget meter (GPU-hours, wall clock).
4. **Score** on dev split via `bench.py`; primary metric + constraint checks
   (params, RTF on target hardware — measured, not estimated).
5. **Record** to `ledger.csv`; update `state.json`; emit checkpoint.

Loop until stop conditions fire.

### Phase 4 — Finalize
- Holdout evaluation, once, at the end (never during iteration — that's the
  anti-overfitting invariant).
- Constraint audit on the final model (params, RTF, license provenance of all
  training data).
- Demo build (`demo.py`): gradio/fastapi app + smoke test, so the result is
  *showable*, not just a checkpoint.
- Report: `report.md` — final score vs SOTA table, ledger summary, every design
  decision with its evidence, remaining headroom.

## 6. The components

### 6.1 Benchmarking and scoring (`bench.py`, `scorers/`)
The ruler is sacred (the core lesson of `../self-improvement/SELF_IMPROVEMENT_PLAN.md` §3). Rules:
- Primary metric must be computable by deterministic code or a frozen model
  (e.g. UTMOS checkpoint), never "ask an LLM to judge quality" for the primary.
- Every metric definition, model checkpoint, and comparison baseline is
  checksummed in `bench/`; changes require a new campaign version.
- SOTA comparisons cite `sota_<task>.yaml` with paper + date; numbers reported
  under different hardware/protocols are normalized or excluded, never mixed.

### 6.2 The critic (`critic.py`)
The critic is the engine of self-improvement. It sees the full ledger (which
changes helped, which plateaued, what the cost was) and must output a ranked
hypothesis in a fixed schema: `{change, rationale, expected_gain, cost,
risk_of_regression, how_to_measure}`. It is explicitly forbidden from proposing
to relax constraints or redefine the metric — the spec validator rejects such
hypotheses. This is the structural answer to metric-gaming.

### 6.3 Sandbox (`sandbox.py`)
Every training run gets a budget envelope: max GPU-hours, wall clock, disk.
The controller kills over-budget runs and records a `budget_exceeded` outcome
in the ledger (which is itself information the critic uses). Reuse the
container/isolation machinery already in onit (`docs/ISOLATION.md`) where a
container runtime exists.

### 6.4 Persistence and crash-safety (`state.py`)
`state.json` is append-journaled; every phase transition and every iteration
result is a journalled event. A killed controller resumes from the last
journal entry — same resume philosophy as `benchmarks/run.py`. Long campaigns
must survive: out-of-cloud-credit, machine reboot, OOM kills.

### 6.5 Human oversight
The loop never stops on its own until target or stop conditions — but it
reports. Optional `notify:` in the spec (webhook/email) sends: plateau
warnings, budget milestones (50%, 80%), regression streaks, and final report.
`--dry-run` mode runs one full iteration without training to validate the
plumbing before burning GPU-hours.

## 7. Loop invariants (what the controller enforces, no matter what the model says)

1. One variable per iteration.
2. Holdout is touched exactly once, in Phase 4.
3. Every scored number comes from `bench.py`, never from the model's claims.
4. Budget is a hard ceiling; over-budget runs are killed and journaled.
5. Constraints can only be tightened by the user, never by the agent.
6. The ledger is append-only; results are never deleted, only superseded.
7. Stop conditions are the only exits: target met, plateau, budget exhausted,
   or user interrupt (SIGINT → checkpoint + resume token).

## 8. Milestones

| M | Deliverable | Test that proves it |
|---|-------------|---------------------|
| M0 ✅ | `spec.py` + `state.py` + `campaign.py` skeleton with a `null` task (train = hash artifact, bench = seed-derived score), `onit research run/status` CLI | `onit/test/test_research_loop.py` (37 tests): end-to-end fake campaign runs to completion in <60s, resumable after kill, budget ceilings kill + journal, plateau and regression stop, critic schema rejects metric-relaxation |
| M1 | SOTA scout + scored table for one task (TTS) | `sota_tts.yaml` passes citation-check test (every number has a source) |
| M2 | Design agent + critic schema | critic output validates against schema; rejects metric-relaxation attempts (adversarial test) |
| M3 | Dataset + train runner with sandbox | fake-model budget exceed → killed + journaled |
| M4 | bench.py + ledger + plateau stop | seeded ledger with 5-iteration plateau → loop stops, report written |
| M5 | Demo builder + report | demo boots and answers a smoke request |
| M6 | Full TTS campaign | final model meets constraints on target hardware; report compares vs frozen SOTA table — **machinery verified** (a live 1-iteration slice of `tts-tiny` trains and scores, 2026-12-31); the full 40-iteration / 14-day campaign to target has **not** been run yet |

**Status (2026-12-31): M0–M6 machinery implemented and tested; the loop is
also drivable from the text UI. Not yet done: a full M6 TTS campaign run to
target (40 iterations, 14-day budget) and a human-evaluation demo that beats
published SOTA.** — `onit/research/`
now carries `sota.py` (M1), `critic.py` (M2), `sandbox.py` (M3), `bench.py`
(M4), `demo.py` (M5), `tasks.py` (M6, with the `tts-tiny` real-torch task);
`campaigns/sota_tts.yaml` is the M1/M6 TTS campaign spec, with every number
sourced and unverified figures marked `verified: false`.  Tests:
`onit/test/test_research_loop_m1_m6.py` (50 tests) + the M0 suite
(37 tests) = 87 passing; the only failing test in the harness
(`test_git_credential_store`) fails identically on a clean tree.

What M1–M6 changed in behavior:

- The controller resolves `spec.task` through a task registry (`tasks.py`);
  `null` stays the M0 fixture, `tts-tiny` is a real torch GRU acoustic
  predictor with a frozen bench protocol, deterministic training, and
  params/RTF recorded with every score.
- Every iteration: the critic proposes exactly one variable (schema
  validated; metric-relaxing proposals rejected per invariant 5 and
  journaled as `hypothesis_rejected`), the experiment runs inside the
  sandbox envelope when the spec declares one (kills are journaled as
  `sandbox_killed` and the loop continues), the score enters
  `ledger.csv` with the frozen protocol checksum, and hard-constraint
  violations (`params`/`rtf`) fail the iteration loudly — never silently
  published.
- `run_campaign` persists the resolved spec as `spec.json` and writes
  `report.md` (state, ledger summary, proxy-metric caveat) after the run;
  the CLI gained `onit research report <root>`.
- **Text UI integration (two commits):** `\research run|status|report` runs
  the same `run_campaign`/`write_report` entry points from inside a chat
  session (worker thread, default root `~/.onit/research/<id>/`, resumable
  from the CLI); `\research mode on <goal prose>` puts the prompt into
  research-loop mode — the prompt line shows the mode and goal
  (`⟳research·… ✎`), and whatever the user types is wrapped in a research
  brief so the model writes the spec, starts the loop, and reports which
  stop condition fired. Tests: `test_ui_research_cmd.py` (16) +
  `test_ui_research_mode.py` (10); UI guard default 300 s is a courtesy
  checkpoint, not a budget.
- The demo builder packages the best checkpoint as `demo/app.py` and runs
  its own smoke test; a demo that fails its smoke test is not shipped.

M0 is deliberately a fake task: it proves the controller, budget, resume and
stop machinery before any real ML is attempted — the same order the harness
itself was built in (ruler first, then loop).

## 9. Explicit non-goals

- Not a general "AI scientist" for open-ended science. Loop E is for tasks with
  a numeric target, hard constraints, and a computable benchmark.
- Not multi-model ensembling as a shortcut around constraints (constraints are
  audited post-hoc, ensembles show up in the params/RTF audit).
- Not automatic publication of anything; the report is the deliverable.

## 10. Risks

| Risk | Mitigation |
|------|------------|
| Metric gaming (agent optimizes the judge, not the task) | frozen scorer checkpoints; critic forbidden from metric changes; §7 invariants |
| Silent drift into infeasible designs | Phase-1 design review + headroom statement; budget ceilings kill zombie runs |
| Overfitting to dev | frozen holdout, touched once |
| Long-run flakiness | journal + resume (M0 test), `--dry-run` |
| Cost runaway | hard USD/GPU-hour ceilings, plateau stop, notify |
