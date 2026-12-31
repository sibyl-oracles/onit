# Loop E Quick Start: Automated Self-Improvement on a Target Model

**How to point onit at a target (a task, a model class, or an existing
model) and let it loop until the target is met.**

**Date**: December 31, 2026 · **Status**: the machinery is built and tested
(87 research-loop tests). The TTS campaign runs end-to-end. What has *not*
been demonstrated is a campaign that actually beats a published SOTA system
in a human evaluation — the in-loop score is a proxy (see §8).

Companions: [`RESEARCH_LOOP_PLAN.md`](RESEARCH_LOOP_PLAN.md) (design),
[`SELF_IMPROVEMENT.md`](SELF_IMPROVEMENT.md) (Loops A–D, which improve the
harness itself — Loop E improves an *external* ML system).

---

## 1. What Loop E is (and is not)

Loop E is an **opt-in autonomous research campaign controller**. You write a
small YAML spec that states a numeric target and hard constraints; onit then
runs a loop — scout SOTA → propose one change → train → bench → journal →
repeat — and never stops until one of these happens:

| Stop condition   | What triggers it                          |
|------------------|-------------------------------------------|
| `on_target`      | the goal (e.g. `>= 4.3`) is met           |
| `on_plateau`     | no gain for N consecutive iterations      |
| `on_regression`  | best score regresses, patience exhausted  |
| budget           | `max_iterations`, `wall_clock`, or `max_usd` |

It is **not** default behavior: nothing in the ordinary `onit` chat path
runs a campaign. It is also not a magic beat-SOTA button — the controller is
deterministic plain Python, judgment comes from a design/critic agent, and
the proxy score it optimizes is journaled with an explicit caveat, never
presented as a human-verified win.

## 2. Install / verify

```bash
cd onit                # this repo
python -m onit.cli research --help
# usage: onit research {run,status,report}
```

Registered tasks out of the box: `null` (a <60 s smoke fixture — start
here) and `tts-tiny` (a real torch GRU acoustic predictor with a frozen
bench protocol).

## 3. Three-minute smoke test (null task)

```bash
python -m onit.cli research run docs/campaign_null.yaml --root /tmp/qs_null --max-wall-s 60
```

Verified on this machine (Dec 31, 2026): finishes in ~0.12 s with

```json
{"status": "target_met", "iterations": 9, "best": {"score": 0.9, "iteration": 9},
 "spend": {"gpu_hours": 0.09, "usd": 0.0, "wall_s": 0.116}}
```

The null bench is `n/(n+1)`, so the spec's budget is `max_iterations: 12`
and the goal `>= 0.9` — the target is met on iteration 9. If you kill the
process mid-run, simply re-run the same command: the controller rebuilds
from `state.json` + `journal.jsonl` and resumes without losing or reusing an
iteration number.

Inspect the run:

```bash
python -m onit.cli research status  ~/.onit/research/<campaign-id>
python -m onit.cli research report  ~/.onit/research/<campaign-id>
# → writes report.md (state, ledger, proxy caveat)
```

## 4. The campaign spec (`campaign.yaml`)

Every field the controller acts on lives here. A full, real example ships in
[`campaigns/sota_tts.yaml`](../campaigns/sota_tts.yaml).

```yaml
id: tts-edge-sota          # path-safe; defines the campaign root dir
task: tts                  # task registry name (see §6)

target:
  metric: utmos            # in-loop proxy metric
  goal: ">= 4.3"           # must be numeric and parsable

constraints:               # HARD — violated iterations fail loudly
  params: "< 10M"
  rtf: "< 1.0"
  hardware: "edge (RPi4-class CPU or better)"
  license: "permissive (MIT/Apache-2.0) weights"

budget:
  max_iterations: 40
  wall_clock: 14d          # also accepts h/m
  max_usd: 200

stop:
  on_target: true
  on_plateau: { window: 5 }
  on_regression: { patience: 3 }

sota:                      # optional but recommended: citation-gated table
  - name: Matcha-TTS
    params: 32.1
    rtf: 0.0199
    score: null            # unverifiable → never used for headroom
    metric: MOS
    license: MIT
    year: 2023
    source: https://arxiv.org/abs/2309.03199
```

Validation is strict (plan §3): no numeric target, unparsable goal, or zero
hard constraints → the campaign refuses to start. SOTA entries carry a
`source` URL; entries not verified are marked and **excluded from headroom
computation** rather than silently trusted.

## 5. Run a real campaign

```bash
python -m onit.cli research run campaigns/sota_tts.yaml
```

What happens, in order:

1. **Spec validation** — refuses to start on a bad spec.
2. **Task resolution** — `task: tts` resolves in the registry (unknown
   names are a hard error at start, not mid-campaign).
3. **Loop** — per iteration: the critic proposes **one variable** (data mix,
   architecture knob, LR schedule, …), the invariant-5 guard rejects any
   attempt to relax constraints or redefine the metric, the experiment runs
   inside the resource sandbox (wall-clock kill, CPU/disk/mem limits), and
   the score enters `ledger.csv` with the frozen-protocol checksum.
4. **Stop** — on target, plateau, regression, or budget; then
   `report.md` is written.

Resume any time: re-running the same command continues the campaign from
disk.

## 6. Warm start: improving an existing model

To start from a model you already have instead of training from scratch,
add a `base:` block (plan §4.1):

```yaml
task: tts-tiny
base:
  repo: https://github.com/you/your-model
  weights: path-or-url/to/checkpoint.pt
  arch: "GRU acoustic predictor"
  baseline: { utmos: 3.9, params: 4.2, rtf: 0.7 }
```

The controller then spends iterations on fine-tuning deltas (data mix,
distillation, quantization, schedule) instead of cold-start design, and
Phase 0.5 **scores your base on the frozen protocol first** — never reuse
the original paper's numbers, they were not measured with your ruler.

Multi-metric targets: `goal` can reference several benchmark scores; every
metric named must be in the frozen protocol.

## 7. What lands where (campaign root)

```
~/.onit/research/<id>/
  state.json      # current state (atomic writes)
  journal.jsonl   # append-only: every iteration, proposal, kill, score
  ledger.csv      # every score + protocol checksum + params + rtf
  protocol.txt    # frozen bench text; edit → ProtocolFrozenViolation
  report.md       # written on stop (or on demand via `research report`)
  demo/           # best checkpoint packaged as a runnable demo app
```

A kill -9 anywhere is survivable; a sandbox-killed runaway experiment is
journaled as `sandbox_killed` and the loop continues. A demo that fails its
own smoke test is never shipped.

## 8. The proxy caveat (read before quoting any result)

The in-loop metric (e.g. UTMOS) is an **objective proxy**. No human
listening test runs inside the loop. `report.md` and the ledger both carry
this caveat; if you plan to claim a SOTA-beating result externally, the
acceptance metric is a human MOS evaluation *after* the loop, on the best
checkpoint, under the same constraints.

## 9. Checklist

- [ ] `research --help` works
- [ ] null campaign reaches `target_met` in <60 s
- [ ] spec has numeric target, parsable goal, ≥1 hard constraint
- [ ] SOTA table entries carry source URLs (or are marked unverified)
- [ ] budget sized honestly (`max_iterations` × expected seconds/iteration)
- [ ] proxy caveat understood — human eval is the acceptance metric
