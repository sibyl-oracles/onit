# Findings: dbg-cli2

- **target met**: nullscore >= 0.75 — best 0.75 at iteration 3.
- task: null
- iterations: 3, spend: {'gpu_hours': 0.03, 'usd': 0.0, 'wall_s': 5.27581566698791}

## Winning configuration

- change: Reduce learning rate to 1e-4 with longer training (more epochs) to stabilize past the plateau at 0.667
- variable: lr
- rationale: Score climbed 0.5 -> 0.667 from baseline to lr=3e-4, suggesting optimization still improving; lr lever not exhausted, only that single value tried. No metrics logged, so gains may be noise—verify against frozen bench. A lower lr with more epochs is the standard next step before concluding the target is unreachable.

## Caveat

The in-loop metric is the frozen bench proxy; confirm the acceptance
metric named in the spec before claiming SOTA.

## Ledger summary

```json
{
  "runs": 3,
  "ok": 3,
  "best": 0.75,
  "last": 0.75,
  "protocol_sha256": "397f121b656d"
}
```
