# Findings: dbg-cli

- **target met**: nullscore >= 0.75 — best 0.75 at iteration 3.
- task: null
- iterations: 3, spend: {'gpu_hours': 0.03, 'usd': 0.0, 'wall_s': 11.609428833980928}

## Winning configuration

- change:  Increase training budget: run lr=0.001 for more epochs (train longer) since lr sweep alone plateaued at 0.667.
- variable: epochs
- rationale: Iter 2's lr=0.001 gave the best score 0.667; iter-1's lower lr was clearly worse (0.50). The lr lever is explored but not exhausted in combination: without per-iteration metrics we cannot tell whether the model is underfit or the scorer is a proxy. The most likely lever remaining is training duration with the winning lr, which typically moves underfit models closer to target without risking parameter-count violation. If this also stalls near 0.667, the scorer is likely a proxy the current knobs cannot move and target 0.75 may be unreachable with this setup.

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
  "protocol_sha256": "319c7569e1d8"
}
```
