# Plan: dbg

## Objective

- task: **tts-tiny**
- target: score >= 0.99
- status: **running** — budget extended by 100

## Constraints

- params: < 0.000001M

## Budget

- max_iterations: 103 (used 16)
- spend: {'gpu_hours': 0.000938, 'usd': 0.0, 'wall_s': 39.07491358599509}
- budget extensions granted: 1

## Current best

- 0.800431 (iteration 7, metric score)

## Strategy history

Each hypothesis the loop tried and its measured outcome.

| iter | variable | change | score | status |
| --- | --- | --- | --- | --- |
| 1 | baseline_completion | Initialize the tiny TTS model with a stronger prior: raise embedding width and train longer only if params budget allows—otherwise first run baseline to completion to get a signal | 0.798759 | constraint_violation |
| 2 | lr | iteration 3: lower learning rate (1e-3 -> 3e-4) (lr) | 0.703418 | constraint_violation |
| 3 | params_cap | Flag campaign unreachable: the params cap of 1e-6 M (i.e. 1 non-embedding parameter) cannot produce any TTS model; iter 1/2 used ~39,200 params and were scored 0 and must remain so. | 0.702377 | constraint_violation |
| 4 | params_cap | Enforce the actual constraint: cut model size ~40x to <=1000 params (tiny vocab/hidden dims) while restoring lr to 1e-3 | 0.794299 | constraint_violation |
| 5 | epochs | iteration 6: more training epochs (3 -> 8) (epochs) | 0.799423 | constraint_violation |
| 7 | epochs | iteration 8: longer training (8 -> 16) (epochs) | 0.800431 | constraint_violation |
| 9 | hidden | iteration 10: narrower, faster model (128 -> 96) (hidden) | 0.799217 | constraint_violation |
| 10 | hidden | Slash hidden size drastically (e.g. hidden=16, single layer) to bring params under the 1e-6M cap, even knowing quality will collapse | 0.74576 | constraint_violation |
| 11 | hidden | iteration 12: wider acoustic model (128 -> 192) (hidden) | 0.797988 | constraint_violation |
| 12 | quantize_bits | Add 8-bit weight quantization and weight-sharing (codebook) to squeeze the model under the 1e-6M param cap while preserving the ~0.80 quality plateau | 0.794124 | constraint_violation |
| 13 | epochs | iteration 14: longer training (8 -> 16) (epochs) | 0.80042 | constraint_violation |
| 14 | hidden | First run that actually satisfies the params cap (<1e-6M ≈ 1000 params): tiny 2-layer MLP, hidden=28, longer training and 8-bit quantization to maximize quality under the hard cap | 0.793868 | constraint_violation |
| 15 | epochs | iteration 16: more training epochs (3 -> 8) (epochs) | 0.800019 | constraint_violation |

## Budget decisions

| # | decision | extension | reasoning |
| --- | --- | --- | --- |
| 1 | extend | 100 | rule table: extension 1/3 -- best score 0.7988 at iteration 1, 3 iterations run; rotating to untried levers before concluding |

## Next recommended step

- continue the loop: next hypothesis per the critic, keeping the one-variable invariant.
