# Plan: dbg

## Objective

- task: **tts-tiny**
- target: score >= 0.99
- status: **running**

## Constraints

- params: < 0.000001M

## Budget

- max_iterations: 3 (used 3)
- spend: {'gpu_hours': 7.6e-05, 'usd': 0.0, 'wall_s': 3.667734708986245}
- budget extensions granted: 0

## Current best

- 0.798759 (iteration 1, metric score)

## Strategy history

Each hypothesis the loop tried and its measured outcome.

| iter | variable | change | score | status |
| --- | --- | --- | --- | --- |
| 1 | baseline_completion | Initialize the tiny TTS model with a stronger prior: raise embedding width and train longer only if params budget allows—otherwise first run baseline to completion to get a signal | 0.798759 | constraint_violation |
| 2 | lr | iteration 3: lower learning rate (1e-3 -> 3e-4) (lr) | 0.703418 | constraint_violation |

## Next recommended step

- continue the loop: next hypothesis per the critic, keeping the one-variable invariant.
