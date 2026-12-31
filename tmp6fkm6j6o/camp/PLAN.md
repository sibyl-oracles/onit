# Plan: dbg-cli2

## Objective

- task: **null**
- target: nullscore >= 0.75
- status: **running**

## Constraints

- params: < 10M

## Budget

- max_iterations: 3 (used 3)
- spend: {'gpu_hours': 0.02, 'usd': 0.0, 'wall_s': 2.8163999169919407}
- budget extensions granted: 0

## Current best

- 0.6666666666666666 (iteration 2, metric nullscore)

## Strategy history

Each hypothesis the loop tried and its measured outcome.

| iter | variable | change | score | status |
| --- | --- | --- | --- | --- |
| 1 | baseline_completion | Wait for iter-1 run to finish; no knob change yet since first baseline result is still running and defines the reference point. | 0.5 | ok |
| 2 | lr | iteration 3: lower learning rate (1e-3 -> 3e-4) (lr) | 0.6666666666666666 | ok |

## Next recommended step

- continue the loop: next hypothesis per the critic, keeping the one-variable invariant.
