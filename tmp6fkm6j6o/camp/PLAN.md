# Plan: dbg-cli2

## Objective

- task: **null**
- target: nullscore >= 0.75
- status: **running**

## Constraints

- params: < 10M

## Budget

- max_iterations: 3 (used 2)
- spend: {'gpu_hours': 0.01, 'usd': 0.0, 'wall_s': 2.338866624995717}
- budget extensions granted: 0

## Current best

- 0.5 (iteration 1, metric nullscore)

## Strategy history

Each hypothesis the loop tried and its measured outcome.

| iter | variable | change | score | status |
| --- | --- | --- | --- | --- |
| 1 | baseline_completion | Wait for iter-1 run to finish; no knob change yet since first baseline result is still running and defines the reference point. | 0.5 | ok |

## Next recommended step

- continue the loop: next hypothesis per the critic, keeping the one-variable invariant.
