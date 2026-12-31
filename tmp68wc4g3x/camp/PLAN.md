# Plan: dbg-cli

## Objective

- task: **null**
- target: nullscore >= 0.75
- status: **running**

## Constraints

- params: < 10M

## Budget

- max_iterations: 3 (used 2)
- spend: {'gpu_hours': 0.01, 'usd': 0.0, 'wall_s': 4.838220791993081}
- budget extensions granted: 0

## Current best

- 0.5 (iteration 1, metric nullscore)

## Strategy history

Each hypothesis the loop tried and its measured outcome.

| iter | variable | change | score | status |
| --- | --- | --- | --- | --- |
| 1 | lr | Let iteration 1 finish and capture baseline score before any knob changes | 0.5 | ok |

## Next recommended step

- continue the loop: next hypothesis per the critic, keeping the one-variable invariant.
