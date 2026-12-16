# Anonymous Multi-Agent Tracking: Particle Filter vs Ensemble Kalman Filter

A head-to-head comparison of a **particle filter** and an **ensemble Kalman filter** for tracking several agents on a grid when the detections arrive in **random order**. Both trackers solve the data-association problem with the Hungarian algorithm, and an interactive dashboard lets the user change the scenario, run paired comparisons and stress-test both filters.

This is the continuation of [`../multi-agent-tracking`](../multi-agent-tracking), which solved a two-agent version with a discrete HMM. Here the number of agents, the grid size and the noise are variable, and the measurements are noisy positions instead of wall patterns.

## Overview
At every time step the system receives one noisy position detection per agent, but the detections are shuffled, so it is not known which detection belongs to which agent. The tracker must keep one track per agent, decide at each step which detection goes to which track (data association), and estimate each agent's cell. The estimate is scored against the hidden ground truth.

## Method
**Scenario generator.** Agents move on a random grid with obstacles (only the largest connected free region is kept). Each agent follows shortest paths between waypoints (start, a hub near the map centre, goal) and, with probability `ε_m`, takes a different free neighbour. Routes are generated to cross near the centre, and a scenario is accepted only if every agent crosses another agent, at least one pair of routes overlaps in 3 or more cells, and some agents come within one cell of each other. Agents never share a cell. By default they patrol between waypoints; a stop-at-goal mode is also available.

**Measurement.** Each agent produces a detection `z = true position + N(0, σ_s²)`. The `A` detections of each step are randomly permuted.

| Component | Particle filter (PF) | Ensemble Kalman filter (EnKF) |
|---|---|---|
| State per track | Cell and heading, one cloud of `N` particles per track | `[row, col, v_row, v_col]`, `N` ensemble members |
| Motion model | Keeps heading, turns with probability `ε_m + 0.08` or when blocked, stays with probability 0.15. **Uses the map** (walls). | Constant velocity with process noise. **Does not use the map.** |
| Update | Gaussian likelihood weights, systematic resampling; a track that has lost its detection is re-seeded | Kalman gain from the ensemble covariance, perturbed observations, covariance inflation 1.05 |
| Estimate | Posterior mode cell | Ensemble mean, rounded and snapped to the nearest free cell |
| Data association | Hungarian algorithm on the particle-averaged detection likelihood | Hungarian algorithm on the Gaussian innovation likelihood |

**Metrics.** The estimated tracks are aligned with the true agents by the best single global identity permutation.
- **Path accuracy:** fraction of agent-steps where the estimated cell equals the true cell (the headline metric).
- **Mean error:** Manhattan distance in cells.
- **Hypothesis accuracy:** fraction of steps where the **entire** detection-to-agent assignment is correct. Chance level is `1/A!`, which is 0.8 % for 5 agents.

**Association ablation.** Both filters are also run with association switched off (detection `j` is simply given to track `j`) to show that association is doing real work.

## Implementation details
- **Language / libraries:** Python 3, NumPy, SciPy (`linear_sum_assignment`, `logsumexp`, `label`), Matplotlib (the GUI is built from Matplotlib widgets)
- **GUI controls:** grid rows and columns (8 to 100), agents (2 to 30), particles or ensemble size (10 to 2000), steps (30 to 400), motion noise `ε_m`, sensor noise `σ_s`, obstacle density (0 to 25 %), speed, and goal behaviour.
- **Dashboard tools:** live accuracy panel with the current leader, a results window, a **Stress test** (sweep over agents or grid size), and a **Compare** button (8 paired scenarios, with and without association, mean ± std and win counts).
- **Separation of concerns:** `build_sim`, `run_pf`, `run_enkf` and `evaluate` need no GUI and can be called from scripts and tests.

## Demo
The screenshots below were taken from the dashboard in a large configuration: a **100 × 100 grid with 30 agents**, 2,000 particles or ensemble members, 25 % obstacles, `ε_m = 0.10` and `σ_s = 0.30`.

![Dashboard during a run](images/dashboard_live_100x100_30agents.png)

*Dashboard at step 10 of 100 (seed 316041, 7,419 free cells). The map shows the agents, their trails, detections and the aligned estimates. At this moment the particle filter has a running accuracy of 89.7 % and the Kalman filter 83.3 %. The right-hand panels show the running accuracy, the per-step hypothesis log, and the association matrix, where a clean diagonal means every detection was matched to the correct track.*

![Head-to-head comparison](images/compare_head_to_head.png)

*Compare window: 8 paired scenarios (the same truth for both filters), with and without data association.*

![Stress test over the number of agents](images/stress_test_agents.png)

*Stress test: path accuracy against the number of agents (2 runs per point, overlap constraint met in 20 of 20 scenarios).*

## How to run
```bash
pip install -r requirements.txt
python multi_agent_tracking_particle_kalman.py     # opens the dashboard
```

Without the GUI:
```python
import numpy as np
import multi_agent_tracking_particle_kalman as m

# build_sim(H, W, agents, particles, steps, eps_m, sigma_s, obstacle_density, patrol, seed)
s = m.build_sim(30, 30, 5, 300, 100, 0.10, 0.20, 0.08, True, 1000)
for key in ("pf", "kf"):
    e = m.evaluate(s, key, s["n"] - 1)
    print(key, f"path accuracy {100 * e['match'].mean():.1f} %, error {e['err'].mean():.2f} cells")
```

## Results
The tables below come from running `build_sim` and `evaluate` without the GUI, with fixed seeds. Every scenario is **paired** (both filters see the same truth and detections). Settings that are not varied stay at the dashboard defaults: 30 × 30 grid, 5 agents, 300 particles, 100 steps, `ε_m = 0.10`, `σ_s = 0.20`, 8 % obstacles, patrol. The overlap constraint was met in every scenario.

**Headline comparison and association ablation** (30 scenarios, seeds 1000 to 1029, mean ± std):

| Tracker | Path accuracy | Hypothesis accuracy | Mean error (cells) |
|---|---|---|---|
| Particle filter | **95.9 ± 6.1 %** | **91.8 ± 14.9 %** | **0.34** |
| Ensemble Kalman | 83.5 ± 12.9 % | 67.5 ± 28.5 % | 1.39 |
| Particle, no association | 22.0 ± 1.5 % | 1.6 ± 1.2 % | 10.18 |
| Kalman, no association | 5.0 ± 1.5 % | 1.7 ± 1.1 % | 9.93 |

The particle filter's paired advantage is +12.4 ± 12.2 points. It leads by at least 1 point in 29 of 30 scenarios, and the Kalman filter in 1.

**Sweeps** (20 paired scenarios per setting, path accuracy mean ± std and mean error in cells):

| Varied setting | Value | Particle filter | Ensemble Kalman |
|---|---|---|---|
| Agents | 2 | 97.0 ± 9.8 % (0.36) | 92.4 ± 12.8 % (0.77) |
| | 5 *(default)* | 95.8 ± 5.8 % (0.37) | 85.5 ± 12.6 % (1.13) |
| | 10 | 86.1 ± 9.7 % (1.28) | 71.8 ± 11.0 % (2.65) |
| | 20 | 73.6 ± 6.9 % (2.39) | 51.8 ± 6.7 % (4.34) |
| | 30 | 61.6 ± 6.0 % (3.60) | 38.3 ± 5.1 % (5.52) |
| Sensor noise σ_s | 0.1 | 96.7 ± 5.8 % (0.36) | 87.4 ± 11.7 % (1.17) |
| | 0.5 | 61.6 ± 9.9 % (1.47) | 46.6 ± 8.0 % (2.45) |
| | 1.0 | 25.4 ± 5.4 % (2.92) | 18.2 ± 4.3 % (3.68) |
| Grid size | 20 × 20 | 89.2 ± 9.2 % (0.71) | 68.7 ± 10.7 % (2.10) |
| | 60 × 60 | 97.7 ± 4.6 % (0.15) | 95.3 ± 5.5 % (0.36) |
| Motion noise ε_m | 0.0 | 92.6 ± 9.2 % (0.46) | 89.6 ± 10.3 % (0.88) |
| | 0.3 | 95.9 ± 5.5 % (0.26) | 79.6 ± 12.6 % (1.52) |

![Accuracy sweeps](images/accuracy_sweeps.png)

*Path accuracy against agents, sensor noise, grid size and motion noise (mean ± std over 20 paired scenarios).*

**Large-scale runs from the dashboard** (100 × 100 grid, 30 agents, 2,000 particles or members, `ε_m = 0.10`, `σ_s = 0.30`, 100 steps, 25 % obstacles; screenshots above):

| Measure | Particle filter | Ensemble Kalman |
|---|---|---|
| Path accuracy, with association (8 paired scenarios) | **83.6 %** | 70.2 % |
| Path accuracy, without association | 4.2 % | 0.1 % |
| Gain from the Hungarian step | +79.4 points | +70.1 points |
| Hypothesis accuracy, with / without association | 35.6 % / 0.0 % | 7.2 % / 0.0 % |

- The particle filter won all 8 scenarios. The mean difference was +13.4 ± 1.8 points (standard error).
- In the stress test over 2 to 30 agents, the particle filter stayed at or above the 90 % target up to 6 agents, and the Kalman filter did not reach it at any tested point. The particle filter was ahead at all 10 points.
- The Compare and Stress buttons draw a new random seed every time, so a repeated run gives slightly different numbers. The tables from the headless experiments below use fixed seeds and can be reproduced exactly.

**Observations**
- **Data association is essential.** Without it, accuracy drops from about 96 % to 22 % for the particle filter and from about 84 % to 5 % for the Kalman filter. Hypothesis accuracy without association is at chance level.
- **The particle filter is ahead in almost every setting**, and the gap is largest when the problem is crowded: about 22 points at 20 and 30 agents, and about 20 points on a 20 × 20 grid.
- **The gap is small where the problem is easy.** On a 60 × 60 grid (2.4 points) and with no motion noise (3.0 points), the difference is well inside the scenario-to-scenario spread, so no clear winner can be declared there.
- **Sensor noise dominates.** Detections are compared with cells of size 1, so at `σ_s = 0.5` many detections already fall into a neighbouring cell, and at `σ_s = 1.0` both filters fall to roughly 18 to 25 %.
- **Hypothesis accuracy is a harsh metric.** It requires the whole assignment to be right, so it falls below 15 % at 20 agents and to about zero at 30, even while the particle filter still places 62 to 74 % of agent-steps correctly.

## Limitations
- **The two filters do not have the same information.** The particle filter's motion model uses the map (walls and free cells); the ensemble Kalman filter uses a constant-velocity model without the map. Part of the particle filter's advantage is therefore probably due to this, and the experiment does not separate it from the filtering method itself. The gap in the motion-noise sweep suggests the Kalman model fits turning motion poorly, but this was not isolated by an ablation.
- **The "Kalman filter" is an ensemble approximation** with perturbed observations and inflation, and it is not the exact linear Kalman filter. Its parameters (process noise, inflation) are fixed constants in the code.
- **Scenarios are designed to be difficult.** Routes are forced to cross, so the results do not describe average behaviour of agents on an open map.
- **Idealised sensor.** Detections are never missed and there are no false alarms, and the noise level is known to the filters.
- **Small samples.** Results are averages over 10 to 30 generated scenarios per setting in the headless tables, and over only 8 scenarios (Compare) and 2 runs per point (Stress test) in the dashboard screenshots, all from one scenario family.
- **Structure.** The file has about 1,200 lines with the GUI and the algorithms together, and there are no automated tests.
