# Anonymous Multi-Agent Tracking with HMMs

Tracking two agents in a maze when the sensor does **not** say which agent produced which reading. The project uses a joint Hidden Markov Model, forward filtering, forward-backward smoothing and Viterbi decoding, with an interactive dashboard to explore how noise affects the result.

## Overview
Two agents (A and B) move through a 4 × 16 maze towards their goals. At every step the system receives two wall-sensor readings, but the readings arrive **in random order**: either `e1` came from A and `e2` from B, or the other way round. The system must infer both trajectories and, at the same time, decide which reading belongs to which agent. This is the data-association problem that appears in multi-target tracking.

## Model
- **Joint state:** `(x_A, x_B)`, the cells of both agents. With 42 free cells this gives 42 × 42 = 1,764 joint states.
- **Observation:** each agent yields a 4-bit wall pattern (N, E, S, W; 1 = blocked). Each bit is flipped independently with probability `ε_s`.
- **Hidden hypothesis `W_t`:** `Wx` means `e1 ← A, e2 ← B`; `Wy` means the reverse. Each is equally likely at every step.
- **Sensor model:** `P(e1, e2 | x_A, x_B) = 0.5·P(e1|x_A)·P(e2|x_B) + 0.5·P(e1|x_B)·P(e2|x_A)`. `W_t` is marginalised for inference, and the most likely `W_t` is reported afterwards for each step.
- **Motion model:** the system does not know where an agent is heading, so it models a move to a free neighbour with uniform probability, with noise `ε_m` spreading the rest of the probability over the other neighbours. When agents stop at their goal, a stay probability of 0.10 is added.

## Algorithms
| Method | What it does |
|---|---|
| **Forward filtering** | `α_t ∝ EM_t ⊙ (Tᵀ α_{t−1} T)` on the joint state. Uses past observations only. |
| **Forward-backward smoothing ("data association")** | Adds a backward pass over observations up to time `t`, then builds a path by choosing the most probable legal next cell pair at each step. Revises earlier estimates using later evidence. |
| **Viterbi** | Dynamic programming with back-pointers on the joint state, returning the single most probable complete path. |

Because the agents are anonymous, evaluation aligns the estimated tracks with the truth by choosing the better of the two possible identity assignments.

## Implementation details
- **Language / libraries:** Python 3, NumPy, Matplotlib (the GUI is built from Matplotlib widgets)
- **Environment:** a 4 × 16 maze with 42 free cells. Cell (0, 15) has no free neighbour, so it is excluded from inference.
- **Scenarios:** long haul (same direction), head-on, mid-map crossing, and a random scenario. Every start and goal pair is at least 15 steps apart, and the code asserts this.
- **Agent behaviour:** each agent follows the shortest path to its goal and, with probability `ε_m`, takes a different neighbour. At the goal it either stops or patrols back and forth.
- **GUI:** sliders for `ε_m`, `ε_s`, number of steps and speed. There are switches for decoder and goal behaviour, a live path-error plot, a per-step hypothesis log, and a results window with accuracy cards.
- **Separation of concerns:** the `Sim` class holds the model and inference and does not depend on the GUI, so it can be run and tested without a window.

## Demo
**Low noise** (`ε_m = 0.01`, `ε_s = 0.01`): the smoothed estimate follows both true paths closely. Running accuracy at the final step is 98.3 %.

![Low-noise tracking](images/low_noise_98pct.png)

**High sensor noise** (`ε_m = 0.01`, `ε_s = 0.30`): the movement is regular but the readings are unreliable, and the estimates drift from the truth (13.3 % accuracy in this run).

![High sensor noise](images/high_sensor_noise.png)

**High noise, crossing paths** (`ε_m = 0.30`, `ε_s = 0.30`, mid-map crossing): both the motion and the sensor are noisy, and the estimate loses the agents (4.2 % accuracy in this run).

![High noise crossing](images/high_noise_crossing.png)

In the maps, solid lines are the true paths, dashed lines are the estimates, and yellow circles mark cells where smoothing changed the filter's answer. In the hypothesis table, amber rows mark steps where the estimate differs from the truth.

## How to run
```bash
pip install -r ../requirements.txt
python multi_agent_tracking.py      # opens the interactive dashboard
```

Using the model without the GUI:
```python
import multi_agent_tracking as m

sim = m.Sim(m.SCENARIOS["1 Long haul (same way)"], eps_m=0.01, eps_s=0.01, n=60, seed=0)
est = sim.estimate("assoc", 59)               # or "viterbi"
print(sim.evaluate(est, 59)["match"].mean())  # path accuracy
```

## Results
Mean over 30 random seeds for each of three scenarios (long haul, head-on, mid-map crossing), 60 steps per run. *Path accuracy* is the fraction of steps where both estimated cells are correct, with identities aligned. *Hypothesis accuracy* is how often the reading-to-agent assignment is right (chance is 50 %).

| ε_m | ε_s | Decoder | Path accuracy | Mean error (cells) | Hypothesis accuracy |
|---|---|---|---|---|---|
| 0.01 | 0.01 | Filter only | 23.3 % | 5.87 | 75.3 % |
| 0.01 | 0.01 | Smoothing | **94.3 %** | **0.38** | **92.6 %** |
| 0.01 | 0.01 | Viterbi | 93.1 % | 0.55 | 91.8 % |
| 0.01 | 0.30 | Filter only | 3.9 % | 7.27 | 52.0 % |
| 0.01 | 0.30 | Smoothing | 8.3 % | 6.08 | 50.9 % |
| 0.01 | 0.30 | Viterbi | 17.7 % | 4.63 | 56.7 % |
| 0.30 | 0.30 | Filter only | 6.1 % | 6.07 | 51.1 % |
| 0.30 | 0.30 | Smoothing | 10.5 % | 5.40 | 53.0 % |
| 0.30 | 0.30 | Viterbi | 12.1 % | 5.54 | 53.2 % |

**Observations**
- With low noise, smoothing and Viterbi both recover almost the whole path, and the assignment of readings to agents is correct in about 92 % of steps, far above the 50 % chance level.
- The filter-only row is low because its path is built greedily from the filtered belief. An early wrong choice cannot be undone, while smoothing and Viterbi use later readings to correct it. The row therefore shows the value of looking ahead, and it should not be read as a measure of the filter's belief quality.
- Sensor noise is the main limitation. With `ε_s = 0.30`, a 4-bit reading is fully correct only about 24 % of the time (0.7⁴), so the readings carry little information and every decoder falls close to chance on assignment.
- At high sensor noise Viterbi performs better than smoothing in these runs (17.7 % against 8.3 %), but all values there are low, and the gap should not be over-interpreted.
- Results depend on the maze, the scenarios and the seeds. They are averages from this code, not general claims.

## Limitations and possible improvements
- **Model mismatch:** the simulated agents move towards a goal, but the inference model treats their moves as an undirected random walk. Giving the model the agents' goals would likely improve accuracy.
- **Scaling:** the joint state grows exponentially with the number of agents. Two agents already give 1,764 states, so more agents would need approximate methods such as particle filters or data-association heuristics.
- **Known noise levels:** the inference uses the same `ε_m` and `ε_s` that generated the data. Robustness to a mismatch is not tested.
- **Path construction:** smoothing builds its path greedily one step at a time, so it is not guaranteed to be the globally most probable path. Viterbi is.
- **Evaluation:** the numbers come from a fixed maze and three scenarios. A wider test with more mazes would be stronger.
- **Structure:** the code is a single 700-line file with the GUI and model together, and it has no automated tests.
