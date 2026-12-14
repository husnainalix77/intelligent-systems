# HMM Robot Localization

Localizing a robot in a discrete maze with a Hidden Markov Model: a recursive Bayesian filter (forward algorithm) for the live belief, and the Viterbi algorithm for the single most likely path.

## Overview
The robot walks randomly through a maze and only gets noisy wall readings (is there a wall to the N, E, S, W?). It does not know where it is, and it does not even know which of four possible start cells it started in. The HMM keeps a probability for every cell, and each new reading sharpens that belief until the robot knows where it is.

## How it works
- **Hidden state:** the robot's cell (free cells of the maze).
- **Observation:** 4 sensor bits (N, E, S, W; 1 = wall), 16 possible patterns.
- **Transition model `T`:** from a cell the robot moves to one of its free 4-neighbours with equal probability. Walls block moves. An optional `stay_prob` adds a self-loop.
- **Sensor model `B`:** each of the 4 bits flips independently with probability ε, so `P(o | s) = ε^h · (1−ε)^(4−h)`, where `h` is the number of bits that differ from the cell's true wall pattern.
- **Initial belief:** 0.25 on each of 4 possible start cells, 0 elsewhere. The true start is drawn from this prior.
- **Filter (forward algorithm):** predict (`belief @ T`), update (multiply by the likelihood of the observation), then normalise. The normaliser also gives `log P(observations)`.
- **Viterbi:** dynamic programming in log space with back-pointers, then backtracking to recover the best full path. It uses the whole observation sequence, so it can fix earlier mistakes using later readings.
- The true states are produced only by `simulate()` and used only in `evaluate()`. The filter and Viterbi receive observations only.

## Implementation details
- **Language / libraries:** Python 3, NumPy only, no GUI needed
- **Environment:** 9 × 11 maze with 45 free cells and 4 start cells, defined as text in `MAZE_LAYOUT`
- **Sanity checks built in:** transition and observation rows sum to 1, the maze is connected, beliefs are non-negative and sum to 1 at every step, and the filter does not crash on zero-likelihood observations (it counts them instead of producing NaN)
- **Reproducible:** each trial uses `np.random.default_rng([seed, eps_index, trial])`

## Demo
These screenshots are from the interactive GUI version of this simulator (4 × 16 maze), not from the console script in this folder.

![Initial state](images/gui_initial_state.png)

*Start of a run: belief 0.25 on each of the four possible start cells, ε = 0.*

![After 400 runs](images/gui_after_400_runs.png)

*After a 400-run set at ε = 0.20. Left: true path (red), estimate path (green dashed), and belief shading. Top right: running average of localization error versus number of observations. Bottom right: comparison of all ε values; higher noise gives higher error.*

## How to run
```bash
pip install numpy
python hmm_maze_localization.py     # runs in about 1-2 seconds
```
It prints one step-by-step example run, then a table over 5 noise levels.

## Results / observations
200 trials × 40 steps per ε on the 9 × 11 maze (mean over trials):

| ε | Filter accuracy | Viterbi accuracy | Filter error (cells) | Viterbi error (cells) | Whole path exact (Viterbi) |
|---|---|---|---|---|---|
| 0.00 | 93.8 % | 96.9 % | 0.143 | 0.068 | 55 % |
| 0.02 | 92.3 % | 95.6 % | 0.182 | 0.096 | 37 % |
| 0.05 | 88.6 % | 94.2 % | 0.280 | 0.133 | 21 % |
| 0.10 | 80.1 % | 88.6 % | 0.564 | 0.249 | 7 % |
| 0.20 | 61.3 % | 69.4 % | 1.337 | 0.977 | 1 % |

- Accuracy falls steadily as sensor noise ε rises, as the GUI comparison plot also shows.
- Viterbi beats the filter at every ε. This is expected, because it is allowed to use future readings and the filter is not. The two answer different questions: the filter gives the belief *now*, and Viterbi gives the best whole path *afterwards*.
- Even with ε = 0 (a perfect sensor) accuracy is below 100 %. Some cells have identical wall patterns, and at the start there are four possible locations, so the readings alone cannot always tell them apart.
- Recovering the entire 40-step path exactly becomes very unlikely as noise rises (1 % at ε = 0.20), even though most single steps are correct.
- No zero-likelihood steps occurred in any run, so the model matches the simulated data.

## Limitations & possible improvements
- The robot's motion is a random walk and it is not controlled, so the model does not include actions.
- The sensor model assumes independent bit flips with one ε for every cell, which real sensors don't follow.
- The console script uses a different maze (9 × 11) from the GUI screenshots (4 × 16), so numbers in the table above do not match what the GUI plots show.
- Accuracy measures only the single most likely cell; the entropy of the belief would show how *uncertain* the filter is.
- No separate automated test files; the checks are assertions inside the code.
