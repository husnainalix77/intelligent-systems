#!/usr/bin/env python3
"""
HMM-based robot localization in a discrete maze
================================================
Recursive Bayesian filtering (forward algorithm) + Viterbi decoding.

MODEL (mathematical assumptions)
--------------------------------
Hidden state   x_t  in {free maze cells}           (N states)
Observation    o_t  in {0,1}^4  (N,E,S,W)          (16 patterns)
               bit = 1  means "wall / blocked" in that direction.

1. Markov property      P(x_t | x_{0:t-1}) = P(x_t | x_{t-1}) = T[x_{t-1}, x_t]
2. Output independence  P(o_t | x_{0:t}, o_{0:t-1}) = P(o_t | x_t) = B[x_t, o_t]
3. Stationarity         T and B do not depend on t.
4. Transition model     From a cell the robot moves to one of its free
                        4-neighbours, uniformly at random (walls block moves).
                        Optional `stay_prob` adds a self-loop.
5. Sensor model         Each of the 4 sensor bits is flipped independently with
                        probability eps:
                            P(o | s) = eps^h * (1-eps)^(4-h),
                        h = Hamming distance(o, true wall signature of s).
6. Initial belief       Uniform over 4 valid start cells: 0.25 each, zero
                        elsewhere. The robot is NOT initialised at a single
                        known cell. The true start is drawn from this prior.
7. Time indexing        x_0 ~ pi, and o_0 is observed at t = 0 as well.

ALGORITHMS
----------
Filter   b_t(j) ∝ B[j, o_t] * sum_i b_{t-1}(i) T[i, j]     (predict -> update -> normalise)
Viterbi  delta_t(j) = max_i [delta_{t-1}(i) + log T[i,j]] + log B[j, o_t]   (log space)
         psi_t(j)   = argmax_i [...]      then backtrack from argmax delta_T.

True states are produced only by `simulate()` and are used only inside the
evaluation code; `forward_filter` and `viterbi` receive observations only.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# Maze definition
# --------------------------------------------------------------------------- #
# '#' wall, '.' free cell, 'S' free cell that is a valid START location.
MAZE_LAYOUT = [
    "###########",
    "#S...#...S#",
    "#.##.#.##.#",
    "#.#.....#.#",
    "#...###...#",
    "#.#.#.#.#.#",
    "#.#...#...#",
    "#S....#..S#",
    "###########",
]

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # N, E, S, W  (row, col offsets)
DIR_NAMES = ["N", "E", "S", "W"]


class Maze:
    """Grid maze -> state indexing, wall signatures, transition matrix."""

    def __init__(self, layout, stay_prob: float = 0.0):
        if not 0.0 <= stay_prob < 1.0:
            raise ValueError("stay_prob must be in [0, 1).")
        self.grid = np.array([list(r) for r in layout])
        if len({len(r) for r in layout}) != 1:
            raise ValueError("Maze rows must have equal length.")
        self.free = (self.grid != "#")

        self.cells = [(int(r), int(c)) for r, c in np.argwhere(self.free)]  # state -> (r, c)
        self.index = {rc: i for i, rc in enumerate(self.cells)}    # (r, c) -> state
        self.N = len(self.cells)
        self.start_states = [self.index[(int(r), int(c))] for r, c in np.argwhere(self.grid == "S")]

        # Wall signature: W[s, d] = 1 if direction d is blocked
        self.W = np.zeros((self.N, 4), dtype=int)
        for s, (r, c) in enumerate(self.cells):
            for d, (dr, dc) in enumerate(DIRS):
                rr, cc = r + dr, c + dc
                inside = 0 <= rr < self.grid.shape[0] and 0 <= cc < self.grid.shape[1]
                self.W[s, d] = 0 if (inside and self.free[rr, cc]) else 1

        # Transition matrix (row-stochastic)
        self.T = np.zeros((self.N, self.N))
        for s, (r, c) in enumerate(self.cells):
            nbrs = [self.index[(r + dr, c + dc)]
                    for d, (dr, dc) in enumerate(DIRS) if self.W[s, d] == 0]
            if not nbrs:
                self.T[s, s] = 1.0  # isolated cell: stays put (edge case)
                continue
            self.T[s, s] = stay_prob
            for n in nbrs:
                self.T[s, n] += (1.0 - stay_prob) / len(nbrs)

        # Pairwise Manhattan distance between cells (for error metrics)
        rc = np.array(self.cells)
        self.D = np.abs(rc[:, None, :] - rc[None, :, :]).sum(axis=2).astype(float)

        # Validity checks
        if len(self.start_states) != 4:
            raise ValueError("Maze must define exactly 4 start cells ('S').")
        if not np.allclose(self.T.sum(axis=1), 1.0):
            raise AssertionError("Transition rows must sum to 1.")
        if not self._connected():
            raise ValueError("Maze free space must be connected.")

    def _connected(self) -> bool:
        seen, stack = {0}, [0]
        while stack:
            s = stack.pop()
            for n in np.flatnonzero(self.T[s] > 0):
                if n not in seen:
                    seen.add(int(n))
                    stack.append(int(n))
        return len(seen) == self.N

    def initial_belief(self) -> np.ndarray:
        """Uniform 0.25 on each of the four start cells, 0 elsewhere."""
        pi = np.zeros(self.N)
        pi[self.start_states] = 0.25
        assert np.isclose(pi.sum(), 1.0)
        return pi


# --------------------------------------------------------------------------- #
# Sensor model
# --------------------------------------------------------------------------- #
def obs_to_code(bits) -> int:
    """4 sensor bits (N,E,S,W) -> integer 0..15."""
    b = np.asarray(bits, dtype=int)
    return int(b[0] * 8 + b[1] * 4 + b[2] * 2 + b[3])


def build_observation_matrix(maze: Maze, eps: float) -> np.ndarray:
    """B[s, code] = P(observation code | state s), shape (N, 16)."""
    if not 0.0 <= eps <= 1.0:
        raise ValueError("eps must be in [0, 1].")
    codes = np.arange(16)
    code_bits = np.stack([(codes >> 3) & 1, (codes >> 2) & 1,
                          (codes >> 1) & 1, codes & 1], axis=1)        # (16, 4)
    # Hamming distance between each state's true signature and each pattern
    h = (maze.W[:, None, :] != code_bits[None, :, :]).sum(axis=2)       # (N, 16)
    # np.power(0.0, 0) == 1.0, so eps = 0 and eps = 1 are handled exactly.
    B = np.power(eps, h) * np.power(1.0 - eps, 4 - h)
    if not np.allclose(B.sum(axis=1), 1.0):
        raise AssertionError("Observation rows must sum to 1.")
    return B


# --------------------------------------------------------------------------- #
# Simulation (ground truth lives here and only here)
# --------------------------------------------------------------------------- #
def simulate(maze: Maze, eps: float, n_steps: int, rng: np.random.Generator):
    """Return (true_states[n_steps], obs_codes[n_steps])."""
    pi = maze.initial_belief()
    true_states = np.empty(n_steps, dtype=int)
    obs_codes = np.empty(n_steps, dtype=int)
    s = rng.choice(maze.N, p=pi)               # true start ~ prior
    for t in range(n_steps):
        if t > 0:
            s = rng.choice(maze.N, p=maze.T[s])
        true_states[t] = s
        flips = (rng.random(4) < eps).astype(int)
        obs_codes[t] = obs_to_code(maze.W[s] ^ flips)
    return true_states, obs_codes


# --------------------------------------------------------------------------- #
# Recursive Bayesian filter
# --------------------------------------------------------------------------- #
def forward_filter(pi, T, B, obs):
    """
    Predict -> update -> normalise at every step.

    Returns
    -------
    beliefs : (n_steps, N) posterior P(x_t | o_{0:t})
    log_evidence : log P(o_{0:n-1}) accumulated from normalisers
    n_inconsistent : steps where the evidence had zero likelihood under the
                     model (possible only if the model is wrong / eps misspecified);
                     the filter then keeps the predicted belief instead of NaN.
    """
    n_steps, N = len(obs), len(pi)
    beliefs = np.zeros((n_steps, N))
    log_evidence, n_inconsistent = 0.0, 0
    belief = np.asarray(pi, dtype=float)

    for t in range(n_steps):
        predicted = belief if t == 0 else belief @ T          # prediction
        unnorm = predicted * B[:, obs[t]]                     # measurement update
        z = unnorm.sum()                                      # P(o_t | o_{0:t-1})
        if z <= 0.0 or not np.isfinite(z):                    # numerical edge case
            n_inconsistent += 1
            belief = predicted / predicted.sum()
        else:
            belief = unnorm / z
            log_evidence += np.log(z)
        beliefs[t] = belief
    return beliefs, log_evidence, n_inconsistent


# --------------------------------------------------------------------------- #
# Viterbi (log space, DP + backtracking)
# --------------------------------------------------------------------------- #
def viterbi(pi, T, B, obs):
    """Most probable complete state sequence argmax_x P(x_{0:n-1} | o_{0:n-1})."""
    n_steps, N = len(obs), len(pi)
    with np.errstate(divide="ignore"):         # log(0) = -inf is intentional
        log_pi, log_T, log_B = np.log(pi), np.log(T), np.log(B)

    delta = np.full((n_steps, N), -np.inf)
    psi = np.zeros((n_steps, N), dtype=int)
    delta[0] = log_pi + log_B[:, obs[0]]

    for t in range(1, n_steps):
        scores = delta[t - 1][:, None] + log_T          # scores[i, j]
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = scores[psi[t], np.arange(N)] + log_B[:, obs[t]]

    best_logp = np.max(delta[-1])
    if not np.isfinite(best_logp):
        raise RuntimeError("All paths have zero probability under the model.")

    path = np.empty(n_steps, dtype=int)
    path[-1] = np.argmax(delta[-1])
    for t in range(n_steps - 2, -1, -1):                # backtracking
        path[t] = psi[t + 1, path[t + 1]]
    return path, best_logp


# --------------------------------------------------------------------------- #
# Evaluation (the only place true states meet estimates)
# --------------------------------------------------------------------------- #
def evaluate(maze, true_states, beliefs, vit_path):
    map_est = beliefs.argmax(axis=1)                    # filter MAP estimate
    idx = np.arange(len(true_states))
    return {
        "filter_acc":      np.mean(map_est == true_states),
        "viterbi_acc":     np.mean(vit_path == true_states),
        "filter_err":      np.mean(maze.D[map_est, true_states]),
        "viterbi_err":     np.mean(maze.D[vit_path, true_states]),
        # expected Manhattan error under the full posterior (uses whole belief)
        "filter_exp_err":  np.mean((beliefs * maze.D[:, true_states].T).sum(axis=1)),
        "p_true":          np.mean(beliefs[idx, true_states]),
        "viterbi_exact":   float(np.array_equal(vit_path, true_states)),
    }


def run_experiments(maze, eps_values, n_trials=200, n_steps=40, seed=2024):
    pi, results = maze.initial_belief(), {}
    for k, eps in enumerate(eps_values):
        B = build_observation_matrix(maze, eps)
        rows, bad = [], 0
        for trial in range(n_trials):
            rng = np.random.default_rng([seed, k, trial])     # reproducible
            true_s, obs = simulate(maze, eps, n_steps, rng)
            beliefs, _, n_bad = forward_filter(pi, maze.T, B, obs)   # no truth
            path, _ = viterbi(pi, maze.T, B, obs)                    # no truth
            assert np.allclose(beliefs.sum(axis=1), 1.0) and (beliefs >= 0).all()
            bad += n_bad
            rows.append(evaluate(maze, true_s, beliefs, path))
        results[eps] = {m: np.array([r[m] for r in rows]) for m in rows[0]}
        results[eps]["inconsistent_steps"] = bad
    return results


def print_report(results, n_trials, n_steps):
    print(f"\nResults: {n_trials} trials x {n_steps} steps per epsilon (mean ± std over trials)\n")
    hdr = (f"{'eps':>5} | {'Filter acc':>12} {'Viterbi acc':>12} | "
           f"{'Filt err':>10} {'Vit err':>10} {'Filt E[err]':>11} | "
           f"{'P(true)':>8} {'Vit exact':>9}")
    print(hdr)
    print("-" * len(hdr))
    for eps, r in results.items():
        f = lambda k: f"{r[k].mean():.3f}±{r[k].std():.2f}"
        print(f"{eps:5.2f} | {f('filter_acc'):>12} {f('viterbi_acc'):>12} | "
              f"{f('filter_err'):>10} {f('viterbi_err'):>10} {f('filter_exp_err'):>11} | "
              f"{r['p_true'].mean():8.3f} {r['viterbi_exact'].mean():9.2f}")
    print("\nacc = fraction of time steps where estimated cell == true cell")
    print("err = mean Manhattan distance (cells) between estimate and truth")
    print("Filt E[err] = expected Manhattan error under the whole posterior")
    print("Vit exact = fraction of trials where the entire path was recovered exactly")
    print("inconsistent filter steps:",
          {e: int(r['inconsistent_steps']) for e, r in results.items()})


def demo_single_run(maze, eps=0.05, n_steps=12, seed=7):
    """Print one trajectory so the filter's behaviour can be inspected."""
    pi, B = maze.initial_belief(), build_observation_matrix(maze, eps)
    true_s, obs = simulate(maze, eps, n_steps, np.random.default_rng(seed))
    beliefs, logZ, _ = forward_filter(pi, maze.T, B, obs)
    path, vlogp = viterbi(pi, maze.T, B, obs)
    print(f"\nSingle run (eps={eps}) | log P(obs) = {logZ:.2f} | best path log P(x,o) = {vlogp:.2f}")
    print(f"{'t':>2} {'true':>7} {'obs NESW':>9} {'filterMAP':>10} {'P(MAP)':>7} {'viterbi':>8}")
    for t in range(n_steps):
        m = beliefs[t].argmax()
        bits = "".join(str((obs[t] >> k) & 1) for k in (3, 2, 1, 0))
        print(f"{t:2d} {str(maze.cells[true_s[t]]):>7} {bits:>9} "
              f"{str(maze.cells[m]):>10} {beliefs[t, m]:7.3f} {str(maze.cells[path[t]]):>8}")


if __name__ == "__main__":
    maze = Maze(MAZE_LAYOUT)
    print(f"Maze: {maze.N} free states, start cells = {[maze.cells[s] for s in maze.start_states]}")
    print("Initial belief:", {maze.cells[s]: 0.25 for s in maze.start_states},
          "sum =", maze.initial_belief().sum())

    demo_single_run(maze)

    EPS_VALUES = [0.00, 0.02, 0.05, 0.10, 0.20]
    N_TRIALS, N_STEPS = 200, 40
    res = run_experiments(maze, EPS_VALUES, N_TRIALS, N_STEPS)
    print_report(res, N_TRIALS, N_STEPS)
