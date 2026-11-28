import random
import sys
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import tkinter as tk
from tkinter import ttk
import matplotlib

if 'ipykernel' in sys.modules:
    print("WARNING: this is a desktop GUI application; it will not render "
          "inside Jupyter/Colab. Run it from a terminal on your own machine.")
    matplotlib.use("Agg")
else:
    matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle, Circle
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, BoundaryNorm, to_rgba

# Section: config.py

UNEXPLORED = -1
FREE = 0
OBSTACLE = 1
SIMILARITY_CODE = {FREE: -1, OBSTACLE: 2, UNEXPLORED: 0}
MIN_GRID_SIZE = 1
MAX_GRID_SIZE = 1000
DEFAULT_GRID_SIZE = 25
OBSTACLE_COVERAGE_TARGET = 0.25

# Field of view is adjustable from the GUI. The window is always centred on
# the robot, so only odd sizes are possible: 1x1, 3x3 or 5x5.
FOV_CHOICES = (1, 3, 5)
FOV_SIZE = 5
FOV_RADIUS = FOV_SIZE // 2


def set_fov(size: int):
    """Change the robot's field of view (1, 3 or 5). Every function below reads
    FOV_RADIUS at call time, so this takes effect immediately."""
    global FOV_SIZE, FOV_RADIUS
    size = max(1, min(5, int(size)))
    if size % 2 == 0:
        size -= 1
    FOV_SIZE = size
    FOV_RADIUS = size // 2


HEADINGS = ["N", "E", "S", "W"]
HEADING_DELTA = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
POS_ERROR_PROB = 0.5
HEADING_ERROR_PROB = 0.5
CANDIDATE_POSITION_OFFSETS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
CANDIDATE_HEADING_OFFSETS = [0, -1, 1]
STEP_INTERVAL_MS_DEFAULT = 200

# Section: environment.py

class Environment:
    def __init__(self, size: int, obstacle_target: float, seed: int = None):
        self.size = max(MIN_GRID_SIZE, min(MAX_GRID_SIZE, int(size)))
        self.obstacle_target = float(obstacle_target)
        self.rng = random.Random(seed)
        self.true_map = np.full((self.size, self.size), FREE, dtype=np.int8)
        self._generate_maze()

    def _generate_maze(self):
        n = self.size
        m = self.true_map

        if n <= 2:
            if n > 0:
                m[0, :] = OBSTACLE
                m[-1, :] = OBSTACLE
                m[:, 0] = OBSTACLE
                m[:, -1] = OBSTACLE
            return

        m[0, :] = OBSTACLE
        m[n - 1, :] = OBSTACLE
        m[:, 0] = OBSTACLE
        m[:, n - 1] = OBSTACLE

        self._recursive_division(1, n - 2, 1, n - 2, depth=0)

        free_cells = np.argwhere(m == FREE)
        if len(free_cells) == 0:
            m[n // 2, n // 2] = FREE

        self._seal_unreachable_pockets()

        target_cells = int(n * n * self.obstacle_target)
        current_cells = int(np.count_nonzero(m == OBSTACLE))
        excess = current_cells - target_cells
        if excess > 0:
            interior_obstacles = [
                (r, c) for r in range(1, n - 1) for c in range(1, n - 1)
                if m[r, c] == OBSTACLE
            ]
            self.rng.shuffle(interior_obstacles)
            for r, c in interior_obstacles[:excess]:
                m[r, c] = FREE

    def _seal_unreachable_pockets(self):
        n = self.size
        m = self.true_map
        free_cells = np.argwhere(m == FREE)
        if len(free_cells) == 0:
            return

        visited = np.zeros((n, n), dtype=bool)
        best_component = []
        for start_r, start_c in free_cells:
            start = (int(start_r), int(start_c))
            if visited[start]:
                continue
            component = []
            queue = deque([start])
            visited[start] = True
            while queue:
                r, c = queue.popleft()
                component.append((r, c))
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n and not visited[rr, cc] and m[rr, cc] == FREE:
                        visited[rr, cc] = True
                        queue.append((rr, cc))
            if len(component) > len(best_component):
                best_component = component

        best_set = set(best_component)
        for r, c in free_cells:
            if (int(r), int(c)) not in best_set:
                m[int(r), int(c)] = OBSTACLE

    def _recursive_division(self, r0, r1, c0, c1, depth):
        m = self.true_map
        height = r1 - r0 + 1
        width = c1 - c0 + 1

        min_region = max(6, self.size // 6)
        if height < min_region or width < min_region:
            return

        current_fraction = np.count_nonzero(m == OBSTACLE) / float(self.size * self.size)
        if current_fraction >= self.obstacle_target:
            return

        if width > height * 1.25:
            horizontal = False
        elif height > width * 1.25:
            horizontal = True
        else:
            horizontal = bool(self.rng.getrandbits(1))

        if horizontal:
            if height < 5:
                return
            wall_row = self.rng.randrange(r0 + 1, r1)
            gap_span = min(2, c1 - c0 + 1)
            gap_col = self.rng.randrange(c0, c1 + 2 - gap_span)
            for c in range(c0, c1 + 1):
                if c < gap_col or c >= gap_col + gap_span:
                    m[wall_row, c] = OBSTACLE
            if self.rng.random() < 0.5:
                self._recursive_division(r0, wall_row - 1, c0, c1, depth + 1)
                self._recursive_division(wall_row + 1, r1, c0, c1, depth + 1)
            else:
                self._recursive_division(wall_row + 1, r1, c0, c1, depth + 1)
                self._recursive_division(r0, wall_row - 1, c0, c1, depth + 1)
        else:
            if width < 5:
                return
            wall_col = self.rng.randrange(c0 + 1, c1)
            gap_span = min(2, r1 - r0 + 1)
            gap_row = self.rng.randrange(r0, r1 + 2 - gap_span)
            for r in range(r0, r1 + 1):
                if r < gap_row or r >= gap_row + gap_span:
                    m[r, wall_col] = OBSTACLE
            if self.rng.random() < 0.5:
                self._recursive_division(r0, r1, c0, wall_col - 1, depth + 1)
                self._recursive_division(r0, r1, wall_col + 1, c1, depth + 1)
            else:
                self._recursive_division(r0, r1, wall_col + 1, c1, depth + 1)
                self._recursive_division(r0, r1, c0, wall_col - 1, depth + 1)

    def is_free(self, r, c):
        if not (0 <= r < self.size and 0 <= c < self.size):
            return False
        return self.true_map[r, c] == FREE

    def random_free_cell(self):
        free_cells = np.argwhere(self.true_map == FREE)
        if len(free_cells) == 0:
            return self.size // 2, self.size // 2
        idx = self.rng.randrange(len(free_cells))
        r, c = free_cells[idx]
        return int(r), int(c)

    def obstacle_fraction(self):
        return float(np.count_nonzero(self.true_map == OBSTACLE)) / (self.size * self.size)

# Section: robot.py

_HEADING_TO_ROT_K = {0: 0, 1: 3, 2: 2, 3: 1}

def extract_robot_frame_window(grid, r, c, heading, radius, oob_value):
    size_r, size_c = grid.shape
    window = np.full((2 * radius + 1, 2 * radius + 1), oob_value, dtype=np.int8)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            rr, cc = r + dr, c + dc
            if 0 <= rr < size_r and 0 <= cc < size_c:
                window[dr + radius, dc + radius] = grid[rr, cc]
    k = _HEADING_TO_ROT_K[heading % 4]
    return np.rot90(window, k)

class Robot:
    def __init__(self, environment, start_pos=None, start_heading=0, rng_seed=None):
        self.env = environment
        self.rng = random.Random(rng_seed)
        if start_pos is None:
            start_pos = environment.random_free_cell()
        self.true_pos = tuple(start_pos)
        self.true_heading = start_heading
        self.odom_pos = tuple(start_pos)
        self.odom_heading = start_heading
        self.corrected_pos = tuple(start_pos)
        self.corrected_heading = start_heading

    def move_true(self, new_pos, new_heading):
        self.true_pos = tuple(new_pos)
        self.true_heading = new_heading % 4

    def compute_odometry_estimate(self):
        r, c = self.true_pos
        heading = self.true_heading
        if self.rng.random() < POS_ERROR_PROB:
            dr, dc = self.rng.choice([(-1, 0), (1, 0), (0, -1), (0, 1)])
            r_est = max(0, min(self.env.size - 1, r + dr))
            c_est = max(0, min(self.env.size - 1, c + dc))
        else:
            r_est, c_est = r, c
        if self.rng.random() < HEADING_ERROR_PROB:
            heading_est = (heading + self.rng.choice([-1, 1])) % 4
        else:
            heading_est = heading
        self.odom_pos = (r_est, c_est)
        self.odom_heading = heading_est
        return self.odom_pos, self.odom_heading

    def sense(self):
        r, c = self.true_pos
        return extract_robot_frame_window(self.env.true_map, r, c, self.true_heading,
                                           FOV_RADIUS, oob_value=OBSTACLE)

# Section: slam.py  (Algorithm 9.2)

@dataclass
class Candidate:
    pos: Tuple[int, int]
    heading: int
    pos_offset: Tuple[int, int]
    heading_offset: int
    expected: np.ndarray
    similarity: int
    m_matrix: np.ndarray
    p_matrix: np.ndarray
    s_matrix: np.ndarray

def to_similarity_code(window: np.ndarray) -> np.ndarray:
    out = np.zeros_like(window, dtype=np.int8)
    out[window == FREE] = SIMILARITY_CODE[FREE]
    out[window == OBSTACLE] = SIMILARITY_CODE[OBSTACLE]
    out[window == UNEXPLORED] = SIMILARITY_CODE[UNEXPLORED]
    return out

def expected(m: np.ndarray, pos: Tuple[int, int], heading: int) -> np.ndarray:
    r, c = pos
    return extract_robot_frame_window(m, r, c, heading, FOV_RADIUS, oob_value=UNEXPLORED)

def similarity(p: np.ndarray, e: np.ndarray):
    p_code = to_similarity_code(p)
    e_code = to_similarity_code(e)
    s_matrix = (p_code * e_code).astype(np.int8)
    return int(s_matrix.sum()), s_matrix

def generate_candidates(odom_pos, odom_heading, grid_size):
    r0, c0 = odom_pos
    for dr, dc in CANDIDATE_POSITION_OFFSETS:
        r = max(0, min(grid_size - 1, r0 + dr))
        c = max(0, min(grid_size - 1, c0 + dc))
        for dh in CANDIDATE_HEADING_OFFSETS:
            heading = (odom_heading + dh) % 4
            yield (r, c), heading, (dr, dc), dh

def update_map(m: np.ndarray, p: np.ndarray, pos: Tuple[int, int], heading: int):
    k = _HEADING_TO_ROT_K[heading % 4]
    world_patch = np.rot90(p, (4 - k) % 4)
    radius = FOV_RADIUS
    size_r, size_c = m.shape
    r0, c0 = pos
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            rr, cc = r0 + dr, c0 + dc
            if 0 <= rr < size_r and 0 <= cc < size_c:
                m[rr, cc] = world_patch[dr + radius, dc + radius]

@dataclass
class SlamStepResult:
    odom_pos: Tuple[int, int]
    odom_heading: int
    perception: np.ndarray
    candidates: List[Candidate]
    best: Candidate
    corrected_pos: Tuple[int, int]
    corrected_heading: int

def slam_step(m: np.ndarray, robot) -> SlamStepResult:
    odom_pos, odom_heading = robot.compute_odometry_estimate()
    p = robot.sense()

    candidates: List[Candidate] = []
    best: Optional[Candidate] = None
    best_any: Optional[Candidate] = None
    for pos, heading, pos_offset, heading_offset in generate_candidates(odom_pos, odom_heading, m.shape[0]):
        e = expected(m, pos, heading)
        s_total, s_matrix = similarity(p, e)
        cand = Candidate(pos=pos, heading=heading, pos_offset=pos_offset, heading_offset=heading_offset,
                          expected=e, similarity=s_total, m_matrix=e, p_matrix=p, s_matrix=s_matrix)
        candidates.append(cand)
        if best_any is None or s_total > best_any.similarity:
            best_any = cand

        if m[pos[0], pos[1]] == OBSTACLE:
            continue
        if best is None or s_total > best.similarity:
            best = cand
    if best is None:
        best = best_any

    update_map(m, p, best.pos, best.heading)
    robot.corrected_pos = best.pos
    robot.corrected_heading = best.heading

    return SlamStepResult(odom_pos=odom_pos, odom_heading=odom_heading, perception=p,
                           candidates=candidates, best=best,
                           corrected_pos=best.pos, corrected_heading=best.heading)

# Section: frontier.py

_DIRS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_DELTA_TO_HEADING = {v: k for k, v in HEADING_DELTA.items()}

def _bfs_to_nearest_frontier(m: np.ndarray, start: Tuple[int, int], traversable) -> Optional[List[Tuple[int, int]]]:
    size_r, size_c = m.shape
    visited = {start}
    parent = {start: None}
    queue = deque([start])

    def is_frontier(cell):
        r, c = cell
        for dr, dc in _DIRS_4:
            rr, cc = r + dr, c + dc
            if 0 <= rr < size_r and 0 <= cc < size_c and m[rr, cc] == UNEXPLORED:
                return True
        return False

    def unexplored_neighbor(cell):
        r, c = cell
        for dr, dc in _DIRS_4:
            rr, cc = r + dr, c + dc
            if 0 <= rr < size_r and 0 <= cc < size_c and m[rr, cc] == UNEXPLORED:
                return (rr, cc)
        return None

    start_frontier_nbr = unexplored_neighbor(start)
    if start_frontier_nbr is not None:
        return [start, start_frontier_nbr]

    while queue:
        cur = queue.popleft()
        r, c = cur
        for dr, dc in _DIRS_4:
            rr, cc = r + dr, c + dc
            nxt = (rr, cc)
            if not (0 <= rr < size_r and 0 <= cc < size_c) or nxt in visited:
                continue
            if not traversable(rr, cc):
                continue
            visited.add(nxt)
            parent[nxt] = cur
            if is_frontier(nxt):
                path = [nxt]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            queue.append(nxt)
    return None

def bfs_nearest_frontier(m: np.ndarray, start: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    return _bfs_to_nearest_frontier(m, start, lambda r, c: m[r, c] == FREE)

def bfs_nearest_frontier_relaxed(m: np.ndarray, confirmed_obstacle: np.ndarray,
                                  start: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    def traversable(r, c):
        if m[r, c] == FREE:
            return True
        return m[r, c] == OBSTACLE and not confirmed_obstacle[r, c]

    return _bfs_to_nearest_frontier(m, start, traversable)

def relocalize_globally(m: np.ndarray, last_perception: np.ndarray, top_k: int = 25):
    from numpy.lib.stride_tricks import sliding_window_view

    radius = FOV_RADIUS
    pad_val = SIMILARITY_CODE[UNEXPLORED]
    sim_code_map = to_similarity_code(m)
    padded = np.pad(sim_code_map, radius, mode="constant", constant_values=pad_val)
    windows = sliding_window_view(padded, (2 * radius + 1, 2 * radius + 1))[
        : m.shape[0], : m.shape[1]
    ]

    p_code = to_similarity_code(last_perception).astype(np.int32)
    free_mask = (m == FREE)
    free_rc = np.argwhere(free_mask)

    scored = []
    for heading in range(4):
        k = _HEADING_TO_ROT_K[heading % 4]
        rotated = np.rot90(windows, k, axes=(2, 3))
        s_all = (rotated.astype(np.int32) * p_code).sum(axis=(2, 3))
        s_free = s_all[free_mask]
        for (r, c), s in zip(free_rc, s_free):
            scored.append((int(s), (int(r), int(c)), heading))

    scored.sort(key=lambda x: -x[0])
    return [(pos, heading) for _, pos, heading in scored[:top_k]]

def blind_probe_towards_nearest_unexplored(m: np.ndarray, corrected_pos: Tuple[int, int]):
    unexplored_cells = np.argwhere(m == UNEXPLORED)
    if len(unexplored_cells) == 0:
        return None
    r0, c0 = corrected_pos
    dists = np.abs(unexplored_cells[:, 0] - r0) + np.abs(unexplored_cells[:, 1] - c0)
    tr, tc = unexplored_cells[int(np.argmin(dists))]
    dr_sign = 1 if tr > r0 else (-1 if tr < r0 else 0)
    dc_sign = 1 if tc > c0 else (-1 if tc < c0 else 0)
    size_r, size_c = m.shape

    candidates = []
    if abs(tr - r0) >= abs(tc - c0):
        if dr_sign != 0:
            candidates.append((dr_sign, 0))
        if dc_sign != 0:
            candidates.append((0, dc_sign))
    else:
        if dc_sign != 0:
            candidates.append((0, dc_sign))
        if dr_sign != 0:
            candidates.append((dr_sign, 0))

    for dr, dc in candidates:
        rr, cc = r0 + dr, c0 + dc
        if 0 <= rr < size_r and 0 <= cc < size_c:
            heading = _DELTA_TO_HEADING.get((dr, dc))
            if heading is not None:
                return (rr, cc), heading
    return None

def next_move_towards(path: List[Tuple[int, int]]) -> Optional[Tuple[Tuple[int, int], int]]:
    if path is None or len(path) < 2:
        return None
    r0, c0 = path[0]
    r1, c1 = path[1]
    heading = _DELTA_TO_HEADING.get((r1 - r0, c1 - c0))
    if heading is None:
        return None
    return (r1, c1), heading

# Section: design system & GUI
# Light, clean palette: reads well on screen and when pasted into a Word report.

PALETTE = {
    "bg":             "#eef3f9",
    "panel":          "#ffffff",
    "panel_alt":      "#f3f7fc",
    "border":         "#c9d6e6",
    "header":         "#12355b",
    "header_text":    "#ffffff",
    "header_muted":   "#b9d3ee",
    "text":           "#12263f",
    "muted":          "#5f738c",
    "accent":         "#0f8b8d",
    "accent_dark":    "#0b6b6d",
    "danger":         "#d64550",
    "success":        "#2a9d5c",
    "warning":        "#e98a15",
    "map_unexplored": "#c7d3e3",
    "map_free":       "#fdfefe",
    "map_obstacle":   "#1b2a41",
    "wall_edge":      "#0e1a2b",
    "true_wall":      "#e5383b",
    "true_pose":      "#1d5fd6",
    "corrected_pose": "#f07f13",
    "odom_path":      "#7b4fd1",
    "start":          "#2a9d5c",
}
FONT = "Segoe UI"

# (dx, dy) in plot coordinates (x = column, y = row; north is up = -row)
HEADING_ARROW = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}

POS_OFFSET_LABELS = {
    (0, 0): "Intended pos", (-1, 0): "Up one", (1, 0): "Down one",
    (0, -1): "Left one", (0, 1): "Right one",
}
# Column labels of the similarity table (display text only). Note: in the simulator
# a heading candidate is one compass step (N/E/S/W), i.e. a 90 degree turn; the
# label below follows the assignment wording (15 degrees) and does not change the logic.
HEADING_OFFSET_LABELS = {0: "Straight", 1: "15\u00B0 CW", -1: "15\u00B0 CCW"}
HEADING_OFFSET_ORDER = [0, 1, -1]
POS_OFFSET_ORDER = list(CANDIDATE_POSITION_OFFSETS)

MAX_SIZE_FOR_CELL_LABELS = 30

# Minimum height (pixels) of the main working area. Kept small so the window fits an
# ordinary laptop screen with no scrollbar; the maps simply stretch to use extra height.
# (A scrollbar still appears automatically if a very small window truly cannot fit it.)
MAIN_AREA_MIN_HEIGHT = 380


def boundary_segments(obst: np.ndarray):
    """Line segments along the outer edges of every obstacle block."""
    n_r, n_c = obst.shape
    top    = obst & np.vstack([np.ones((1, n_c), bool), ~obst[:-1, :]])
    bottom = obst & np.vstack([~obst[1:, :], np.ones((1, n_c), bool)])
    left   = obst & np.hstack([np.ones((n_r, 1), bool), ~obst[:, :-1]])
    right  = obst & np.hstack([~obst[:, 1:], np.ones((n_r, 1), bool)])
    segs = []
    for r, c in np.argwhere(top):
        segs.append([(c - 0.5, r - 0.5), (c + 0.5, r - 0.5)])
    for r, c in np.argwhere(bottom):
        segs.append([(c - 0.5, r + 0.5), (c + 0.5, r + 0.5)])
    for r, c in np.argwhere(left):
        segs.append([(c - 0.5, r - 0.5), (c - 0.5, r + 0.5)])
    for r, c in np.argwhere(right):
        segs.append([(c + 0.5, r - 0.5), (c + 0.5, r + 0.5)])
    return segs


# A run that makes no new discovery for this many consecutive ticks is declared
# "stalled" (robot lost) instead of looping forever: limit = PER_ROW * grid size + BASE.
STALL_PER_ROW = 8
STALL_BASE = 100


class SimCore:
    """Exploration + SLAM logic with NO GUI code. The window (SlamApp) and any
    headless test run exactly this code, so what is measured is what is shown.

    Motion model (honest version): the robot plans in the frame of its CORRECTED
    (believed) pose and commands a relative move (dr, dc). The TRUE robot executes
    that same relative move from its TRUE position. If the cell it really reaches is
    a wall, that is a collision. So a wrong pose estimate really sends the robot
    somewhere else, and the belief map pays for it. (The old version teleported the
    true robot onto the believed cell, so pose errors could never hurt it.)"""

    # ---------------------------------------------------------------- state
    def _sim_reset(self):
        n = self.env.size
        self.robot = Robot(self.env)
        self.m = np.full((n, n), UNEXPLORED, dtype=np.int8)
        self.confirmed_obstacle = np.zeros((n, n), dtype=bool)
        self.initial_scan_done = False
        self.robot.corrected_pos = self.robot.true_pos
        self.robot.corrected_heading = self.robot.true_heading
        self.step_count = 0
        self.collision_count = 0
        self.last_result = None
        self.pose_samples = 0          # SLAM steps taken
        self.pose_hits = 0             # steps where corrected position == true position
        self.sim_finished = False
        self.end_reason = None         # "complete" or "stalled"
        self.stall_ticks = 0
        self.best_unexplored = n * n
        self.path_true = [self.robot.true_pos]
        self.path_odom = [self.robot.odom_pos]
        self.path_corrected = [self.robot.corrected_pos]

    # ------------------------------------------------------------- helpers
    def _has_frontier(self):
        """True if any known-free cell still touches an unexplored cell."""
        free = (self.m == FREE)
        unexp = (self.m == UNEXPLORED)
        touch = np.zeros_like(unexp)
        touch[1:, :] |= unexp[:-1, :]
        touch[:-1, :] |= unexp[1:, :]
        touch[:, 1:] |= unexp[:, :-1]
        touch[:, :-1] |= unexp[:, 1:]
        return bool((free & touch).any())

    def _finish(self, reason):
        self.sim_finished = True
        self.end_reason = reason

    def _check_end(self):
        """End the run when nothing is left to explore, or when it stops making progress."""
        if self.sim_finished:
            return
        if not self._has_frontier():
            self._finish("complete")      # no frontier left in the robot's own map
            return
        unexplored = int((self.m == UNEXPLORED).sum())
        if unexplored < self.best_unexplored:
            self.best_unexplored = unexplored
            self.stall_ticks = 0
        else:
            self.stall_ticks += 1
            if self.stall_ticks > STALL_PER_ROW * self.env.size + STALL_BASE:
                self._finish("stalled")   # robot is lost: no new cell for a long time

    def _compute_metrics(self):
        truth, slam = self.env.true_map, self.m
        comparable = (truth != UNEXPLORED) & (slam != UNEXPLORED)
        n_comp = int(comparable.sum())
        n_match = int((comparable & (truth == slam)).sum())
        agreement = 100.0 * n_match / max(1, n_comp)          # over cells known in both maps
        return {
            "n_comparable": n_comp,
            "n_match": n_match,
            "n_mismatch": n_comp - n_match,
            "agreement_pct": agreement,
            "mismatch_pct": 100.0 - agreement,
            "explored_pct": 100.0 * int((slam != UNEXPLORED).sum()) / slam.size,
            # unexplored cells count as wrong here, so an unfinished map cannot look perfect
            "map_acc_pct": 100.0 * int((truth == slam).sum()) / truth.size,
            "pose_pct": 100.0 * self.pose_hits / max(1, self.pose_samples),
            "status": "Finished" if self.end_reason == "complete" else "Stalled",
        }

    # ---------------------------------------------------------------- tick
    def _sim_tick(self):
        """Advance the simulation by one tick. Returns 'idle', 'scan', 'collision' or 'moved'."""
        if self.sim_finished:
            return "idle"

        if not self.initial_scan_done:
            update_map(self.m, self.robot.sense(), self.robot.corrected_pos,
                       self.robot.corrected_heading)
            self.initial_scan_done = True
            self._check_end()
            return "scan"

        path = bfs_nearest_frontier(self.m, self.robot.corrected_pos)
        if path is None or len(path) < 2:
            path = bfs_nearest_frontier_relaxed(self.m, self.confirmed_obstacle,
                                                self.robot.corrected_pos)

        if (path is None or len(path) < 2) and self.last_result is not None:
            for new_pos, new_heading in relocalize_globally(self.m, self.last_result.perception):
                candidate_path = bfs_nearest_frontier(self.m, new_pos)
                if candidate_path is None or len(candidate_path) < 2:
                    candidate_path = bfs_nearest_frontier_relaxed(
                        self.m, self.confirmed_obstacle, new_pos)
                if candidate_path is not None and len(candidate_path) >= 2:
                    self.robot.corrected_pos = new_pos
                    self.robot.corrected_heading = new_heading
                    path = candidate_path
                    break

        nxt = None
        if path is not None and len(path) >= 2:
            nxt = next_move_towards(path)

        if nxt is None:
            nxt = blind_probe_towards_nearest_unexplored(self.m, self.robot.corrected_pos)
            # never keep bumping into a wall the robot has already physically hit
            if nxt is not None and self.confirmed_obstacle[nxt[0][0], nxt[0][1]]:
                nxt = None

        if nxt is None:
            self._finish("complete" if not (self.m == UNEXPLORED).any() else "stalled")
            return "idle"

        (nr, nc), heading = nxt
        cr, cc = self.robot.corrected_pos          # where the robot BELIEVES it is
        tr, tc = self.robot.true_pos               # where it REALLY is
        target = (tr + (nr - cr), tc + (nc - cc))  # same relative move, applied to the truth

        if not self.env.is_free(target[0], target[1]):
            # Real collision. The robot only knows the cell it believed it was moving into.
            self.m[nr, nc] = OBSTACLE
            self.confirmed_obstacle[nr, nc] = True
            self.collision_count += 1
            event = "collision"
        else:
            if self.m[nr, nc] == OBSTACLE:
                self.m[nr, nc] = FREE
                self.confirmed_obstacle[nr, nc] = False
            self.robot.move_true(target, heading)
            self.last_result = slam_step(self.m, self.robot)
            self.step_count += 1
            self.pose_samples += 1
            if self.robot.corrected_pos == self.robot.true_pos:
                self.pose_hits += 1
            self.path_true.append(self.robot.true_pos)
            self.path_odom.append(self.last_result.odom_pos)
            self.path_corrected.append(self.robot.corrected_pos)
            event = "moved"

        self._check_end()
        return event


class SlamApp(SimCore):
    def __init__(self, root):
        self.root = root
        self.P = PALETTE
        self.root.title("SLAM Simulator \u2014 Algorithm 9.2")
        self.root.configure(bg=self.P["bg"])
        self._configure_ttk()

        self.running = False
        self.step_count = 0
        self.collision_count = 0
        self.last_result = None
        self.path_true, self.path_odom, self.path_corrected = [], [], []
        self.comparison_shown = False
        self.results_table_shown = False

        # Aggregate results log: one row per completed run.
        self.results_log = []

        self._build_scroll_container()
        self._build_header()
        self._build_main_area()
        self._new_environment()

    def _configure_ttk(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        P = self.P
        style.configure("Horizontal.TProgressbar", troughcolor=P["border"],
                        background=P["accent"], bordercolor=P["border"],
                        lightcolor=P["accent"], darkcolor=P["accent"], thickness=14)
        style.configure("Vertical.TScrollbar", background=P["border"],
                        troughcolor=P["bg"], bordercolor=P["bg"], arrowcolor=P["muted"])
        style.configure("Horizontal.TScrollbar", background=P["border"],
                        troughcolor=P["bg"], bordercolor=P["bg"], arrowcolor=P["muted"])

    # ------------------------------------------------------------------
    # Scrollable container: guarantees every widget is reachable even on
    # small screens.
    # ------------------------------------------------------------------
    def _build_scroll_container(self):
        P = self.P
        container = tk.Frame(self.root, bg=P["bg"])
        container.pack(fill=tk.BOTH, expand=True)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        self._scroll_container = container
        self._scroll_canvas = tk.Canvas(container, bg=P["bg"], highlightthickness=0)
        self._vbar = ttk.Scrollbar(container, orient="vertical",
                                   command=self._scroll_canvas.yview)
        self._hbar = ttk.Scrollbar(container, orient="horizontal",
                                   command=self._scroll_canvas.xview)
        self._scroll_canvas.configure(yscrollcommand=self._vbar.set,
                                      xscrollcommand=self._hbar.set)
        self._scroll_canvas.grid(row=0, column=0, sticky="nsew")
        self._vbar.grid(row=0, column=1, sticky="ns")
        self._hbar.grid(row=1, column=0, sticky="ew")
        self._vbar_shown = True
        self._hbar_shown = True

        self.content = tk.Frame(self._scroll_canvas, bg=P["bg"])
        self._content_id = self._scroll_canvas.create_window(
            (0, 0), window=self.content, anchor="nw")

        self.content.bind("<Configure>", lambda e: self._fit_content())
        self._scroll_canvas.bind("<Configure>", lambda e: self._fit_content())
        container.bind("<Configure>", lambda e: self._fit_content())

        # Mouse-wheel scrolling (Windows/macOS use <MouseWheel>, Linux uses Button-4/5)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel)
        self.root.bind_all("<Button-4>", self._on_mousewheel)
        self.root.bind_all("<Button-5>", self._on_mousewheel)
        self.root.bind_all("<Shift-MouseWheel>", self._on_shift_mousewheel)

    def _fit_content(self):
        """Stretch the content to the window. A scrollbar is shown ONLY when the
        content really cannot fit; otherwise it is hidden and takes no space."""
        cont_w = self._scroll_container.winfo_width()
        cont_h = self._scroll_container.winfo_height()
        req_w = self.content.winfo_reqwidth()
        req_h = self.content.winfo_reqheight()
        bar = max(self._vbar.winfo_reqwidth(), 12)

        need_v = req_h > cont_h
        need_h = req_w > cont_w - (bar if need_v else 0)
        need_v = req_h > cont_h - (bar if need_h else 0)

        if need_v != self._vbar_shown:
            (self._vbar.grid if need_v else self._vbar.grid_remove)()
            self._vbar_shown = need_v
        if need_h != self._hbar_shown:
            (self._hbar.grid if need_h else self._hbar.grid_remove)()
            self._hbar_shown = need_h

        avail_w = cont_w - (bar if need_v else 0)
        avail_h = cont_h - (bar if need_h else 0)
        w = max(avail_w, req_w)
        h = max(avail_h, req_h)
        self._scroll_canvas.itemconfigure(self._content_id, width=w, height=h)
        self._scroll_canvas.configure(scrollregion=(0, 0, w, h))

    def _on_mousewheel(self, event):
        if getattr(event, "num", None) == 4:
            step = -1
        elif getattr(event, "num", None) == 5:
            step = 1
        else:
            step = -1 if event.delta > 0 else 1
        self._scroll_canvas.yview_scroll(step * 2, "units")

    def _on_shift_mousewheel(self, event):
        step = -1 if event.delta > 0 else 1
        self._scroll_canvas.xview_scroll(step * 2, "units")

    # ------------------------------------------------------------------

    def _build_header(self):
        P = self.P
        header = tk.Frame(self.content, bg=P["header"])
        header.pack(side=tk.TOP, fill=tk.X, padx=12, pady=(6, 4))
        row = tk.Frame(header, bg=P["header"])
        row.pack(pady=5)
        tk.Label(row, text="\U0001F9ED  Simultaneous Localization and Mapping (SLAM)",
                 bg=P["header"], fg=P["header_text"],
                 font=(FONT, 13, "bold")).pack(side=tk.LEFT)
        tk.Label(row,
                 text="   \u00B7   Grid-based exploration & map building using a frontier algorithm \u00B7 Algorithm 9.2",
                 bg=P["header"], fg=P["header_muted"], font=(FONT, 9)).pack(side=tk.LEFT)

    def _build_main_area(self):
        P = self.P
        main = tk.Frame(self.content, bg=P["bg"])
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 6))

        main.grid_columnconfigure(0, weight=4, minsize=500)
        main.grid_columnconfigure(1, weight=5, minsize=560)
        main.grid_rowconfigure(0, weight=1, minsize=MAIN_AREA_MIN_HEIGHT)

        try:
            self.root.state("zoomed")
        except tk.TclError:
            # not Windows: size the window to the screen instead
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            self.root.geometry(f"{min(1360, sw - 40)}x{min(860, sh - 90)}+20+20")
        self.root.minsize(1000, 600)

        self._build_left_column(main)
        self._build_right_results(main)

    # ------------------------------------------------------------------
    # LEFT COLUMN: live map on top, adjustable parameters at the bottom
    # ------------------------------------------------------------------
    def _build_left_column(self, parent):
        P = self.P
        left = tk.Frame(parent, bg=P["bg"])
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        # Bottom blocks are packed first so they always keep their space.
        self._build_parameters_panel(left)
        self._build_legend(left)
        self._build_live_map(left)

    def _build_live_map(self, parent):
        P = self.P
        card = tk.Frame(parent, bg=P["panel"],
                        highlightbackground=P["border"], highlightthickness=1)
        card.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        header = tk.Frame(card, bg=P["panel"])
        header.pack(side=tk.TOP, fill=tk.X, padx=12, pady=(5, 2))
        tk.Label(header, text="Live Map", bg=P["panel"], fg=P["text"],
                 font=(FONT, 12, "bold")).pack(side=tk.LEFT)
        badge_row = tk.Frame(header, bg=P["panel"])
        badge_row.pack(side=tk.RIGHT)
        self.badge_steps = self._make_badge(badge_row, "Steps: 0", P["accent"])
        self.badge_collisions = self._make_badge(badge_row, "Collisions: 0", P["warning"])

        prog_strip = tk.Frame(card, bg=P["panel"])
        prog_strip.pack(side=tk.TOP, fill=tk.X, padx=12, pady=(0, 2))
        self.progress = ttk.Progressbar(prog_strip, orient="horizontal",
                                        mode="determinate",
                                        style="Horizontal.TProgressbar")
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.progress_caption = tk.Label(prog_strip, text="0.0% explored",
                                         bg=P["panel"], fg=P["muted"], font=(FONT, 10),
                                         width=22, anchor="e")
        self.progress_caption.pack(side=tk.RIGHT)

        self.map_fig, self.map_ax = plt.subplots(figsize=(5.4, 5.4))
        self.map_fig.patch.set_facecolor(P["panel"])
        self.map_ax.set_facecolor(P["map_unexplored"])
        self.map_canvas = FigureCanvasTkAgg(self.map_fig, master=card)
        self.map_canvas.get_tk_widget().config(width=200, height=200)
        self.map_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True,
                                             padx=6, pady=(0, 4))

    def _build_legend(self, parent):
        P = self.P
        legend = tk.Frame(parent, bg=P["panel"],
                          highlightbackground=P["border"], highlightthickness=1)
        legend.pack(side=tk.BOTTOM, fill=tk.X, pady=(5, 0))

        def chip(row, kind, color, text):
            cv = tk.Canvas(row, width=24, height=16, highlightthickness=0, bg=P["panel"])
            if kind == "box":
                cv.create_rectangle(3, 2, 21, 14, fill=color, outline=P["border"])
            elif kind == "line":
                cv.create_line(1, 8, 23, 8, fill=color, width=3)
            elif kind == "dotline":
                cv.create_line(1, 8, 23, 8, fill=color, width=3, dash=(2, 2))
            elif kind == "robot":
                cv.create_oval(4, 1, 20, 15, fill=color, outline="#12263f")
                cv.create_oval(12, 3, 17, 8, fill="white", outline="")
            elif kind == "ring":
                cv.create_oval(3, 0, 21, 16, outline=color, width=2, dash=(3, 2))
            elif kind == "dot":
                cv.create_oval(7, 4, 17, 14, fill=color, outline="white")
            cv.pack(side=tk.LEFT, padx=(0, 4))
            tk.Label(row, text=text, bg=P["panel"], fg=P["muted"],
                     font=(FONT, 9)).pack(side=tk.LEFT, padx=(0, 14))

        row1 = tk.Frame(legend, bg=P["panel"])
        row1.pack(side=tk.TOP, anchor="w", padx=12, pady=(3, 0))
        chip(row1, "box", P["map_unexplored"], "Unexplored (-1)")
        chip(row1, "box", P["map_free"], "Free (0)")
        chip(row1, "box", P["map_obstacle"], "Obstacle (1)")
        chip(row1, "dotline", P["true_wall"], "Ground-truth wall")

        row2 = tk.Frame(legend, bg=P["panel"])
        row2.pack(side=tk.TOP, anchor="w", padx=12, pady=(0, 3))
        chip(row2, "line", P["true_pose"], "True path")
        chip(row2, "robot", P["true_pose"], "True robot")
        chip(row2, "ring", P["corrected_pose"], "SLAM-corrected robot")
        chip(row2, "dot", P["start"], "Start")

    def _build_parameters_panel(self, parent):
        P = self.P
        panel = tk.Frame(parent, bg=P["panel"],
                         highlightbackground=P["border"], highlightthickness=1)
        panel.pack(side=tk.BOTTOM, fill=tk.X, pady=(5, 0))
        panel.grid_columnconfigure(0, weight=1, uniform="params")
        panel.grid_columnconfigure(1, weight=1, uniform="params")

        tk.Label(panel, text="PARAMETERS", bg=P["panel"], fg=P["accent_dark"],
                 font=(FONT, 10, "bold")).grid(row=0, column=0, columnspan=2,
                                               sticky="w", padx=14, pady=(4, 0))

        self.grid_size_var = tk.IntVar(value=DEFAULT_GRID_SIZE)
        self.coverage_var = tk.IntVar(value=int(OBSTACLE_COVERAGE_TARGET * 100))
        self.speed_var = tk.IntVar(value=STEP_INTERVAL_MS_DEFAULT)
        self.fov_var = tk.IntVar(value=FOV_SIZE)

        def slider(row, col, title, var, lo, hi):
            cell = tk.Frame(panel, bg=P["panel"])
            cell.grid(row=row, column=col, sticky="ew", padx=14, pady=(1, 1))
            top = tk.Frame(cell, bg=P["panel"])        # name on the left, live value on the right
            top.pack(fill=tk.X)
            tk.Label(top, text=title, bg=P["panel"], fg=P["muted"],
                     font=(FONT, 9, "bold")).pack(side=tk.LEFT)
            value_lbl = tk.Label(top, text=str(var.get()), bg=P["panel"], fg=P["accent_dark"],
                                 font=(FONT, 10, "bold"))
            value_lbl.pack(side=tk.RIGHT)
            var.trace_add("write", lambda *_: value_lbl.config(text=str(var.get())))
            tk.Scale(cell, from_=lo, to=hi, orient=tk.HORIZONTAL, variable=var,
                     showvalue=False, bg=P["panel"], fg=P["text"], width=12, sliderlength=22,
                     troughcolor=P["border"], highlightthickness=0, bd=0,
                     activebackground=P["accent"], font=(FONT, 9)).pack(fill=tk.X)

        slider(1, 0, "GRID SIZE", self.grid_size_var, 5, 100)
        slider(1, 1, "OBSTACLE COVERAGE  (%)", self.coverage_var, 5, 60)
        slider(2, 0, "ANIMATION SPEED  (ms / step)", self.speed_var, 20, 1000)

        # Field-of-view selector (1x1, 3x3, 5x5)
        fov_cell = tk.Frame(panel, bg=P["panel"])
        fov_cell.grid(row=2, column=1, sticky="ew", padx=14, pady=(1, 1))
        tk.Label(fov_cell, text="ROBOT FIELD OF VIEW", bg=P["panel"], fg=P["muted"],
                 font=(FONT, 9, "bold")).pack(anchor="w")
        seg = tk.Frame(fov_cell, bg=P["panel"])
        seg.pack(fill=tk.X, pady=(2, 0))
        self.fov_buttons = {}
        for v in FOV_CHOICES:
            rb = tk.Radiobutton(seg, text=f"{v} \u00D7 {v}", variable=self.fov_var, value=v,
                                indicatoron=0, command=self._on_fov_change,
                                bg=P["panel_alt"], fg=P["text"], selectcolor=P["accent"],
                                activebackground=P["border"], activeforeground=P["text"],
                                font=(FONT, 10, "bold"), relief="flat", bd=0,
                                padx=10, pady=3, highlightthickness=1,
                                highlightbackground=P["border"], cursor="hand2")
            rb.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.fov_buttons[v] = rb
        self._refresh_fov_buttons()

        tk.Label(panel,
                 text="Grid size & obstacle coverage apply on \u21BB New Environment \u00B7 "
                      "changing the field of view restarts the robot on the same map",
                 bg=P["panel"], fg=P["muted"], font=(FONT, 8), wraplength=620,
                 justify="left").grid(row=3, column=0, columnspan=2, sticky="w",
                                      padx=14, pady=(1, 2))

        btn_row = tk.Frame(panel, bg=P["panel"])
        btn_row.grid(row=4, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 6))
        for i in range(3):
            btn_row.grid_columnconfigure(i, weight=1, uniform="btn")
        self._make_button(btn_row, "\u21BB  New Environment", P["panel_alt"], P["text"],
                          border=P["border"], command=self._new_environment).grid(
                              row=0, column=0, sticky="ew", padx=(0, 4))
        self._make_button(btn_row, "\u27F3  Reset Robot", P["panel_alt"], P["text"],
                          border=P["border"], command=self._reset_robot_same_env).grid(
                              row=0, column=1, sticky="ew", padx=4)
        self.start_pause_btn = self._make_button(btn_row, "\u25B6  Play SLAM", P["success"],
                                                 "white", command=self._toggle_run)
        self.start_pause_btn.grid(row=0, column=2, sticky="ew", padx=(4, 0))

    def _refresh_fov_buttons(self):
        P = self.P
        for v, rb in self.fov_buttons.items():
            rb.config(fg="white" if self.fov_var.get() == v else P["text"])

    def _on_fov_change(self):
        set_fov(self.fov_var.get())
        self._refresh_fov_buttons()
        self._reset_robot_same_env()

    def _make_button(self, parent, text, bg, fg, command, border=None):
        btn = tk.Button(parent, text=text, bg=bg, fg=fg, activebackground=bg,
                        activeforeground=fg, font=(FONT, 10, "bold"), relief="flat",
                        bd=0, padx=8, pady=4, command=command, cursor="hand2")
        if border:
            btn.configure(highlightbackground=border, highlightthickness=1)
        return btn

    def _make_badge(self, parent, text, color):
        lbl = tk.Label(parent, text=text, bg=color, fg="white",
                       font=(FONT, 9, "bold"), padx=10, pady=2)
        lbl.pack(side=tk.LEFT, padx=(6, 0))
        return lbl

    # ------------------------------------------------------------------
    # RIGHT COLUMN: SLAM stats, SLAM map, matrices, similarity table
    # ------------------------------------------------------------------
    def _build_right_results(self, parent):
        P = self.P
        outer = tk.Frame(parent, bg=P["panel"],
                         highlightbackground=P["border"], highlightthickness=1)
        outer.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        # ---- Titles (top) ----
        title_row = tk.Frame(outer, bg=P["panel"])
        title_row.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(5, 0))
        tk.Label(title_row, text="SLAM Results", bg=P["panel"], fg=P["text"],
                 font=(FONT, 12, "bold")).pack(side=tk.LEFT)
        tk.Label(title_row, text="   Corrected map built from exploration", bg=P["panel"],
                 fg=P["muted"], font=(FONT, 9)).pack(side=tk.LEFT, pady=(3, 0))

        # ---- Bottom blocks are packed FIRST so they always get their space ----
        table_section = tk.Frame(outer, bg=P["panel"])
        table_section.pack(side=tk.BOTTOM, fill=tk.X, padx=14, pady=(2, 6))

        table_title = tk.Frame(table_section, bg=P["panel"])
        table_title.pack(fill=tk.X, pady=(0, 2))
        tk.Label(table_title, text="Similarity S \u00B7 15 Candidates",
                 bg=P["panel"], fg=P["accent_dark"],
                 font=(FONT, 10, "bold")).pack(side=tk.LEFT)
        tk.Label(table_title, text="   Position and heading candidates (green = chosen)",
                 bg=P["panel"], fg=P["muted"], font=(FONT, 8)).pack(side=tk.LEFT, pady=(2, 0))

        self.table_frame = tk.Frame(table_section, bg=P["panel"])
        self.table_frame.pack(fill=tk.X)
        self._build_similarity_table_widgets()

        matrices_section = tk.Frame(outer, bg=P["panel"])
        matrices_section.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=14, pady=(0, 0))

        tk.Label(matrices_section, text="How the robot corrects its pose",
                 bg=P["panel"], fg=P["accent_dark"],
                 font=(FONT, 10, "bold")).pack(anchor="w")
        tk.Label(matrices_section,
                 text="Expected window (belief map)  \u00B7  Perception (sensor)  \u00B7  Match score",
                 bg=P["panel"], fg=P["muted"], font=(FONT, 8)).pack(anchor="w", pady=(0, 0))

        self.matrices_fig, self.matrices_axes = plt.subplots(1, 3, figsize=(5.2, 1.9))
        self.matrices_fig.patch.set_facecolor(P["panel"])
        self.matrices_canvas = FigureCanvasTkAgg(self.matrices_fig, master=matrices_section)
        self.matrices_canvas.get_tk_widget().config(width=200, height=132)
        self.matrices_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        tk.Frame(outer, bg=P["border"], height=1).pack(
            side=tk.BOTTOM, fill=tk.X, padx=14, pady=1)

        # ---- SLAM stats cards (top, under the titles) ----
        self._build_stats_cards(outer)

        # ---- SLAM map takes whatever height is left over ----
        map_frame = tk.Frame(outer, bg=P["panel"])
        map_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(0, 2))

        self.maps_fig, self.maps_axes = plt.subplots(figsize=(5.0, 3.2))
        self.maps_fig.patch.set_facecolor(P["panel"])
        self.maps_canvas = FigureCanvasTkAgg(self.maps_fig, master=map_frame)
        self.maps_canvas.get_tk_widget().config(width=160, height=110)
        self.maps_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _build_stats_cards(self, parent):
        P = self.P
        stats = tk.Frame(parent, bg=P["panel"])
        stats.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(0, 3))
        stats.grid_columnconfigure(0, weight=1)
        stats.grid_columnconfigure(1, weight=1)

        tk.Label(stats, text="SLAM STATS", bg=P["panel"], fg=P["accent_dark"],
                 font=(FONT, 10, "bold")).grid(row=0, column=0, columnspan=2,
                                               sticky="w", pady=(0, 0))

        items = [("coverage", "Obstacle coverage", P["accent"]),
                 ("true", "True pose", P["true_pose"]),
                 ("odom", "Odometry estimate", P["odom_path"]),
                 ("corrected", "SLAM-corrected pose", P["corrected_pose"])]
        self.stats_rows = {}
        for i, (key, label, color) in enumerate(items):
            r, c = 1 + i // 2, i % 2
            card = tk.Frame(stats, bg=P["panel_alt"],
                            highlightbackground=P["border"], highlightthickness=1)
            card.grid(row=r, column=c, sticky="nsew", pady=2,
                      padx=(0, 4) if c == 0 else (4, 0))
            tk.Frame(card, bg=color, width=5).pack(side=tk.LEFT, fill=tk.Y)
            inner = tk.Frame(card, bg=P["panel_alt"])
            inner.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=3)
            # name on the left, live value on the right (one line = shorter card)
            tk.Label(inner, text=label, bg=P["panel_alt"], fg=P["muted"],
                     font=(FONT, 9), anchor="w").pack(side=tk.LEFT)
            val = tk.StringVar(value="-")
            tk.Label(inner, textvariable=val, bg=P["panel_alt"], fg=P["text"],
                     font=(FONT, 10, "bold"), anchor="e",
                     justify="right").pack(side=tk.RIGHT)
            self.stats_rows[key] = val

    def _build_similarity_table_widgets(self):
        P = self.P
        self.table_labels = {}
        header_font = (FONT, 9, "bold")
        cell_font = (FONT, 9)

        for col in range(4):
            self.table_frame.grid_columnconfigure(col, weight=1, uniform="simcol")

        tk.Label(self.table_frame, text="Pos \\ Head", bg=P["accent"],
                 fg="white", font=header_font, padx=4, pady=1).grid(
                     row=0, column=0, padx=1, pady=1, sticky="nsew")
        for j, dh in enumerate(HEADING_OFFSET_ORDER):
            tk.Label(self.table_frame, text=HEADING_OFFSET_LABELS[dh],
                     bg=P["accent"], fg="white", font=header_font,
                     padx=4, pady=1).grid(row=0, column=j + 1, padx=1, pady=1, sticky="nsew")

        for i, offset in enumerate(POS_OFFSET_ORDER):
            row_bg = P["panel"] if i % 2 == 0 else P["panel_alt"]
            tk.Label(self.table_frame, text=POS_OFFSET_LABELS[offset],
                     bg=row_bg, fg=P["muted"], font=cell_font, anchor="w",
                     padx=6, pady=0).grid(row=i + 1, column=0, padx=1, pady=1, sticky="nsew")
            for j, dh in enumerate(HEADING_OFFSET_ORDER):
                lbl = tk.Label(self.table_frame, text="-", bg=row_bg,
                               fg=P["text"], font=cell_font, padx=4, pady=0)
                lbl.grid(row=i + 1, column=j + 1, padx=1, pady=1, sticky="nsew")
                self.table_labels[(offset, dh, "base_bg")] = row_bg
                self.table_labels[(offset, dh)] = lbl

    # ------------------------------------------------------------------
    # Simulation control
    # ------------------------------------------------------------------
    def _new_environment(self):
        self._pause()
        size = max(MIN_GRID_SIZE, min(MAX_GRID_SIZE, int(self.grid_size_var.get())))
        target = max(0.05, min(0.60, self.coverage_var.get() / 100.0))
        self.env = Environment(size=size, obstacle_target=target)
        self._reset_robot_same_env()

    def _reset_robot_same_env(self):
        self._pause()
        self._sim_reset()
        self.comparison_shown = False
        self.results_table_shown = False
        self._redraw_map()
        self._redraw_live_maps()
        self._redraw_matrices()
        self._redraw_table()
        self._update_status()

    def _toggle_run(self):
        if self.running:
            self._pause()
        elif self.sim_finished:
            return          # run is over: press Reset Robot or New Environment first
        else:
            self.running = True
            self.start_pause_btn.config(text="\u23F8  Pause SLAM", bg=self.P["warning"],
                                        activebackground=self.P["warning"])
            self._loop()

    def _pause(self):
        self.running = False
        if hasattr(self, "start_pause_btn"):
            self.start_pause_btn.config(text="\u25B6  Play SLAM", bg=self.P["success"],
                                        activebackground=self.P["success"])

    def _loop(self):
        if not self.running:
            return
        self._do_one_exploration_tick()
        if self.running:
            self.root.after(int(self.speed_var.get()), self._loop)

    def _do_one_exploration_tick(self):
        event = self._sim_tick()

        if event == "moved":
            self._redraw_map()
            self._redraw_matrices()
            self._redraw_live_maps()
            self._redraw_table()
        elif event in ("scan", "collision"):
            self._redraw_map()
            self._redraw_live_maps()
        self._update_status()

        if self.sim_finished and not self.comparison_shown:
            self._pause()
            self._on_exploration_finished()

    def _on_exploration_finished(self):
        """Called when exploration ends: log the run and show the comparison figure."""
        self._update_status()
        mt = self._compute_metrics()
        self.progress_caption.config(text=f"{mt['explored_pct']:.1f}%  \u00B7  {mt['status']}")

        self.results_log.append({
            "grid": self.env.size,
            "fov": FOV_SIZE,
            "obstacles": round(self.env.obstacle_target * 100),
            "steps": self.step_count,
            "collisions": self.collision_count,
            "explored_pct": mt["explored_pct"],
            "mismatch_pct": mt["mismatch_pct"],
            "agreement_pct": mt["agreement_pct"],
            "map_acc_pct": mt["map_acc_pct"],
            "pose_pct": mt["pose_pct"],
            "status": mt["status"],
        })

        self._show_final_comparison()

    # ------------------------------------------------------------------
    # Report figures (final comparison + aggregate table)
    # ------------------------------------------------------------------
    def _show_final_comparison(self):
        """Three-panel figure: ground truth, SLAM map, per-cell mismatch map."""
        if self.comparison_shown:
            return
        P = self.P

        truth = self.env.true_map
        slam = self.m

        mt = self._compute_metrics()
        comparable = (truth != UNEXPLORED) & (slam != UNEXPLORED)
        # -1 = not compared (robot never saw that cell), 0 = match, 1 = mismatch
        sim_map = np.full(truth.shape, -1, dtype=np.int8)
        sim_map[comparable & (truth == slam)] = 0
        sim_map[comparable & (truth != slam)] = 1

        n_comparable = mt["n_comparable"]
        n_match = mt["n_match"]
        n_mismatch = mt["n_mismatch"]
        err_pct = mt["mismatch_pct"]

        fig, axes = plt.subplots(1, 3, figsize=(16, 6.2))
        fig.patch.set_facecolor(P["panel"])
        fig.suptitle(
            f"Final Map Comparison \u2014 FOV {FOV_SIZE}\u00D7{FOV_SIZE}, "
            f"Grid {self.env.size}\u00D7{self.env.size}  |  {mt['status']}\n"
            f"Agreement {mt['agreement_pct']:.2f}%  |  Mismatch {err_pct:.2f}%  "
            f"|  Explored {mt['explored_pct']:.1f}%  |  Map accuracy (all cells) "
            f"{mt['map_acc_pct']:.2f}%  |  Collisions {self.collision_count}",
            fontsize=12, color=P["text"], fontweight="bold"
        )

        state_cmap = ListedColormap([P["map_unexplored"], P["map_free"], P["map_obstacle"]])
        state_norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], state_cmap.N)

        ax = axes[0]
        ax.imshow(truth, cmap=state_cmap, norm=state_norm, interpolation="nearest")
        ax.set_title("Original Map (ground truth)", fontsize=12, color=P["text"])
        self._label_cells(ax, truth, dark_vals=(1,))

        ax = axes[1]
        ax.imshow(slam, cmap=state_cmap, norm=state_norm, interpolation="nearest")
        ax.set_title("SLAM Map (built by robot)", fontsize=12, color=P["text"])
        self._label_cells(ax, slam, dark_vals=(1,))

        ax = axes[2]
        sim_cmap = ListedColormap([P["map_unexplored"], P["success"], P["danger"]])
        sim_norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], sim_cmap.N)
        ax.imshow(sim_map, cmap=sim_cmap, norm=sim_norm, interpolation="nearest")
        ax.set_title("Similarity Map  (0 = match, 1 = mismatch, grey = never seen)",
                     fontsize=12, color=P["text"])
        self._label_cells(ax, sim_map, dark_vals=(0, 1), skip_vals=(-1,))

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            for spine in ax.spines.values():
                spine.set_color(P["border"])

        fig.tight_layout(rect=[0, 0, 1, 0.92])

        self.comparison_shown = True

        print("=" * 60)
        print("FINAL MAP COMPARISON")
        print(f"  Field of view    : {FOV_SIZE}x{FOV_SIZE}")
        print(f"  Status           : {mt['status']}")
        print(f"  Explored         : {mt['explored_pct']:.1f}%")
        print(f"  Comparable cells : {n_comparable}")
        print(f"  Matches          : {n_match}  ({mt['agreement_pct']:.2f}%)")
        print(f"  Mismatches       : {n_mismatch}  ({err_pct:.2f}%)")
        print(f"  Map accuracy     : {mt['map_acc_pct']:.2f}%  (unexplored cells count as wrong)")
        print(f"  Pose correct     : {mt['pose_pct']:.1f}%  of SLAM steps")
        print("=" * 60)

        plt.show(block=False)
        plt.draw()
        self._comparison_fig = fig

    def _show_aggregate_results(self):
        """Pop a figure showing the aggregate results table for all runs."""
        if self.results_table_shown:
            return
        if not self.results_log:
            print("No runs logged yet — the aggregate table is empty.")
            return
        P = self.P

        rows = self.results_log
        headers = ["Trial", "Grid", "FOV", "Obst.\n(%)", "Steps", "Collisions",
                   "Explored\n(%)", "Agreement\n(%)", "Map acc.\n(%)",
                   "Pose OK\n(%)", "Status"]

        table_data = []
        for i, r in enumerate(rows, start=1):
            table_data.append([
                f"T{i}",
                f"{r['grid']}\u00D7{r['grid']}",
                f"{r['fov']}\u00D7{r['fov']}",
                f"{r['obstacles']}",
                f"{r['steps']}",
                f"{r['collisions']}",
                f"{r['explored_pct']:.1f}",
                f"{r['agreement_pct']:.2f}",
                f"{r['map_acc_pct']:.2f}",
                f"{r['pose_pct']:.1f}",
                r["status"],
            ])

        n_rows = len(table_data)
        fig_h = max(3.0, 0.5 * (n_rows + 3))
        fig, ax = plt.subplots(figsize=(15, fig_h))
        fig.patch.set_facecolor(P["panel"])
        ax.set_facecolor(P["panel"])
        ax.axis("off")

        fig.suptitle("Aggregate Results \u2014 All Trials",
                     fontsize=15, color=P["text"], y=0.97, fontweight="bold")

        table = ax.table(
            cellText=table_data,
            colLabels=headers,
            cellLoc="center",
            loc="center",
            colColours=[P["accent"]] * len(headers),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.6)

        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_text_props(color="white", weight="bold")
                cell.set_facecolor(P["accent"])
            else:
                cell.set_facecolor(P["panel_alt"] if row % 2 == 0 else P["panel"])
                cell.set_text_props(color=P["text"])
            cell.set_edgecolor(P["border"])
            cell.set_linewidth(0.8)
            if row == 0:
                cell.set_height(cell.get_height() * 1.9)   # room for two-line headers

        fig.tight_layout(rect=[0, 0, 1, 0.92])

        self.results_table_shown = True
        plt.show(block=False)
        plt.draw()
        self._results_table_fig = fig

        print("=" * 90)
        print("AGGREGATE RESULTS")
        print("=" * 90)
        print(f"{'Trial':<6}{'Grid':<9}{'FOV':<7}{'Obs%':<6}{'Steps':<8}{'Coll':<7}"
              f"{'Expl%':<8}{'Agree%':<9}{'MapAcc%':<9}{'PoseOK%':<9}{'Status':<9}")
        for i, r in enumerate(rows, start=1):
            grid_txt = f"{r['grid']}x{r['grid']}"
            fov_txt = f"{r['fov']}x{r['fov']}"
            print(f"T{i:<5}{grid_txt:<9}{fov_txt:<7}{r['obstacles']:<6}{r['steps']:<8}"
                  f"{r['collisions']:<7}{r['explored_pct']:<8.1f}{r['agreement_pct']:<9.2f}"
                  f"{r['map_acc_pct']:<9.2f}{r['pose_pct']:<9.1f}{r['status']:<9}")
        print("=" * 90)

    def _label_cells(self, ax, grid, dark_vals=(1,), skip_vals=()):
        """Write each cell's value on it. White text on dark cells, dark text elsewhere.
        Skipped on large grids, where the numbers would be unreadable."""
        n_r, n_c = grid.shape
        if max(n_r, n_c) > MAX_SIZE_FOR_CELL_LABELS:
            return
        fs = 8 if max(n_r, n_c) <= 20 else 6
        for r in range(n_r):
            for c in range(n_c):
                v = int(grid[r, c])
                if v in skip_vals:
                    continue
                tc = "white" if v in dark_vals else self.P["text"]
                ax.text(c, r, str(v), ha="center", va="center",
                        fontsize=fs, color=tc, zorder=4, fontweight="bold")

    # ------------------------------------------------------------------
    # Status / stats
    # ------------------------------------------------------------------
    def _update_status(self):
        total = self.env.size * self.env.size
        unexplored = int((self.m == UNEXPLORED).sum())
        explored_pct = 100.0 * (total - unexplored) / total

        self.badge_steps.config(text=f"Steps: {self.step_count}")
        self.badge_collisions.config(text=f"Collisions: {self.collision_count}")
        self.progress["value"] = explored_pct
        self.progress_caption.config(text=f"{explored_pct:.1f}% explored")

        if self.last_result is None:
            odom, odom_h = self.robot.odom_pos, self.robot.odom_heading
        else:
            odom, odom_h = self.last_result.odom_pos, self.last_result.odom_heading
        target_pct = self.env.obstacle_target * 100
        self.stats_rows["coverage"].set(
            f"{self.env.obstacle_fraction()*100:.1f}%  (target {target_pct:.0f}%)")
        self.stats_rows["true"].set(
            f"{self.robot.true_pos}  ({HEADINGS[self.robot.true_heading]})")
        self.stats_rows["odom"].set(f"{odom}  ({HEADINGS[odom_h % 4]})")
        self.stats_rows["corrected"].set(
            f"{self.robot.corrected_pos}  ({HEADINGS[self.robot.corrected_heading]})")

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------
    def _state_cmap(self):
        P = self.P
        cmap = ListedColormap([P["map_unexplored"], P["map_free"], P["map_obstacle"]])
        norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)
        return cmap, norm

    def _style_map_axes(self, ax):
        P = self.P
        ax.set_xlim(-0.5, self.env.size - 0.5)
        ax.set_ylim(self.env.size - 0.5, -0.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(P["border"])
            spine.set_linewidth(1.5)

    def _draw_cell_grid(self, ax):
        P = self.P
        if self.env.size <= 60:
            ax.set_xticks(np.arange(-0.5, self.env.size, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, self.env.size, 1), minor=True)
            ax.grid(which="minor", color="#8aa0bb", linewidth=0.4, alpha=0.35)
            ax.tick_params(which="minor", length=0)

    def _draw_wall_edges(self, ax, m, color=None, linewidth=2.0):
        obst = (m == OBSTACLE)
        if not obst.any():
            return
        segs = boundary_segments(obst)
        if segs:
            ax.add_collection(LineCollection(
                segs, colors=color or self.P["wall_edge"], linewidths=linewidth,
                zorder=6, capstyle="round"))

    def _draw_ground_truth_walls(self, ax):
        m = self.env.true_map
        obst = (m == OBSTACLE)
        if not obst.any():
            return
        segs = boundary_segments(obst)
        if segs:
            ax.add_collection(LineCollection(
                segs, colors=self.P["true_wall"], linewidths=2.0,
                linestyles=":", zorder=8, capstyle="round"))

    def _orthogonal_path(self, path):
        if not path:
            return []
        result = [path[0]]
        for (r0, c0), (r1, c1) in zip(path[:-1], path[1:]):
            if r0 != r1 and c0 != c1:
                result.append((r0, c1))
            result.append((r1, c1))
        return result

    def _draw_trail(self, ax, pts, color):
        """Path line that fades in from old (faint) to recent (strong)."""
        if len(pts) < 2:
            return
        xy = np.array([(c, r) for r, c in pts], dtype=float)
        segs = np.stack([xy[:-1], xy[1:]], axis=1)
        n = len(segs)
        colors = np.tile(np.array(to_rgba(color)), (n, 1))
        colors[:, 3] = np.linspace(0.25, 0.95, n)
        ax.add_collection(LineCollection(segs, colors=colors, linewidths=2.6,
                                         capstyle="round", zorder=7))

    def _draw_robot(self, ax, pos, heading, color, style="solid", zorder=10, scale=1.0):
        """Robot icon: a round body with a white 'eye' on the side it is facing.
        style='solid' = filled body (true robot); style='ring' = dashed ring (estimate)."""
        P = self.P
        r, c = pos
        dx, dy = HEADING_ARROW[heading % 4]
        if style == "solid":
            ax.add_patch(Circle((c + 0.05 * scale, r + 0.06 * scale), 0.40 * scale,
                                facecolor="black", alpha=0.22, edgecolor="none",
                                zorder=zorder))
            ax.add_patch(Circle((c, r), 0.40 * scale, facecolor=color, edgecolor="white",
                                linewidth=1.6, zorder=zorder + 0.1))
            ax.add_patch(Circle((c + dx * 0.20 * scale, r + dy * 0.20 * scale),
                                0.12 * scale, facecolor="white", edgecolor=P["text"],
                                linewidth=0.8, zorder=zorder + 0.2))
        else:
            ax.add_patch(Circle((c, r), 0.48 * scale, facecolor=to_rgba(color, 0.18),
                                edgecolor=color, linewidth=2.0, linestyle="--",
                                zorder=zorder))
            ax.add_patch(Circle((c + dx * 0.30 * scale, r + dy * 0.30 * scale),
                                0.09 * scale, facecolor=color, edgecolor="white",
                                linewidth=0.6, zorder=zorder + 0.1))

    # ------------------------------------------------------------------
    # Live map (top-left): true environment, ground-truth walls, robot
    # ------------------------------------------------------------------
    def _redraw_map(self):
        P = self.P
        ax = self.map_ax
        ax.clear()
        ax.set_facecolor(P["map_unexplored"])

        cmap, norm = self._state_cmap()
        ax.imshow(self.m, cmap=cmap, norm=norm, interpolation="nearest")
        self._draw_wall_edges(ax, self.m)
        self._draw_cell_grid(ax)

        self._draw_trail(ax, self._orthogonal_path(self.path_true), P["true_pose"])
        self._draw_ground_truth_walls(ax)

        sr, sc = self.path_true[0]
        ax.plot(sc, sr, marker="o", markersize=7, markerfacecolor=P["start"],
                markeredgecolor="white", markeredgewidth=1.2, linestyle="none", zorder=8)

        # Field-of-view window around the true position
        r, c = self.robot.true_pos
        rad = FOV_RADIUS
        ax.add_patch(Rectangle((c - rad - 0.5, r - rad - 0.5), 2 * rad + 1, 2 * rad + 1,
                               facecolor=to_rgba(P["true_pose"], 0.14),
                               edgecolor=P["true_pose"], linewidth=1.6,
                               linestyle="--", zorder=9))

        # SLAM-corrected estimate (ring) under the true robot (solid body)
        self._draw_robot(ax, self.robot.corrected_pos, self.robot.corrected_heading,
                         P["corrected_pose"], style="ring", zorder=11)
        self._draw_robot(ax, self.robot.true_pos, self.robot.true_heading,
                         P["true_pose"], style="solid", zorder=12)

        self._style_map_axes(ax)
        ax.set_title(f"Live Map \u00B7 FOV {FOV_SIZE}\u00D7{FOV_SIZE} \u00B7 red dotted = ground-truth wall",
                     fontsize=11, color=P["text"], fontweight="bold", pad=8)
        self.map_fig.tight_layout(pad=1.0)
        self.map_canvas.draw_idle()

    # ------------------------------------------------------------------
    # SLAM map (right): what the robot has built so far
    # ------------------------------------------------------------------
    def _redraw_live_maps(self):
        P = self.P
        cmap, norm = self._state_cmap()

        ax = self.maps_axes
        ax.clear()
        ax.set_facecolor(P["map_unexplored"])
        ax.imshow(self.m, cmap=cmap, norm=norm, interpolation="nearest")
        self._draw_wall_edges(ax, self.m)
        self._draw_cell_grid(ax)
        self._style_map_axes(ax)
        ax.set_title("SLAM Map", fontsize=11, color=P["text"], fontweight="bold", pad=6)
        self.maps_fig.tight_layout(pad=0.6)
        self.maps_canvas.draw_idle()

    # ------------------------------------------------------------------
    # m / p / S matrices (adapt to the chosen FOV)
    # ------------------------------------------------------------------
    def _redraw_matrices(self):
        P = self.P
        titles = ["m  expected", "p  perception", "S  match"]

        if self.last_result is None:
            for ax, title in zip(self.matrices_axes, titles):
                ax.clear()
                ax.set_facecolor(P["panel_alt"])
                ax.text(0.5, 0.5, "waiting\nfor first step", ha="center", va="center",
                        fontsize=8, color=P["muted"], transform=ax.transAxes)
                ax.set_title(title, fontsize=9, color=P["text"], pad=4)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color(P["border"])
            self.matrices_fig.tight_layout(pad=0.6)
            self.matrices_canvas.draw_idle()
            return

        best = self.last_result.best
        mats = [best.m_matrix, best.p_matrix, best.s_matrix]

        for idx, (ax, mat, title) in enumerate(zip(self.matrices_axes, mats, titles)):
            ax.clear()
            is_match = (idx == 2)
            if is_match:
                ax.imshow(mat, cmap="RdBu_r", vmin=-4, vmax=4, interpolation="nearest")
            else:
                cmap, norm = self._state_cmap()
                ax.imshow(mat, cmap=cmap, norm=norm, interpolation="nearest")

            n = mat.shape[0]
            for i in range(n + 1):
                ax.plot([-0.5, n - 0.5], [i - 0.5, i - 0.5],
                        color=P["border"], linewidth=1.0, zorder=2)
                ax.plot([i - 0.5, i - 0.5], [-0.5, n - 0.5],
                        color=P["border"], linewidth=1.0, zorder=2)

            if not is_match:
                obst = (mat == OBSTACLE)
                if obst.any():
                    segs = boundary_segments(obst)
                    if segs:
                        ax.add_collection(LineCollection(
                            segs, colors=P["wall_edge"], linewidths=1.6,
                            zorder=3, capstyle="round"))

            fs = 10 if n <= 3 else 8
            for i in range(n):
                for j in range(n):
                    v = int(mat[i, j])
                    if is_match:
                        tc = "white" if abs(v) >= 2 else P["text"]
                    else:
                        tc = "white" if v == OBSTACLE else P["text"]
                    ax.text(j, i, str(v), ha="center", va="center",
                            fontsize=fs, color=tc, zorder=6, fontweight="bold")

            # Robot sits at the centre of the m and p windows, facing "up"
            if not is_match:
                cx = cy = (n - 1) / 2
                self._draw_robot(ax, (cy, cx), 0, P["accent"], style="ring",
                                 zorder=5, scale=0.9)

            ax.set_title(title, fontsize=9, color=P["text"], pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

        self.matrices_fig.tight_layout(pad=0.6)
        self.matrices_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Similarity table (15 candidates)
    # ------------------------------------------------------------------
    def _redraw_table(self):
        P = self.P
        for (offset, dh), lbl in [(k, v) for k, v in self.table_labels.items()
                                  if isinstance(k, tuple) and len(k) == 2]:
            base_bg = self.table_labels.get((offset, dh, "base_bg"), P["panel"])
            lbl.config(bg=base_bg, fg=P["text"], font=(FONT, 9))
            if self.last_result is None:
                lbl.config(text="-")
        if self.last_result is None:
            return
        best = self.last_result.best
        for cand in self.last_result.candidates:
            lbl = self.table_labels.get((cand.pos_offset, cand.heading_offset))
            if lbl is not None:
                lbl.config(text=str(cand.similarity))
        best_lbl = self.table_labels.get((best.pos_offset, best.heading_offset))
        if best_lbl is not None:
            best_lbl.config(bg=P["success"], fg="white", font=(FONT, 9, "bold"))


def main():
    if 'ipykernel' in sys.modules:
        print("This application requires a local desktop display to run.")
        return
    root = tk.Tk()
    root.geometry("1360x860+20+20")
    root.minsize(1000, 640)
    app = SlamApp(root)

    # Optional: bind Ctrl+T to open the aggregate results table at any time.
    root.bind("<Control-t>", lambda e: app._show_aggregate_results())

    root.mainloop()


if __name__ == "__main__":
    main()
