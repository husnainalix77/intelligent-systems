"""
D* Lite Pathfinding Visualizer  (grids up to 500 x 500)
Single-file Tkinter + Matplotlib desktop app (same look and layout as the
A* Pathfinding Visualizer).

D* Lite searches backward from the goal, keeps g / rhs per cell, and repairs
only the inconsistent cells when obstacles are added or removed.

Run:  python dstar_lite.py

Notes on big maps
  * Obstacles are placed independently at random with the chosen density.  On a
    large grid a route stops existing once the density gets close to the
    percolation threshold (about 40 %), so "No path exists" is a correct answer.
  * Tick "Guarantee path" to open the fewest obstacles needed to make the map
    solvable.
  * Use the same Seed + Density + Grid size as in the A* program to get the
    identical obstacle map.
  * On big maps use the BRUSH box so one click places / removes a block of
    obstacles (a single cell is ~1 pixel wide at 500 x 500).
"""
from __future__ import annotations

import heapq
import math
import os
import random
import sys
import time
from collections import deque
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import matplotlib

# ---------------------------------------------------------------------------
# Backend selection: GUI only when a display + tkinter exist, otherwise Agg.
# ---------------------------------------------------------------------------
try:
    import tkinter as tk
    from tkinter import ttk
    TK_OK = True
except Exception:  # tkinter missing (common on servers / Colab)
    tk = ttk = None
    TK_OK = False

_NO_DISPLAY = (
    sys.platform.startswith("linux")
    and not os.environ.get("DISPLAY")
    and not os.environ.get("WAYLAND_DISPLAY")
)
GUI_AVAILABLE = TK_OK and not _NO_DISPLAY and "ipykernel" not in sys.modules

if GUI_AVAILABLE:
    matplotlib.use("TkAgg")
elif "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap
from matplotlib.collections import LineCollection

if GUI_AVAILABLE:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# =============================================================================
# CONSTANTS
# =============================================================================
FREE = 0
OBSTACLE = 1
INF = float("inf")
EPS = 1e-9   # tolerance for comparing float keys (octile costs contain sqrt(2))

MIN_GRID_SIZE = 5
MAX_GRID_SIZE = 500
MAX_DENSITY = 60          # % of cells
MAX_BRUSH = 51            # brush side length in cells
DEFAULT_GRID_SIZE = 20
LABEL_GRID_MAX = 20

MOVES_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
MOVES_8 = MOVES_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
SQRT2 = math.sqrt(2.0)
# (d_row, d_col, step cost) tuples used by the fast search loops
MOVES_4_C = tuple((dr, dc, 1.0) for dr, dc in MOVES_4)
MOVES_8_C = MOVES_4_C + tuple((dr, dc, SQRT2) for dr, dc in MOVES_8[4:])

# Cell render states (index into colour map)
CELL_FREE       = 0
CELL_OBSTACLE   = 1
CELL_OPEN       = 2   # over-consistent  (g > rhs): cost dropped, waiting in queue
CELL_CLOSED     = 3   # consistent       (g == rhs < inf)
CELL_PATH       = 4
CELL_START      = 5   # robot
CELL_GOAL       = 6
CELL_CURRENT    = 7   # being expanded right now
CELL_AFFECTED   = 8   # touched by the last obstacle edit
CELL_RHS_ONLY   = 9   # under-consistent (g < rhs): cost rose, waiting in queue

# Colours shared with the A* visualizer (free, obstacle, frontier, explored,
# path, start, goal, current); pink / violet are the two D*-Lite-only states.
STATE_COLORS = {
    CELL_FREE:       "#ffffff",
    CELL_OBSTACLE:   "#0a1526",
    CELL_OPEN:       "#fbbf24",
    CELL_CLOSED:     "#3b82f6",
    CELL_PATH:       "#ddd6fe",
    CELL_START:      "#22c55e",
    CELL_GOAL:       "#ef4444",
    CELL_CURRENT:    "#fb8500",
    CELL_AFFECTED:   "#f472b6",
    CELL_RHS_ONLY:   "#8b5cf6",
}
STATE_NAMES = {
    CELL_FREE:       "Free",
    CELL_OBSTACLE:   "Obstacle",
    CELL_OPEN:       "Over-consistent (g > rhs)",
    CELL_CLOSED:     "Consistent",
    CELL_PATH:       "Path",
    CELL_START:      "Robot",
    CELL_GOAL:       "Goal",
    CELL_CURRENT:    "Expanding",
    CELL_AFFECTED:   "Affected by edit",
    CELL_RHS_ONLY:   "Under-consistent (g < rhs)",
}

P = {
    "bg": "#07111f", "panel": "#0d1b2e", "card": "#0a1930", "card_alt": "#12263f",
    "border": "#16304e", "border_soft": "#1b3a5c", "text": "#eef8ff",
    "muted": "#7fa8c9", "dim": "#4a6b8a", "cyan": "#3fc7ff", "cyan_dark": "#1f9fd9",
    "green": "#22c55e", "red": "#ef4444", "orange": "#fb8500", "purple": "#a855f7",
    "pink": "#f472b6",
}
FONT = "Segoe UI"
MONO = "Consolas"

S8, S16, S24 = 8, 16, 24
STEP_MS = 100          # default delay between animation ticks (Speed slider)
BATCH_PER_TICK = 4     # vertices expanded per tick on small maps


# =============================================================================
# GRID
# =============================================================================
class Grid:
    def __init__(self, size: int):
        self.size = int(size)
        self.state = np.full((self.size, self.size), FREE, dtype=np.int8)
        # live flat byte-view of `state`: the search loops read this because
        # plain int indexing is ~5x faster than numpy scalar indexing.
        # (never re-assign self.state; always modify it in place)
        self.mv = memoryview(self.state.reshape(-1))
        self.start: Tuple[int, int] = (0, 0)     # current robot position
        self.start0: Tuple[int, int] = (0, 0)    # where the robot began (for Restart)
        self.goal: Tuple[int, int] = (self.size - 1, self.size - 1)

    def in_bounds(self, cell):
        r, c = cell
        return 0 <= r < self.size and 0 <= c < self.size

    def toggle_obstacle(self, cell):
        r, c = cell
        if not self.in_bounds(cell):
            return False, "Out of bounds."
        if cell == self.start:
            return False, "Cannot place on the robot."
        if cell == self.goal:
            return False, "Cannot place on goal."
        if self.state[r, c] == OBSTACLE:
            self.state[r, c] = FREE
            return True, f"Obstacle removed at {cell}."
        self.state[r, c] = OBSTACLE
        return True, f"Obstacle placed at {cell}."

    def set_start(self, cell):
        if not self.in_bounds(cell): return False, "Out of bounds."
        if self.state[cell] == OBSTACLE: return False, "Cell is an obstacle."
        if cell == self.goal: return False, "Start and goal cannot be the same."
        self.start = cell
        self.start0 = cell
        return True, f"Start = {cell}."

    def set_goal(self, cell):
        if not self.in_bounds(cell): return False, "Out of bounds."
        if self.state[cell] == OBSTACLE: return False, "Cell is an obstacle."
        if cell == self.start: return False, "Start and goal cannot be the same."
        self.goal = cell
        return True, f"Goal = {cell}."

    def clear_obstacles(self):
        n = int(np.count_nonzero(self.state == OBSTACLE))
        self.state[:] = FREE
        return n

    def paint(self, cell, k: int = 1):
        """Brush: place (or remove) a k x k block of obstacles centred on `cell`.
        If the clicked cell is free the block is PLACED, otherwise REMOVED.
        Returns (list_of_changed_cells, message)."""
        if not self.in_bounds(cell):
            return [], "Out of bounds."
        if k <= 1:
            if cell == self.start:
                return [], "Cannot place on the robot."
            if cell == self.goal:
                return [], "Cannot place on goal."
        n = self.size
        r, c = cell
        place = self.state[r, c] != OBSTACLE
        new = OBSTACLE if place else FREE
        half = (k - 1) // 2
        r0, c0 = max(0, r - half), max(0, c - half)
        r1, c1 = min(n, r - half + k), min(n, c - half + k)
        sub = self.state[r0:r1, c0:c1]            # a view
        changed = sub != new
        for p in (self.start, self.goal):
            if r0 <= p[0] < r1 and c0 <= p[1] < c1:
                changed[p[0] - r0, p[1] - c0] = False
        if not changed.any():
            return [], "No change."
        sub[changed] = new
        cells = [(int(a) + r0, int(b) + c0) for a, b in np.argwhere(changed)]
        verb = "placed" if place else "removed"
        if len(cells) == 1:
            return cells, f"Obstacle {verb} at {cells[0]}."
        return cells, f"{len(cells):,} obstacle cells {verb} (brush {k}\u00D7{k})."

    def regenerate_random(self, density, seed=None, ensure_path=False):
        """Fill the map with independent random obstacles (vectorised).
        seed        : int / None / numpy Generator  (same seed -> same map)
        ensure_path : afterwards open the fewest obstacles that make a route.
        Returns the number of obstacles."""
        gen = seed if isinstance(seed, np.random.Generator) \
            else np.random.default_rng(seed)
        n = self.size
        self.state[:] = (gen.random((n, n)) < density).astype(np.int8)
        self.state[self.start] = FREE
        self.state[self.goal] = FREE
        if ensure_path:
            self.ensure_path()
        return int(np.count_nonzero(self.state == OBSTACLE))

    def ensure_path(self):
        """0-1 BFS from start to goal where entering an obstacle costs 1 and a
        free cell costs 0; every obstacle on the cheapest route is removed.
        Returns how many obstacles were opened (0 if a route already existed)."""
        n = self.size
        mv = self.mv
        s = self.start[0] * n + self.start[1]
        t = self.goal[0] * n + self.goal[1]
        big = 1 << 60
        dist = [big] * (n * n)
        prev = [-1] * (n * n)
        dist[s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            if u == t:
                break
            r, c = divmod(u, n)
            du = dist[u]
            for dr, dc in MOVES_4:
                nr, nc = r + dr, c + dc
                if nr < 0 or nr >= n or nc < 0 or nc >= n:
                    continue
                v = nr * n + nc
                w = mv[v]
                if du + w < dist[v]:
                    dist[v] = du + w
                    prev[v] = u
                    if w:
                        dq.append(v)
                    else:
                        dq.appendleft(v)
        opened = 0
        v = t
        while v != -1:
            if mv[v]:
                self.state.reshape(-1)[v] = FREE
                opened += 1
            v = prev[v]
        return opened

    def neighbors(self, cell, diagonal):
        """Free cells reachable from `cell` in one move (no corner cutting).
        The grid is symmetric, so this is also the predecessor set."""
        moves = MOVES_8 if diagonal else MOVES_4
        r, c = cell
        out = []
        for dr, dc in moves:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.size and 0 <= nc < self.size):
                continue
            if self.state[nr, nc] == OBSTACLE:
                continue
            if diagonal and dr != 0 and dc != 0:
                if (self.state[r + dr, c] == OBSTACLE or
                        self.state[r, c + dc] == OBSTACLE):
                    continue
            out.append((nr, nc))
        return out

    @staticmethod
    def move_cost(a, b):
        dr = abs(a[0] - b[0]); dc = abs(a[1] - b[1])
        return 1.0 if (dr + dc) == 1 else math.sqrt(2)

    def validate(self):
        errs = []
        if not self.in_bounds(self.start): errs.append("Start out of bounds.")
        if not self.in_bounds(self.goal):  errs.append("Goal out of bounds.")
        if self.state[self.start] == OBSTACLE: errs.append("Start is on an obstacle.")
        if self.state[self.goal] == OBSTACLE:  errs.append("Goal is on an obstacle.")
        if self.start == self.goal: errs.append("Start equals goal.")
        return errs


# =============================================================================
# D* LITE SEARCH
# =============================================================================
class SearchStatus(Enum):
    IDLE = "Idle"
    RUNNING = "Running"
    FOUND = "Path found"
    NO_PATH = "No path"


class DStarLite:
    """
    D* Lite (Koenig & Likhachev).  Searches backward from the goal.

        g(s)   best known cost-to-goal
        rhs(s) one-step lookahead: min over neighbours s' of c(s,s') + g(s')
        key(s) = [min(g,rhs) + h(s_start, s) + k_m ; min(g,rhs)]

    A cell is *consistent* when g == rhs; only inconsistent cells sit in the
    queue.  The loop runs while  top_key < key(s_start)  or  rhs(s_start) != g(s_start).

    Implementation note: cells are stored as flat indices (row * n + col) in
    plain Python lists, which makes 500 x 500 maps practical.
    """

    def __init__(self, grid: Grid, diagonal: bool = False):
        self.grid = grid
        self.diagonal = diagonal
        n = self.n = self.size = grid.size
        N = n * n
        self.mv = grid.mv
        self.moves = MOVES_8_C if diagonal else MOVES_4_C
        self._hk = (SQRT2 - 2.0) if diagonal else 0.0   # octile vs manhattan
        self.goal = grid.goal
        self.goal_i = grid.goal[0] * n + grid.goal[1]

        self.g = [INF] * N
        self.rhs = [INF] * N
        self.rhs[self.goal_i] = 0.0

        # Priority queue with lazy deletion: an entry is valid only if it matches
        # entry[cell]; anything else in the heap is stale and skipped.
        self.queue: List[Tuple[float, float, int]] = []
        self.entry: List[Optional[Tuple[float, float]]] = [None] * N
        self.n_queue = 0

        self.affected: Set[Tuple[int, int]] = set()   # region touched by last edit
        self.current: Optional[Tuple[int, int]] = None

        self.s_start = grid.start
        self.s_last = grid.start
        self.si = grid.start[0] * n + grid.start[1]
        self.k_m = 0.0

        self.expanded = 0
        self.replans = 0
        self.path: List[Tuple[int, int]] = []
        self.path_cost = 0.0
        self.status = SearchStatus.IDLE

        self.algorithm_time = 0.0
        self.initial_time = 0.0
        self.replan_time = 0.0

        self._insert(self.goal_i, self._calc_key(self.goal_i))

    # ----------------------------------------------------------- read-outs
    def g_at(self, cell) -> float:
        return self.g[cell[0] * self.n + cell[1]]

    def rhs_at(self, cell) -> float:
        return self.rhs[cell[0] * self.n + cell[1]]

    def key_at(self, cell):
        return self.entry[cell[0] * self.n + cell[1]]

    # ----------------------------------------------------------- helpers
    def _h(self, a, b) -> float:
        dr = abs(a[0] - b[0]); dc = abs(a[1] - b[1])
        return dr + dc + self._hk * (dr if dr < dc else dc)

    def _calc_key(self, i) -> Tuple[float, float]:
        n = self.n
        r, c = divmod(i, n)
        dr = abs(r - self.s_start[0]); dc = abs(c - self.s_start[1])
        h = dr + dc + self._hk * (dr if dr < dc else dc)
        gv = self.g[i]; rv = self.rhs[i]
        mn = gv if gv < rv else rv
        # k1 is rounded so that mathematically equal keys (octile costs contain
        # sqrt(2)) compare equal in the heap instead of differing by ~1e-15.
        return (round(mn + h + self.k_m, 6), mn)

    @staticmethod
    def _key_less(a, b) -> bool:
        """Lexicographic a < b, tolerant to float rounding in k1 (and k2)."""
        if a[0] < b[0] - EPS:
            return True
        if a[0] > b[0] + EPS:
            return False
        return a[1] < b[1] - EPS

    def _insert(self, i, key):
        heapq.heappush(self.queue, (key[0], key[1], i))
        if self.entry[i] is None:
            self.n_queue += 1
        self.entry[i] = key

    def _remove(self, i):
        if self.entry[i] is not None:       # heap entry becomes stale
            self.entry[i] = None
            self.n_queue -= 1

    def _top_key(self) -> Optional[Tuple[float, float]]:
        """Key of the best VALID queue entry (drops stale ones on the way)."""
        q, entry = self.queue, self.entry
        while q:
            k1, k2, u = q[0]
            e = entry[u]
            if e is not None and e[0] == k1 and e[1] == k2:
                return (k1, k2)
            heapq.heappop(q)
        return None

    def _neighbors(self, i):
        """Flat indices of free cells reachable from i in one move (no corner
        cutting).  The grid is symmetric, so this is also the predecessor set."""
        n, mv = self.n, self.mv
        r, c = divmod(i, n)
        out = []
        for dr, dc, _ in self.moves:
            nr = r + dr
            nc = c + dc
            if nr < 0 or nr >= n or nc < 0 or nc >= n:
                continue
            j = nr * n + nc
            if mv[j]:
                continue
            if dr and dc and (mv[(r + dr) * n + c] or mv[r * n + nc]):
                continue
            out.append(j)
        return out

    def _update_vertex(self, u):
        g, rhs = self.g, self.rhs
        if u != self.goal_i:
            best = INF
            mv = self.mv
            if not mv[u]:                       # a blocked cell can never reach goal
                n = self.n
                r, c = divmod(u, n)
                for dr, dc, cost in self.moves:
                    nr = r + dr
                    nc = c + dc
                    if nr < 0 or nr >= n or nc < 0 or nc >= n:
                        continue
                    j = nr * n + nc
                    if mv[j]:
                        continue
                    gv = g[j]
                    if gv >= INF:
                        continue
                    if dr and dc and (mv[(r + dr) * n + c] or mv[r * n + nc]):
                        continue
                    t = cost + gv
                    if t < best:
                        best = t
            rhs[u] = best
        self._remove(u)
        a, b = g[u], rhs[u]
        if a != b and abs(a - b) > EPS:         # inconsistent -> queue it
            self._insert(u, self._calc_key(u))

    # ----------------------------------------------------------- termination test
    def _consistent(self, u) -> bool:
        a, b = self.g[u], self.rhs[u]
        return a == b or abs(a - b) <= EPS          # a == b also covers inf == inf

    def _is_done(self) -> bool:
        top = self._top_key()
        if top is None:
            return True
        return (not self._key_less(top, self._calc_key(self.si))
                and self._consistent(self.si))

    def needs_repair(self) -> bool:
        return not self._is_done()

    def _finish(self):
        if self.rhs[self.si] >= INF:
            self.status = SearchStatus.NO_PATH
            self.path = []
            self.path_cost = 0.0
        else:
            self.status = SearchStatus.FOUND
            self._build_path()

    # ----------------------------------------------------------- repair loop
    def run(self, max_expansions: Optional[int] = None) -> bool:
        """Expand up to `max_expansions` vertices (None = until done).
        Returns True when the repair loop has finished (status is then
        FOUND / NO_PATH), False if it stopped because the budget ran out."""
        t0 = time.perf_counter()
        n = self.n
        g, rhs = self.g, self.rhs
        done = 0
        try:
            while max_expansions is None or done < max_expansions:
                if self._is_done():
                    self._finish()
                    return True

                k1, k2, u = heapq.heappop(self.queue)   # valid: _is_done() cleaned the top
                self._remove(u)

                k_new = self._calc_key(u)
                if self._key_less((k1, k2), k_new):    # key grew (k_m / s_start moved): re-queue
                    self._insert(u, k_new)
                    continue

                self.current = divmod(u, n)
                self.expanded += 1
                done += 1
                self.status = SearchStatus.RUNNING

                if g[u] > rhs[u]:
                    # over-consistent: a cheaper route appeared
                    g[u] = rhs[u]
                    for p in self._neighbors(u):
                        self._update_vertex(p)
                else:
                    # under-consistent: the old cost is no longer valid
                    g[u] = INF
                    for p in self._neighbors(u):
                        self._update_vertex(p)
                    self._update_vertex(u)
            return False
        finally:
            dt = time.perf_counter() - t0
            self.algorithm_time += dt
            if self.replans == 0:
                self.initial_time += dt
            else:
                self.replan_time += dt

    def step(self) -> bool:
        """Expand ONE vertex. Returns True if a vertex was expanded,
        False when the repair loop has finished (status is then FOUND / NO_PATH)."""
        return not self.run(1)

    # ----------------------------------------------------------- map changes
    def notify_edges_changed(self, cells):
        """Call AFTER the grid cells were changed. Order matters:
        1) bump k_m for the robot's movement, 2) then update the vertices.
        `cells` may be one brush stroke with many cells: it counts as ONE replan."""
        self.k_m += self._h(self.s_last, self.s_start)
        self.s_last = self.s_start

        n = self.n
        touched = {}
        for cell in cells:
            i = cell[0] * n + cell[1]
            touched[i] = None
            for j in self._neighbors(i):
                touched[j] = None
        self.affected = {divmod(i, n) for i in touched}
        for i in touched:
            self._update_vertex(i)

        self.replans += 1
        self.path = []
        self.status = SearchStatus.RUNNING

    def notify_edge_change(self, cell):
        self.notify_edges_changed([cell])

    def move_start(self, new_start):
        """The robot moved one step; cached g-values stay valid."""
        self.s_start = new_start
        self.si = new_start[0] * self.n + new_start[1]

    # ----------------------------------------------------------- path read-out
    def _build_path(self):
        n, g = self.n, self.g
        if g[self.si] >= INF:
            self.path = []
            self.path_cost = 0.0
            return
        path = [self.s_start]
        seen = {self.si}
        cur = self.si
        while cur != self.goal_i:
            r, c = divmod(cur, n)
            best, best_cost = None, INF
            for dr, dc, cost in self.moves:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= n or nc < 0 or nc >= n:
                    continue
                j = nr * n + nc
                if j in seen or self.mv[j] or g[j] >= INF:
                    continue
                if dr and dc and (self.mv[(r + dr) * n + c] or self.mv[r * n + nc]):
                    continue
                t = cost + g[j]
                if t < best_cost:
                    best, best_cost = j, t
            if best is None:
                self.path = []
                self.path_cost = 0.0
                return
            path.append(divmod(best, n))
            seen.add(best)
            cur = best
        self.path = path
        self.path_cost = float(g[self.si])


# =============================================================================
# RENDERING
# =============================================================================
MODE_PLACE_REMOVE = "Place / Remove"
MODE_START        = "Move Start"
MODE_GOAL         = "Move Goal"
MODE_INSPECT      = "Inspect Cell"
EDIT_MODES = [MODE_PLACE_REMOVE, MODE_START, MODE_GOAL, MODE_INSPECT]

HEUR_MANHATTAN = "Manhattan (4-way)"
HEUR_OCTILE    = "Octile (8-way)"
HEURISTICS = [HEUR_MANHATTAN, HEUR_OCTILE]


def fmt_ms(ms):
    if ms < 1000:
        return f"{ms:,.1f} ms"
    return f"{ms/1000:,.2f} s"


_CMAP = ListedColormap([STATE_COLORS[k] for k in range(10)])
_NORM = BoundaryNorm(np.arange(-0.5, 10.5, 1.0), _CMAP.N)
_PATH_CMAP = LinearSegmentedColormap.from_list(
    "route", ["#4ade80", "#22d3ee", "#c084fc", "#f472b6"])


def build_color_map(grid: Grid, search: Optional[DStarLite]):
    """(n, n) array of CELL_* codes, read straight from the g / rhs lists."""
    n = grid.size
    color = np.full((n, n), CELL_FREE, dtype=np.int16)
    obst = (grid.state == OBSTACLE)
    s = search

    if s is not None:
        g = np.array(s.g, dtype=np.float64).reshape(n, n)
        rhs = np.array(s.rhs, dtype=np.float64).reshape(n, n)
        close = np.isclose(g, rhs, rtol=0.0, atol=EPS)
        color[close & (g < INF)] = CELL_CLOSED               # consistent
        color[(g > rhs) & ~close] = CELL_OPEN                # over-consistent
        color[(g < rhs) & ~close] = CELL_RHS_ONLY            # under-consistent
    color[obst] = CELL_OBSTACLE

    if s is not None:
        for cell in s.affected:
            if not obst[cell]:
                color[cell] = CELL_AFFECTED
        if s.path:
            p = np.asarray(s.path)
            color[p[:, 0], p[:, 1]] = CELL_PATH
        if s.status == SearchStatus.RUNNING and s.current is not None \
                and not obst[s.current]:
            color[s.current] = CELL_CURRENT

    color[grid.start] = CELL_START
    color[grid.goal] = CELL_GOAL
    return color


def render_state(ax, grid: Grid, search: Optional[DStarLite],
                 inspect_cell=None, title="", show_numbers=False):
    """Draw the grid.  show_numbers prints g (top) and rhs (bottom) in each cell
    of small maps; it is off by default to keep the picture clean."""
    n = grid.size
    ax.clear()
    ax.imshow(build_color_map(grid, search), cmap=_CMAP, norm=_NORM,
              interpolation="nearest")

    if n <= 60:
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color=P["border"], linewidth=0.4, alpha=0.35)

    if show_numbers and search is not None and n <= LABEL_GRID_MAX:
        nfs = max(6, min(9, int(150 / n)))
        for r in range(n):
            for c in range(n):
                if (r, c) == grid.start or (r, c) == grid.goal:
                    continue
                if grid.state[r, c] == OBSTACLE:
                    continue
                gv, rv = search.g_at((r, c)), search.rhs_at((r, c))
                if gv >= INF and rv >= INF:
                    continue
                gs = "∞" if gv >= INF else f"{gv:.0f}"
                rs = "∞" if rv >= INF else f"{rv:.0f}"
                ax.text(c, r, f"{gs}\n{rs}", ha="center", va="center",
                        fontsize=nfs, color="#0f172a", fontweight="bold",
                        zorder=5, linespacing=1.0)

    # ---- path: dark casing + gradient route + waypoint dots ----
    if search is not None and len(search.path) > 1:
        pts = np.array([[c[1], c[0]] for c in search.path], dtype=float)
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        cols = _PATH_CMAP(np.linspace(0.0, 1.0, len(segs)))
        lw = max(3.0, min(7.0, 90.0 / n))
        for colours, width, z in (("#0a1526", lw + 4.5, 6), (cols, lw, 7)):
            lc = LineCollection(segs, colors=colours, linewidths=width, zorder=z)
            lc.set_capstyle("round")
            lc.set_joinstyle("round")
            ax.add_collection(lc)
        if 2 < len(pts) and n <= 100:
            ax.scatter(pts[1:-1, 0], pts[1:-1, 1], s=max(5.0, 220.0 / n),
                       c="white", edgecolors="none", zorder=8, alpha=0.95)

    # ---- goal ----
    gr, gc = grid.goal
    if n <= 40:
        import matplotlib.patheffects as pe
        ax.text(gc, gr, "G", ha="center", va="center",
                fontsize=max(9, min(16, int(200 / n) + 2)), color="white",
                fontweight="bold", zorder=9,
                path_effects=[pe.withStroke(linewidth=3, foreground="#0a1526")])
    else:
        ax.scatter([gc], [gr], s=max(45, min(150, 9000 / n)), c=STATE_COLORS[CELL_GOAL],
                   edgecolors="white", linewidths=1.6, zorder=9, clip_on=False)

    # ---- robot ----
    sr, sc = grid.start
    ax.plot([sc], [sr], marker="o", markersize=max(8, min(16, 300 / n)),
            markerfacecolor=STATE_COLORS[CELL_START], markeredgecolor="white",
            markeredgewidth=2.2, zorder=10, clip_on=False)

    if inspect_cell is not None:
        r, c = inspect_cell
        if 0 <= r < n and 0 <= c < n:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                       edgecolor=P["cyan"], linewidth=3, zorder=7))

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    if search is not None and search.status == SearchStatus.FOUND and search.path:
        ax.set_title(f"✓  PATH FOUND   ·   {n}×{n}   ·   "
                     f"cost {search.path_cost:.2f}   ·   {len(search.path)} cells",
                     fontsize=12, color=P["green"], fontweight="bold", pad=8)
    elif search is not None and search.status == SearchStatus.NO_PATH:
        ax.set_title(f"NO PATH EXISTS   ·   {n}×{n}", fontsize=12,
                     color=P["red"], fontweight="bold", pad=8)
    else:
        ax.set_title(title, fontsize=11, color=P["text"], pad=8)


# =============================================================================
# GUI
# =============================================================================
class DStarLiteApp:
    def __init__(self, root):
        self.root = root
        self.root.title("D* Lite Pathfinding Visualizer")
        self.root.configure(bg=P["bg"])
        self._configure_ttk()

        self.grid = Grid(DEFAULT_GRID_SIZE)
        self.search: Optional[DStarLite] = None
        self.running = False
        self._after_id = None
        self._last_logged = None
        self.inspect_cell: Optional[Tuple[int, int]] = None
        self.results_log: List[dict] = []

        self._build_header()
        self._build_main_area()
        self._apply_grid_size()

    # --------------------------------------------------------------- styling
    def _configure_ttk(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Vertical.TScrollbar", background=P["border_soft"],
                        troughcolor=P["card"], bordercolor=P["card"],
                        lightcolor=P["border_soft"], darkcolor=P["border_soft"],
                        arrowcolor=P["muted"])
        style.map("Vertical.TScrollbar",
                  background=[("active", P["cyan_dark"]), ("!active", P["border_soft"])])
        style.configure("Dark.Treeview", background=P["card"],
                        fieldbackground=P["card"], foreground=P["text"],
                        borderwidth=0, rowheight=26, font=(MONO, 8),
                        bordercolor=P["card"], lightcolor=P["card"],
                        darkcolor=P["card"])
        style.configure("Dark.Treeview.Heading", background=P["panel"],
                        foreground=P["muted"], relief="flat", borderwidth=0,
                        font=(FONT, 8, "bold"))
        style.map("Dark.Treeview.Heading", background=[("active", P["panel"])])

        def _fixed(opt):  # Tk 8.6.9 tag-colour workaround
            return [e for e in style.map("Treeview", query_opt=opt)
                    if e[:2] != ("!disabled", "!selected")]
        style.map("Dark.Treeview",
                  foreground=_fixed("foreground") + [("selected", P["text"])],
                  background=_fixed("background") + [("selected", P["border_soft"])])
        for name, col in (("Cyan", P["cyan"]), ("Orange", P["orange"]),
                          ("Green", P["green"])):
            style.configure(f"{name}.Horizontal.TScale", background=col,
                            troughcolor=P["border_soft"], bordercolor=P["panel"],
                            lightcolor=col, darkcolor=col)

    def _build_header(self):
        header = tk.Frame(self.root, bg=P["bg"])
        header.pack(side=tk.TOP, fill=tk.X, padx=24, pady=(14, 6))
        tk.Label(header, text="D* Lite Pathfinding Visualizer", bg=P["bg"],
                 fg=P["text"], font=(FONT, 20, "bold")).pack(side=tk.LEFT)
        tk.Label(header,
                 text="Incremental search  ·  incremental replanning  ·  "
                      "Manhattan & Octile heuristics",
                 bg=P["bg"], fg=P["muted"], font=(FONT, 10)).pack(
                     side=tk.LEFT, padx=(16, 0), pady=(8, 0))

    def _build_main_area(self):
        main = tk.Frame(self.root, bg=P["bg"])
        main.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 16))
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=0, minsize=450)
        main.grid_rowconfigure(0, weight=1)

        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        try:
            self.root.state("zoomed")
        except tk.TclError:
            self.root.geometry(f"{min(1750, sw - 40)}x{min(980, sh - 80)}+20+20")
        self.root.minsize(min(1250, sw - 40), min(740, sh - 80))

        left = tk.Frame(main, bg=P["bg"])
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        # controls are packed first (side=BOTTOM) so they can never be cut off
        self._build_controls(left)
        self._build_center_map(left)
        self._build_right_panel(main)

    # ================================================================ CONTROLS
    def _build_controls(self, parent):
        """Slim 3-row panel: actions | sliders | options."""
        card = tk.Frame(parent, bg=P["panel"], highlightbackground=P["border"],
                        highlightthickness=1)
        card.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        body = tk.Frame(card, bg=P["panel"])
        body.pack(fill=tk.X, padx=16, pady=10)

        self.size_var = tk.IntVar(value=DEFAULT_GRID_SIZE)
        self.density_var = tk.IntVar(value=20)
        self.delay_var = tk.IntVar(value=STEP_MS)

        # ---- row 1: action buttons ----
        r1 = tk.Frame(body, bg=P["panel"])
        r1.pack(fill=tk.X)

        def action(text, bg, fg, cmd):
            b = self._make_button(r1, text, bg, fg, command=cmd)
            b.configure(font=(FONT, 11, "bold"), padx=14, pady=5)
            b.pack(side=tk.LEFT, padx=(0, 8))
            return b

        self.run_btn = action("▶  Plan", P["green"], "#04210f", self._run)
        self.pause_btn = action("❚❚  Pause", "#fbbf24", "#2b1d00",
                                self._pause_clicked)
        action("Restart", "#a78bfa", "#1b1038", self._restart)
        self._make_button(r1, "Step", P["bg"], P["text"], border=P["border_soft"],
                          command=self._step_once).pack(side=tk.LEFT, padx=(0, 8))
        self._make_button(r1, "Instant", P["bg"], P["text"], border=P["border_soft"],
                          command=self._run_instant).pack(side=tk.LEFT, padx=(0, 8))
        self._make_button(r1, "▶  Step Robot", P["bg"], P["cyan"],
                          border=P["cyan_dark"], command=self._step_robot
                          ).pack(side=tk.LEFT, padx=(0, 8))
        # grid / obstacle actions on the right
        for text, cmd in (("Clear", self._clear_obstacles),
                          ("Random", self._random_obstacles),
                          ("↻  Apply Grid Size", self._apply_grid_size)):
            self._make_button(r1, text, P["bg"], P["text"], border=P["border_soft"],
                              command=cmd).pack(side=tk.RIGHT, padx=(8, 0))

        # ---- row 2: three sliders side by side ----
        r2 = tk.Frame(body, bg=P["panel"])
        r2.pack(fill=tk.X, pady=(10, 0))
        for i in range(3):
            r2.grid_columnconfigure(i, weight=1, uniform="sl")

        def slider(col, label, var, lo, hi, colour, style, on_release=None,
                   editable=False):
            cell = tk.Frame(r2, bg=P["panel"])
            cell.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 16, 0))
            tk.Label(cell, text=label, bg=P["panel"], fg=P["text"],
                     font=(FONT, 10)).pack(side=tk.LEFT, padx=(0, 8))
            txt = tk.StringVar(value=str(var.get()))
            if editable:      # type an exact value and press Enter
                val = tk.Entry(cell, textvariable=txt, width=4, justify="right",
                               bg=P["card"], fg=colour, insertbackground=colour,
                               relief="flat", font=(FONT, 11, "bold"),
                               highlightthickness=1,
                               highlightbackground=P["border_soft"],
                               highlightcolor=colour)
            else:
                val = tk.Label(cell, textvariable=txt, bg=P["panel"], fg=colour,
                               font=(FONT, 11, "bold"), width=3, anchor="e")
            val.pack(side=tk.RIGHT, padx=(8, 0))

            def on_move(v):
                iv = int(round(float(v)))
                if var.get() != iv:
                    var.set(iv)
                txt.set(str(iv))

            sc = ttk.Scale(cell, from_=lo, to=hi, orient=tk.HORIZONTAL,
                           style=style, command=on_move)
            sc.set(var.get())
            sc.pack(side=tk.LEFT, fill=tk.X, expand=True)

            if on_release is not None:
                def released(_event):
                    var.set(int(round(float(sc.get()))))   # final slider value
                    on_release()
                sc.bind("<ButtonRelease-1>", released)

            if editable:
                def commit(_event=None):
                    try:
                        v = int(float(txt.get()))
                    except ValueError:
                        v = var.get()
                    v = max(lo, min(hi, v))
                    var.set(v)
                    txt.set(str(v))
                    sc.set(v)
                    if on_release is not None:
                        on_release()
                val.bind("<Return>", commit)
                val.bind("<KP_Enter>", commit)

        # the grid is rebuilt the moment the slider is released (or Enter is
        # pressed in the number box), so the size shown is always the size
        # of the grid on screen
        slider(0, "Grid size", self.size_var, MIN_GRID_SIZE, MAX_GRID_SIZE,
               P["cyan"], "Cyan.Horizontal.TScale",
               on_release=self._apply_grid_size, editable=True)
        slider(1, "Density %", self.density_var, 0, MAX_DENSITY,
               P["orange"], "Orange.Horizontal.TScale")
        slider(2, "Speed ms", self.delay_var, 5, 600,
               P["green"], "Green.Horizontal.TScale")

        # ---- row 3: options in one boxed strip ----
        r3 = tk.Frame(body, bg=P["card"], highlightbackground=P["border_soft"],
                      highlightthickness=1)
        r3.pack(fill=tk.X, pady=(10, 0))

        def label(text):
            tk.Label(r3, text=text, bg=P["card"], fg=P["muted"],
                     font=(FONT, 8, "bold")).pack(side=tk.LEFT, padx=(12, 6), pady=5)

        def sep():
            tk.Frame(r3, bg=P["border_soft"], width=1).pack(
                side=tk.LEFT, fill=tk.Y, padx=6, pady=6)

        def radio(text, var, value, cmd=None):
            tk.Radiobutton(r3, text=text, variable=var, value=value, bg=P["card"],
                           fg=P["text"], selectcolor=P["bg"],
                           activebackground=P["card"], activeforeground=P["cyan"],
                           font=(FONT, 10), command=cmd).pack(side=tk.LEFT, padx=(0, 4))

        label("HEURISTIC")
        self.heur_var = tk.StringVar(value=HEURISTICS[0])
        for h, txt in ((HEUR_MANHATTAN, "Manhattan"), (HEUR_OCTILE, "Octile")):
            radio(txt, self.heur_var, h, self._on_heuristic_change)
        sep()
        label("CLICK")
        self.edit_var = tk.StringVar(value=MODE_PLACE_REMOVE)
        for m, txt in ((MODE_PLACE_REMOVE, "Place"), (MODE_START, "Start"),
                       (MODE_GOAL, "Goal"), (MODE_INSPECT, "Inspect")):
            radio(txt, self.edit_var, m)
        sep()
        label("SHOW")
        self.numbers_var = tk.BooleanVar(value=False)
        tk.Checkbutton(r3, text="g / rhs", variable=self.numbers_var,
                       bg=P["card"], fg=P["text"], selectcolor=P["bg"],
                       activebackground=P["card"], activeforeground=P["cyan"],
                       font=(FONT, 10), command=self._on_numbers_toggle
                       ).pack(side=tk.LEFT, padx=(0, 4))

        # ---- row 4: map options (seed / brush / guarantee path) ----
        r4 = tk.Frame(body, bg=P["card"], highlightbackground=P["border_soft"],
                      highlightthickness=1)
        r4.pack(fill=tk.X, pady=(8, 0))
        self.seed_var = tk.StringVar(value="")
        self.brush_var = tk.StringVar(value="1")
        self.ensure_var = tk.BooleanVar(value=False)

        def label4(text):
            tk.Label(r4, text=text, bg=P["card"], fg=P["muted"],
                     font=(FONT, 8, "bold")).pack(side=tk.LEFT, padx=(12, 6), pady=5)

        def entry_style():
            return dict(bg=P["bg"], fg=P["text"], insertbackground=P["text"],
                        relief="flat", font=(MONO, 10), highlightthickness=1,
                        highlightbackground=P["border_soft"],
                        highlightcolor=P["cyan"])

        label4("SEED")
        tk.Entry(r4, textvariable=self.seed_var, width=9, **entry_style()).pack(
            side=tk.LEFT, padx=(0, 4))
        tk.Label(r4, text="blank = random", bg=P["card"], fg=P["dim"],
                 font=(FONT, 8)).pack(side=tk.LEFT)
        tk.Frame(r4, bg=P["border_soft"], width=1).pack(
            side=tk.LEFT, fill=tk.Y, padx=10, pady=6)
        label4("BRUSH")
        tk.Spinbox(r4, from_=1, to=MAX_BRUSH, width=3, textvariable=self.brush_var,
                   buttonbackground=P["card_alt"], **entry_style()).pack(
                       side=tk.LEFT, padx=(0, 4))
        tk.Label(r4, text="cells (Place)", bg=P["card"], fg=P["dim"],
                 font=(FONT, 8)).pack(side=tk.LEFT)
        tk.Frame(r4, bg=P["border_soft"], width=1).pack(
            side=tk.LEFT, fill=tk.Y, padx=10, pady=6)
        tk.Checkbutton(r4, text="Guarantee path", variable=self.ensure_var,
                       bg=P["card"], fg=P["text"], selectcolor=P["bg"],
                       activebackground=P["card"], activeforeground=P["cyan"],
                       font=(FONT, 10)).pack(side=tk.LEFT, padx=(0, 4))

    def _seed(self):
        t = self.seed_var.get().strip()
        if not t:
            return None
        try:
            return int(t)
        except ValueError:
            self._set_message("warning", "Seed must be a whole number; using random.")
            return None

    def _brush(self):
        try:
            return max(1, min(MAX_BRUSH, int(self.brush_var.get())))
        except ValueError:
            return 1

    def _make_button(self, parent, text, bg, fg, command, border=None):
        btn = tk.Button(parent, text=text, bg=bg, fg=fg, activebackground=bg,
                        activeforeground=fg, font=(FONT, 10, "bold"),
                        relief="flat", bd=0, padx=10, pady=6, command=command,
                        cursor="hand2")
        if border:
            btn.configure(highlightbackground=border, highlightthickness=1)
        return btn

    # ================================================================ CENTRE
    def _build_center_map(self, parent):
        card = tk.Frame(parent, bg=P["panel"], highlightbackground=P["border"],
                        highlightthickness=1)
        card.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.msg_caption = tk.Label(card, text="Ready.", bg=P["panel"],
                                    fg=P["muted"], font=(FONT, 11), anchor="w",
                                    justify="left")
        self.msg_caption.pack(side=tk.TOP, fill=tk.X, padx=18, pady=(12, 0))
        # long messages wrap onto a second line instead of running off-screen
        self.msg_caption.bind(
            "<Configure>",
            lambda e: self.msg_caption.config(wraplength=max(200, e.width - 6)))
        self._build_legend(card)          # packed before the canvas so it stays visible

        self.map_fig, self.map_ax = plt.subplots(figsize=(6.0, 6.0))
        self.map_fig.patch.set_facecolor(P["panel"])
        self.map_ax.set_facecolor(P["bg"])
        self.map_canvas = FigureCanvasTkAgg(self.map_fig, master=card)
        self.map_canvas.get_tk_widget().configure(bg=P["panel"],
                                                  highlightthickness=0)
        self.map_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH,
                                             expand=True, padx=8, pady=4)
        self.map_canvas.mpl_connect("button_press_event", self._on_map_click)

    def _build_legend(self, parent):
        legend = tk.Frame(parent, bg=P["panel"])
        legend.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 18), pady=8)
        inner = tk.Frame(legend, bg=P["panel"])
        inner.pack(expand=True)
        for key in (CELL_FREE, CELL_OBSTACLE, CELL_CLOSED, CELL_OPEN,
                    CELL_RHS_ONLY, CELL_CURRENT, CELL_AFFECTED, CELL_PATH,
                    CELL_START, CELL_GOAL):
            row = tk.Frame(inner, bg=P["panel"])
            row.pack(anchor="w", pady=3)
            chip = tk.Canvas(row, width=16, height=16, highlightthickness=1,
                             highlightbackground=P["border"], bg=P["panel"])
            chip.create_rectangle(1, 1, 15, 15, fill=STATE_COLORS[key], outline="")
            chip.pack(side=tk.LEFT, padx=(0, 8))
            tk.Label(row, text=STATE_NAMES[key], bg=P["panel"], fg=P["muted"],
                     font=(FONT, 10)).pack(side=tk.LEFT)

    # ================================================================ RIGHT
    def _build_right_panel(self, parent):
        outer = tk.Frame(parent, bg=P["panel"], highlightbackground=P["border"],
                         highlightthickness=1)
        outer.grid(row=0, column=1, sticky="nsew")
        outer.configure(width=450)
        outer.grid_propagate(False)
        outer.grid_columnconfigure(0, weight=1)
        outer.grid_rowconfigure(3, weight=1)
        PX = 22

        def card(host):
            return tk.Frame(host, bg=P["card"], highlightbackground=P["border_soft"],
                            highlightthickness=1)

        def small_caps(host, text, colour):
            return tk.Label(host, text=text, bg=P["card"], fg=colour,
                            font=(FONT, 8, "bold"))

        # ---- header ----
        header = tk.Frame(outer, bg=P["panel"])
        header.grid(row=0, column=0, sticky="ew", padx=PX, pady=(18, 0))
        tk.Label(header, text="Results", bg=P["panel"], fg=P["text"],
                 font=(FONT, 17, "bold")).pack(side=tk.LEFT)
        self.status_pill = tk.Label(header, text="IDLE", bg=P["border"],
                                    fg=P["muted"], font=(FONT, 9, "bold"),
                                    padx=14, pady=5)
        self.status_pill.pack(side=tk.RIGHT)
        tk.Label(outer, text="Live search metrics and current cell",
                 bg=P["panel"], fg=P["muted"], font=(FONT, 9)).grid(
                     row=1, column=0, sticky="w", padx=PX, pady=(2, 14))

        # ---- three headline metrics ----
        metrics = tk.Frame(outer, bg=P["panel"])
        metrics.grid(row=2, column=0, sticky="ew", padx=PX, pady=(0, 14))
        for i in range(3):
            metrics.grid_columnconfigure(i, weight=1, uniform="metric")
        self.metric_vars: Dict[str, tk.StringVar] = {}
        self.metric_values: Dict[str, tk.Label] = {}

        def metric_card(col, key, label, unit, accent):
            c = card(metrics)
            c.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0))
            tk.Frame(c, bg=accent, height=3).pack(fill=tk.X)
            small_caps(c, label, P["muted"]).pack(anchor="w", padx=14, pady=(10, 0))
            v = tk.StringVar(value="—")
            lbl = tk.Label(c, textvariable=v, bg=P["card"], fg=P["text"],
                           font=(FONT, 24, "bold"), anchor="w")
            lbl.pack(fill=tk.X, padx=14)
            tk.Label(c, text=unit, bg=P["card"], fg=P["dim"],
                     font=(FONT, 8)).pack(anchor="w", padx=14, pady=(0, 10))
            self.metric_vars[key] = v
            self.metric_values[key] = lbl

        metric_card(0, "expanded", "EXPANDED", "vertices expanded", P["cyan"])
        metric_card(1, "path_cost", "PATH COST", "g(robot)", P["green"])
        metric_card(2, "replans", "REPLANS", "edits repaired", P["pink"])

        body = tk.Frame(outer, bg=P["panel"])
        body.grid(row=3, column=0, sticky="nsew", padx=PX, pady=(0, 20))
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(1, weight=1)

        # ---- current / inspected cell ----
        cell_card = card(body)
        cell_card.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        top = tk.Frame(cell_card, bg=P["card"])
        top.pack(fill=tk.X, padx=16, pady=(12, 2))
        small_caps(top, "CURRENT / INSPECTED CELL", P["cyan"]).pack(side=tk.LEFT)
        self.cell_state_pill = tk.Label(top, text="—", bg=P["border"],
                                        fg=P["muted"], font=(FONT, 8, "bold"),
                                        padx=10, pady=2)
        self.cell_state_pill.pack(side=tk.RIGHT)
        self.cell_coord_var = tk.StringVar(value="no cell inspected")
        tk.Label(cell_card, textvariable=self.cell_coord_var, bg=P["card"],
                 fg=P["text"], font=(MONO, 15, "bold"), anchor="w").pack(
                     fill=tk.X, padx=16, pady=(2, 10))
        tk.Frame(cell_card, bg=P["border_soft"], height=1).pack(fill=tk.X)

        grh = tk.Frame(cell_card, bg=P["card"])
        grh.pack(fill=tk.X, pady=(0, 2))
        self.grh_vars: Dict[str, tk.StringVar] = {}
        items = [("g", P["green"], "G · cost to goal"),
                 ("rhs", P["purple"], "RHS · lookahead"),
                 ("key", P["orange"], "KEY · priority")]
        for col, (key, colour, name) in enumerate(items):
            grh.grid_columnconfigure(col * 2, weight=1, uniform="grh")
            sub = tk.Frame(grh, bg=P["card"])
            sub.grid(row=0, column=col * 2, sticky="nsew")
            small_caps(sub, name, colour).pack(anchor="w", padx=14, pady=(10, 0))
            v = tk.StringVar(value="—")
            tk.Label(sub, textvariable=v, bg=P["card"], fg=P["text"],
                     font=(MONO, 13, "bold"), anchor="w").pack(
                         anchor="w", padx=14, pady=(2, 12))
            self.grh_vars[key] = v
            if col < 2:
                tk.Frame(grh, bg=P["border_soft"], width=1).grid(
                    row=0, column=col * 2 + 1, sticky="ns", pady=8)

        # ---- recent runs table ----
        runs_card = card(body)
        runs_card.grid(row=1, column=0, sticky="nsew")
        runs_card.grid_columnconfigure(0, weight=1)
        runs_card.grid_rowconfigure(1, weight=1)
        rtop = tk.Frame(runs_card, bg=P["card"])
        rtop.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))
        small_caps(rtop, "RECENT RUNS", P["cyan"]).pack(side=tk.LEFT)
        self.runs_count_pill = tk.Label(rtop, text="0", bg=P["border"],
                                        fg=P["muted"], font=(FONT, 8, "bold"),
                                        padx=10, pady=2)
        self.runs_count_pill.pack(side=tk.RIGHT)

        rbody = tk.Frame(runs_card, bg=P["card"])
        rbody.grid(row=1, column=0, sticky="nsew", padx=1, pady=(0, 1))
        rbody.grid_columnconfigure(0, weight=1)
        rbody.grid_rowconfigure(0, weight=1)
        cols = (("grid", "GRID", 56, "w"), ("heur", "HEUR", 46, "w"),
                ("obst", "OBST", 36, "e"), ("exp", "EXP", 54, "e"),
                ("repl", "REPL", 34, "e"), ("cost", "COST", 40, "e"),
                ("init", "INIT", 56, "e"), ("rplan", "REPLAN", 56, "e"))
        self.history_tree = ttk.Treeview(
            rbody, columns=[c[0] for c in cols], show="headings",
            style="Dark.Treeview", selectmode="none", height=6)
        for key, text, w, anc in cols:
            self.history_tree.heading(key, text=text, anchor=anc)
            self.history_tree.column(key, width=w, minwidth=w, anchor=anc,
                                     stretch=False)
        self.history_tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(rbody, orient="vertical",
                               command=self.history_tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.history_tree.configure(yscrollcommand=scroll.set)
        self.history_tree.tag_configure("odd", background=P["card"])
        self.history_tree.tag_configure("even", background=P["card_alt"])
        self.history_tree.tag_configure("latest", background=P["card_alt"],
                                        foreground=P["cyan"])
        self.history_tree.tag_configure("empty", foreground=P["dim"])

        # ---- secondary stats ----
        stats = tk.Frame(body, bg=P["panel"])
        stats.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        for i in range(3):
            stats.grid_columnconfigure(i, weight=1, uniform="stat")
        self.stats_vars: Dict[str, tk.StringVar] = {}

        def stat_card(col, key, label, accent):
            c = card(stats)
            c.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 8, 0))
            tk.Frame(c, bg=accent, height=2).pack(fill=tk.X)
            small_caps(c, label, P["muted"]).pack(anchor="w", padx=12, pady=(8, 0))
            v = tk.StringVar(value="—")
            tk.Label(c, textvariable=v, bg=P["card"], fg=accent,
                     font=(MONO, 13, "bold")).pack(anchor="w", padx=12, pady=(2, 9))
            self.stats_vars[key] = v

        stat_card(0, "queue", "OPEN QUEUE", P["orange"])
        stat_card(1, "affected", "LAST EDIT", P["pink"])
        stat_card(2, "replan_ms", "REPLAN TIME", P["green"])

    # ================================================================ RENDER
    def _redraw(self):
        render_state(self.map_ax, self.grid, self.search, self.inspect_cell,
                     title=f"D* Lite  ·  {self.heur_var.get()}  ·  "
                           f"{self.grid.size}×{self.grid.size}",
                     show_numbers=self.numbers_var.get())
        self.map_fig.tight_layout(pad=1.0)
        self.map_canvas.draw_idle()

    def _refresh_all(self):
        self._update_status()
        self._refresh_cell_info()
        self._redraw()

    def _on_numbers_toggle(self):
        if self.numbers_var.get() and self.grid.size > LABEL_GRID_MAX:
            self._set_message("info", f"Cell numbers are drawn on grids up to "
                                      f"{LABEL_GRID_MAX}×{LABEL_GRID_MAX} only.")
        elif self.numbers_var.get():
            self._set_message("info", "Cell numbers: top = g, bottom = rhs "
                                      "(∞ = not reached).")
        self._redraw()

    # ================================================================ CLICK
    def _on_map_click(self, event):
        if event.inaxes != self.map_ax or event.xdata is None or event.ydata is None:
            return
        r, c = int(round(event.ydata)), int(round(event.xdata))
        if not (0 <= r < self.grid.size and 0 <= c < self.grid.size):
            return
        cell = (r, c)
        mode = self.edit_var.get()

        if mode == MODE_INSPECT:
            self.inspect_cell = cell
            self._set_message("info", self._describe_cell(cell))
            self._refresh_all()
            return

        if mode in (MODE_START, MODE_GOAL):
            ok, text = (self.grid.set_start(cell) if mode == MODE_START
                        else self.grid.set_goal(cell))
            if ok:
                self._reset_search()
                self._set_message("info", text + " Search reset.")
            else:
                self._set_message("warning", text)
            self._refresh_all()
            return

        # PLACE / REMOVE: incremental replan if a search exists
        cells, text = self.grid.paint(cell, self._brush())
        if not cells:
            self._set_message("warning", text)
            return
        if self.search is not None:
            self.search.notify_edges_changed(cells)
            self._set_message("success",
                              f"{text}  ·  replanning · "
                              f"{len(self.search.affected)} cell(s) affected")
            self._refresh_all()
            self._start_loop()
        else:
            self._set_message("info", text)
            self._refresh_all()

    def _describe_cell(self, cell):
        g = self.grid
        if cell == g.start:
            return f"{cell}: ROBOT"
        if cell == g.goal:
            return f"{cell}: GOAL"
        if g.state[cell] == OBSTACLE:
            return f"{cell}: OBSTACLE"
        s = self.search
        if s is None:
            return f"{cell}: free (no search yet)"
        gv, rv = s.g_at(cell), s.rhs_at(cell)
        if cell in s.path:
            return f"{cell}: on path (g={gv:.1f})"
        if gv > rv:
            return f"{cell}: over-consistent, queued"
        if gv < rv:
            return f"{cell}: under-consistent, queued"
        if gv < INF:
            return f"{cell}: consistent (g={gv:.1f})"
        return f"{cell}: not reached yet"

    def _refresh_cell_info(self):
        s = self.search
        cell = self.inspect_cell
        if cell is None and s is not None and s.current is not None:
            cell = s.current
        if cell is None:
            self.cell_coord_var.set("no cell inspected")
            self.cell_state_pill.config(text="—", bg=P["border"], fg=P["muted"])
            for k in ("g", "rhs", "key"):
                self.grh_vars[k].set("—")
            return

        r, c = cell
        self.cell_coord_var.set(f"({r}, {c})")
        g = self.grid
        if cell == g.start:
            state, colour = "ROBOT", P["green"]
        elif cell == g.goal:
            state, colour = "GOAL", P["red"]
        elif g.state[r, c] == OBSTACLE:
            state, colour = "OBSTACLE", P["border"]
        elif s is not None and s.g_at(cell) > s.rhs_at(cell) + EPS:
            state, colour = "OVER-CONSISTENT", P["orange"]
        elif s is not None and s.g_at(cell) < s.rhs_at(cell) - EPS:
            state, colour = "UNDER-CONSISTENT", P["purple"]
        else:
            state, colour = "CONSISTENT", P["border"]
        self.cell_state_pill.config(text=state, bg=colour, fg="white")

        gv = rv = kv = "—"
        if s is not None:
            g_v, r_v = s.g_at(cell), s.rhs_at(cell)
            gv = "∞" if g_v >= INF else f"{g_v:.2f}"
            rv = "∞" if r_v >= INF else f"{r_v:.2f}"
            key = s.key_at(cell)
            if key is not None:
                kv = f"{key[0]:.1f}, {key[1]:.1f}"
        self.grh_vars["g"].set(gv)
        self.grh_vars["rhs"].set(rv)
        self.grh_vars["key"].set(kv)

    # ================================================================ CONTROL
    def _new_search(self):
        diagonal = (self.heur_var.get() == HEUR_OCTILE)
        self.search = DStarLite(self.grid, diagonal)

    def _reset_search(self):
        self._pause()
        self.search = None
        self.inspect_cell = None

    def _apply_grid_size(self):
        self._pause()
        size = max(MIN_GRID_SIZE, min(MAX_GRID_SIZE, int(self.size_var.get())))
        self.grid = Grid(size)
        self.search = None
        self.inspect_cell = None
        self._set_message("info", f"New {size}×{size} grid.")
        self._refresh_history()
        self._refresh_all()

    def _on_heuristic_change(self):
        self._reset_search()
        self._set_message("info", f"Heuristic: {self.heur_var.get()}.")
        self._refresh_all()

    def _random_obstacles(self):
        self._pause()
        t0 = time.perf_counter()
        count = self.grid.regenerate_random(self.density_var.get() / 100.0,
                                            self._seed(), self.ensure_var.get())
        self.search = None
        pct = 100.0 * count / (self.grid.size ** 2)
        self._set_message("info", f"Generated {count:,} obstacles "
                                  f"({pct:.1f}% of cells, density slider "
                                  f"{self.density_var.get()}%)"
                                  f"{' · path guaranteed' if self.ensure_var.get() else ''}"
                                  f" · {(time.perf_counter() - t0) * 1000:.0f} ms.")
        self._refresh_all()

    def _clear_obstacles(self):
        self._pause()
        n = self.grid.clear_obstacles()
        self.search = None
        self._set_message("info", f"Cleared {n:,} obstacles.")
        self._refresh_all()

    def _run(self):
        """Plan (or finish repairing) the path, animated."""
        if self.running:
            return
        errors = self.grid.validate()
        if errors:
            self._set_message("error", " ".join(errors))
            return
        if self.search is None:
            self._new_search()
        elif not self.search.needs_repair():
            self._set_message("info", "Already planned. Edit obstacles to trigger a "
                                      "replan, or press Restart.")
            return
        self._start_loop()

    def _start_loop(self):
        self.running = True
        self._cancel_timer()
        self._loop()

    def _cancel_timer(self):
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _pause_clicked(self):
        self._pause()
        self._redraw()

    def _pause(self):
        self.running = False
        self._cancel_timer()

    def _finish_search(self):
        s = self.search
        level = "success" if s.status == SearchStatus.FOUND else "warning"
        self._set_message(level, self._final_message())
        self._log_run()

    def _batch(self):
        """Vertices expanded per animation tick (more on big maps)."""
        n = self.grid.size
        return max(BATCH_PER_TICK, (n * n) // 400)

    def _step_once(self):
        self._pause()
        errors = self.grid.validate()
        if errors:
            self._set_message("error", " ".join(errors))
            return
        if self.search is None:
            self._new_search()
        if self.search.step():
            self._set_message("info", f"Expanded {self.search.current}")
        else:
            self._finish_search()
        self._refresh_all()

    def _run_instant(self):
        """Run the planner to completion in one go (best for big maps)."""
        self._pause()
        errors = self.grid.validate()
        if errors:
            self._set_message("error", " ".join(errors))
            return
        if self.search is None:
            self._new_search()
        elif not self.search.needs_repair():
            self._set_message("info", "Already planned. Edit obstacles to trigger a "
                                      "replan, or press Restart.")
            return
        self._set_message("info", "Planning\u2026")
        self.root.update_idletasks()
        self.search.run()
        self._finish_search()
        self._refresh_all()

    def _step_robot(self):
        """Move the robot one cell along the current path (needs a finished plan)."""
        s = self.search
        if s is None or s.status not in (SearchStatus.FOUND,):
            self._set_message("warning", "Plan a path first.")
            return
        if s.needs_repair():
            self._set_message("warning", "Replanning not finished yet.")
            return
        if s.s_start == s.goal:
            self._set_message("success", "The robot has reached the goal.")
            return
        if len(s.path) < 2:
            self._set_message("warning", "No path to follow.")
            return
        nxt = s.path[1]
        if self.grid.state[nxt] == OBSTACLE:
            self._set_message("warning", f"Next cell {nxt} is blocked.")
            return
        self.grid.start = nxt          # keep the grid's robot position in sync
        s.move_start(nxt)
        s.affected.clear()
        s._build_path()
        if nxt == s.goal:
            self._set_message("success", "The robot has reached the goal.")
        else:
            self._set_message("info", f"Robot moved to {nxt}.")
        self._refresh_all()

    def _restart(self):
        self._pause()
        self.grid.start = self.grid.start0
        self.search = None
        self._set_message("info", "Search reset. Press Plan.")
        self._refresh_all()

    def _loop(self):
        self._after_id = None
        if not self.running:
            return
        s = self.search
        if s is None:
            self._pause()
            return
        done = s.run(self._batch())
        if done:
            self._pause()
            self._finish_search()
        else:
            self._set_message("info", f"Expanded {s.current}")
        self._refresh_all()
        if self.running:
            self._after_id = self.root.after(max(1, self.delay_var.get()), self._loop)

    def _final_message(self):
        s = self.search
        if s is None:
            return ""
        n = self.grid.size
        if s.status == SearchStatus.FOUND:
            cost_str = (f"{int(round(s.path_cost)):,}"
                        if self.heur_var.get() == HEUR_MANHATTAN
                        else f"{s.path_cost:,.2f}")
            return (f"Path found · {n}×{n} · cost {cost_str} · "
                    f"{len(s.path):,} cells · {s.expanded:,} expanded · "
                    f"{s.replans:,} replans · "
                    f"initial {fmt_ms(s.initial_time*1000)} · "
                    f"replan {fmt_ms(s.replan_time*1000)}")
        return (f"No path exists · {n}×{n} · {s.expanded:,} expanded · "
                f"{s.replans:,} replans · "
                f"replan time {fmt_ms(s.replan_time*1000)}")

    def _log_run(self):
        s = self.search
        if s is None:
            return
        key = (id(s), s.replans, s.expanded, s.s_start)
        if key == self._last_logged:       # don't log the same result twice
            return
        self._last_logged = key
        self.results_log.append({
            "grid": self.grid.size,
            "obst": 100.0 * np.count_nonzero(self.grid.state == OBSTACLE)
                    / (self.grid.size ** 2),
            "heuristic": self.heur_var.get().split(" ")[0][:5],
            "expanded": s.expanded,
            "replans": s.replans,
            "path_cost": s.path_cost,
            "path_len": len(s.path) if s.path else 0,
            "found": s.status == SearchStatus.FOUND,
            "initial_ms": s.initial_time * 1000,
            "replan_ms": s.replan_time * 1000,
        })
        self._refresh_history()

    # ================================================================ STATUS
    def _set_message(self, level, text):
        colours = {"info": P["muted"], "warning": P["orange"],
                   "error": P["red"], "success": P["green"]}
        self.msg_caption.config(text=text, fg=colours.get(level, P["muted"]))

    def _set_metric(self, key, text):
        """Show a headline number, shrinking the font so long values fit the card."""
        self.metric_vars[key].set(text)
        n = len(text)
        size = 24 if n <= 4 else 21 if n == 5 else 18 if n == 6 else 15
        self.metric_values[key].config(font=(FONT, size, "bold"))

    def _update_status(self):
        s = self.search
        if s is None or s.status == SearchStatus.IDLE:
            pill = ("IDLE", P["border"], P["muted"])
        elif s.status == SearchStatus.FOUND:
            pill = ("PATH FOUND", P["green"], "#062815")
        elif s.status == SearchStatus.NO_PATH:
            pill = ("NO PATH", P["red"], "#2a0606")
        else:
            pill = ("REPLANNING" if s.replans else "PLANNING", P["pink"], "#2a0620")
        self.status_pill.config(text=pill[0], bg=pill[1], fg=pill[2])

        if s is None:
            self.stats_vars["queue"].set("0")
            self.stats_vars["affected"].set("0")
            self.stats_vars["replan_ms"].set("—")
            self._set_metric("expanded", "0")
            self._set_metric("path_cost", "—")
            self._set_metric("replans", "0")
            self.metric_values["path_cost"].config(fg=P["text"])
            return

        self.stats_vars["queue"].set(f"{s.n_queue:,}")
        self.stats_vars["affected"].set(f"{len(s.affected):,}")
        self.stats_vars["replan_ms"].set(fmt_ms(s.replan_time * 1000))
        self._set_metric("expanded", f"{s.expanded:,}")
        self._set_metric("replans", f"{s.replans:,}")

        if s.status == SearchStatus.FOUND:
            if self.heur_var.get() == HEUR_MANHATTAN:
                self._set_metric("path_cost", f"{int(round(s.path_cost)):,}")
            else:
                self._set_metric("path_cost", f"{s.path_cost:,.2f}")
            self.metric_values["path_cost"].config(fg=P["green"])
        else:
            self._set_metric("path_cost", "—")
            self.metric_values["path_cost"].config(fg=P["text"])

    def _refresh_history(self):
        tree = self.history_tree
        tree.delete(*tree.get_children())
        self.runs_count_pill.config(text=str(len(self.results_log)))
        if not self.results_log:
            tree.insert("", "end", values=("No runs yet", "", "", "", "", "", "", ""),
                        tags=("empty",))
            return
        for i, row in enumerate(reversed(self.results_log[-50:])):   # newest first
            if row["found"]:
                cost = (f"{int(round(row['path_cost'])):,}"
                        if row["heuristic"] == "Manha"
                        else f"{row['path_cost']:,.2f}")
            else:
                cost = "—"
            tag = "latest" if i == 0 else ("even" if i % 2 else "odd")
            tree.insert("", "end", tags=(tag,), values=(
                f"{row['grid']}x{row['grid']}", row["heuristic"],
                f"{row['obst']:.0f}%", f"{row['expanded']:,}",
                f"{row['replans']:,}", cost,
                fmt_ms(row["initial_ms"]), fmt_ms(row["replan_ms"])))
        tree.yview_moveto(0)


# =============================================================================
# ENTRY
# =============================================================================
def main():
    if not GUI_AVAILABLE:
        print("This application needs a desktop display and tkinter, which were "
              "not found here. Run it on a computer with a display:\n"
              "  python dstar_lite.py")
        return
    root = tk.Tk()
    DStarLiteApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
