"""
A* Pathfinding Visualizer + Simulator  (grids up to 500 x 500)
Single file. Three ways to run:

  GUI (needs a desktop):   python A_star.py
  Headless simulation:     python A_star.py --headless --size 500 --density 25 --seed 1 \
                                --heuristic octile --png result.png
  Benchmark (no display):  python A_star.py --benchmark 5 --size 200 --density 25
  Jupyter / Colab:         from A_star import animate_notebook
                           animate_notebook(size=20, density=25, seed=3, diagonal=False)

Notes on big maps
  * Obstacles are placed independently at random with the chosen density.  On a
    large grid a route stops existing once the density gets close to the
    percolation threshold (about 40 %), so "No path exists" is a correct answer.
  * Tick "Guarantee path" (CLI: --guarantee-path) to open the fewest obstacles
    needed to make the map solvable.
  * Use the same Seed + Density + Grid size in the A* and D* Lite programs to
    get the identical obstacle map in both.
"""
from __future__ import annotations

import argparse
import heapq
import math
import os
import random
import sys
import time
from collections import deque
from enum import Enum
from typing import Dict, List, Optional, Tuple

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
_FORCE_HEADLESS = any(a in sys.argv for a in ("--headless", "--benchmark"))
GUI_AVAILABLE = TK_OK and not _NO_DISPLAY and "ipykernel" not in sys.modules \
    and not _FORCE_HEADLESS

if GUI_AVAILABLE:
    matplotlib.use("TkAgg")
elif "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
# (inside Jupyter we keep the notebook's own inline backend)

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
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

CELL_FREE, CELL_OBSTACLE, CELL_OPEN, CELL_CLOSED = 0, 1, 2, 3
CELL_PATH, CELL_START, CELL_GOAL, CELL_CURRENT = 4, 5, 6, 7

STATE_COLORS = {
    CELL_FREE:     "#ffffff",
    CELL_OBSTACLE: "#0a1526",
    CELL_OPEN:     "#fbbf24",
    CELL_CLOSED:   "#3b82f6",
    CELL_PATH:     "#ddd6fe",
    CELL_START:    "#22c55e",
    CELL_GOAL:     "#ef4444",
    CELL_CURRENT:  "#fb8500",
}
STATE_NAMES = {
    CELL_FREE: "Free", CELL_OBSTACLE: "Obstacle", CELL_OPEN: "Open (frontier)",
    CELL_CLOSED: "Explored", CELL_PATH: "Final path", CELL_START: "Start",
    CELL_GOAL: "Goal", CELL_CURRENT: "Current",
}

P = {
    "bg": "#07111f", "panel": "#0d1b2e", "card": "#0a1930", "card_alt": "#12263f",
    "border": "#16304e", "border_soft": "#1b3a5c", "text": "#eef8ff",
    "muted": "#7fa8c9", "dim": "#4a6b8a", "cyan": "#3fc7ff", "cyan_dark": "#1f9fd9",
    "green": "#22c55e", "red": "#ef4444", "orange": "#fb8500", "purple": "#a855f7",
}
FONT = "Segoe UI"
MONO = "Consolas"
S8, S16, S24 = 8, 16, 24

DEFAULT_DELAY_MS = 120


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
        self.start: Tuple[int, int] = (0, 0)
        self.goal: Tuple[int, int] = (self.size - 1, self.size - 1)

    def in_bounds(self, cell):
        r, c = cell
        return 0 <= r < self.size and 0 <= c < self.size

    def toggle_obstacle(self, cell):
        r, c = cell
        if not self.in_bounds(cell):
            return False, "Out of bounds."
        if cell == self.start:
            return False, "Cannot place on start."
        if cell == self.goal:
            return False, "Cannot place on goal."
        if self.state[r, c] == OBSTACLE:
            self.state[r, c] = FREE
            return True, f"Obstacle removed at {cell}."
        self.state[r, c] = OBSTACLE
        return True, f"Obstacle placed at {cell}."

    def set_start(self, cell):
        r, c = cell
        if not self.in_bounds(cell):
            return False, "Out of bounds."
        if self.state[r, c] == OBSTACLE:
            return False, "Cell is an obstacle."
        if cell == self.goal:
            return False, "Start and goal cannot be the same."
        self.start = cell
        return True, f"Start = {cell}."

    def set_goal(self, cell):
        r, c = cell
        if not self.in_bounds(cell):
            return False, "Out of bounds."
        if self.state[r, c] == OBSTACLE:
            return False, "Cell is an obstacle."
        if cell == self.start:
            return False, "Start and goal cannot be the same."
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
                return [], "Cannot place on start."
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
        moves = MOVES_8 if diagonal else MOVES_4
        r, c = cell
        out = []
        for dr, dc in moves:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.size and 0 <= nc < self.size):
                continue
            if self.state[nr, nc] == OBSTACLE:
                continue
            # no corner cutting through diagonal gaps
            if diagonal and dr != 0 and dc != 0:
                if (self.state[r + dr, c] == OBSTACLE or
                        self.state[r, c + dc] == OBSTACLE):
                    continue
            out.append((nr, nc))
        return out

    @staticmethod
    def move_cost(a, b):
        dr = abs(a[0] - b[0])
        dc = abs(a[1] - b[1])
        return 1.0 if (dr + dc) == 1 else math.sqrt(2)

    def validate(self):
        errs = []
        if not self.in_bounds(self.start):
            errs.append("Start out of bounds.")
        if not self.in_bounds(self.goal):
            errs.append("Goal out of bounds.")
        if errs:
            return errs
        if self.state[self.start] == OBSTACLE:
            errs.append("Start is on an obstacle.")
        if self.state[self.goal] == OBSTACLE:
            errs.append("Goal is on an obstacle.")
        if self.start == self.goal:
            errs.append("Start equals goal.")
        return errs


# =============================================================================
# A* SEARCH
# =============================================================================
class SearchStatus(Enum):
    IDLE = "Idle"
    RUNNING = "Running"
    FOUND = "Path found"
    NO_PATH = "No path"


class AStarSearch:
    """A* on a flat-index grid.  The hot loop avoids numpy scalars, tuples and
    method calls so that 500 x 500 maps are practical in pure Python.

    mark[i] : 0 = never seen, 1 = open (frontier), 2 = closed (expanded)
    Heap entries are (f, h, index); ties on f prefer the smaller h.
    """

    def __init__(self, grid: Grid, diagonal: bool = False):
        self.grid = grid
        self.diagonal = diagonal
        n = self.n = grid.size
        N = n * n
        self.mv = grid.mv
        self.moves = MOVES_8_C if diagonal else MOVES_4_C
        self._k = (SQRT2 - 2.0) if diagonal else 0.0   # octile vs manhattan
        self.start = grid.start
        self.goal = grid.goal
        self.si = grid.start[0] * n + grid.start[1]
        self.gi = grid.goal[0] * n + grid.goal[1]

        self.g = [INF] * N
        self.parent = [-1] * N
        self.mark = bytearray(N)

        h0 = self.h_at(self.start)
        self.g[self.si] = 0.0
        self.mark[self.si] = 1
        self.heap = [(h0, h0, self.si)]
        self.n_open = 1
        self.n_discovered = 1

        self.current: Optional[Tuple[int, int]] = None
        self.expanded = 0
        self.path: List[Tuple[int, int]] = []
        self.path_cost = 0.0
        self.status = SearchStatus.IDLE

        self.algorithm_time = 0.0   # time spent inside step() only
        self.total_time = 0.0       # wall clock incl. animation
        self._wall_start = time.perf_counter()

    # ------------------------------------------------------------ read-outs
    def h_at(self, cell) -> float:
        dr = abs(cell[0] - self.goal[0])
        dc = abs(cell[1] - self.goal[1])
        return dr + dc + self._k * (dr if dr < dc else dc)

    def g_at(self, cell):
        v = self.g[cell[0] * self.n + cell[1]]
        return None if v >= INF else v

    def f_at(self, cell):
        v = self.g_at(cell)
        return None if v is None else v + self.h_at(cell)

    def mark_at(self, cell) -> int:
        return self.mark[cell[0] * self.n + cell[1]]

    @property
    def finished(self):
        return self.status in (SearchStatus.FOUND, SearchStatus.NO_PATH)

    @property
    def open_count(self):
        return self.n_open

    # ------------------------------------------------------------ search
    def step(self, max_expansions: int = 1) -> int:
        """Expand up to `max_expansions` real nodes (stale heap entries are
        skipped).  Returns how many nodes were expanded."""
        t0 = time.perf_counter()
        done = 0
        try:
            if self.finished:
                return 0
            self.status = SearchStatus.RUNNING
            heap, g, parent, mark, mv = (self.heap, self.g, self.parent,
                                         self.mark, self.mv)
            n, moves, k, gi = self.n, self.moves, self._k, self.gi
            gr, gc = self.goal
            pop, push = heapq.heappop, heapq.heappush

            while done < max_expansions:
                while heap:                                  # next valid entry
                    f, h, i = pop(heap)
                    if mark[i] == 2 or f > g[i] + h + 1e-9:
                        continue                             # stale
                    break
                else:
                    self.status = SearchStatus.NO_PATH
                    return done

                mark[i] = 2
                self.n_open -= 1
                self.expanded += 1
                done += 1
                r, c = divmod(i, n)
                self.current = (r, c)
                if i == gi:
                    self._finalize()
                    return done

                gcur = g[i]
                for dr, dc, cost in moves:
                    nr = r + dr
                    nc = c + dc
                    if nr < 0 or nr >= n or nc < 0 or nc >= n:
                        continue
                    j = nr * n + nc
                    if mv[j] or mark[j] == 2:
                        continue
                    # no corner cutting through diagonal gaps
                    if dr and dc and (mv[(r + dr) * n + c] or mv[r * n + nc]):
                        continue
                    t = gcur + cost
                    if t < g[j]:
                        g[j] = t
                        parent[j] = i
                        ddr = nr - gr if nr > gr else gr - nr
                        ddc = nc - gc if nc > gc else gc - nc
                        h = ddr + ddc + k * (ddr if ddr < ddc else ddc)
                        if mark[j] == 0:
                            mark[j] = 1
                            self.n_open += 1
                            self.n_discovered += 1
                        push(heap, (t + h, h, j))
            return done
        finally:
            self.algorithm_time += time.perf_counter() - t0

    def run_to_end(self, max_steps: int = 10_000_000_000):
        self.step(max_steps)
        self.finalize_total_time()
        return self

    def _finalize(self):
        self.status = SearchStatus.FOUND
        n = self.n
        path = []
        i = self.gi
        while i != -1:
            path.append(divmod(i, n))
            i = self.parent[i]
        self.path = path[::-1]
        self.path_cost = self.g[self.gi]

    def finalize_total_time(self):
        self.total_time = time.perf_counter() - self._wall_start


# =============================================================================
# RENDERING (shared by GUI, PNG, GIF and notebook)
# =============================================================================
def build_color_map(grid: Grid, search: Optional[AStarSearch]):
    n = grid.size
    color = np.full((n, n), CELL_FREE, dtype=np.int8)
    if search is not None:
        mark = np.frombuffer(search.mark, dtype=np.uint8).reshape(n, n)
        color[mark == 1] = CELL_OPEN
        color[mark == 2] = CELL_CLOSED
        if search.current is not None:
            color[search.current] = CELL_CURRENT
        if search.path:
            p = np.asarray(search.path)
            color[p[:, 0], p[:, 1]] = CELL_PATH
    color[grid.state == OBSTACLE] = CELL_OBSTACLE
    color[grid.start] = CELL_START
    color[grid.goal] = CELL_GOAL
    return color


_PATH_CMAP = LinearSegmentedColormap.from_list(
    "route", ["#4ade80", "#22d3ee", "#c084fc", "#f472b6"])
_CMAP = ListedColormap([STATE_COLORS[k] for k in range(8)])
_NORM = BoundaryNorm(np.arange(-0.5, 8.5, 1.0), _CMAP.N)


def render_state(ax, grid: Grid, search: Optional[AStarSearch],
                 inspect_cell=None, title="", dark=True,
                 show_numbers=False, robot=None):
    """Draw the grid.

    show_numbers : print f/g/h inside cells (off by default -> clean view)
    robot        : (row, col) of the robot marker, or None
    """
    n = grid.size
    ax.clear()
    ax.imshow(build_color_map(grid, search), cmap=_CMAP, norm=_NORM,
              interpolation="nearest")

    if n <= 60:
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color=P["border"] if dark else "#cbd5e1",
                linewidth=0.4, alpha=0.35 if dark else 0.8)

    # S / G letters are always shown; f/g/h numbers only if requested
    if n <= 40:
        fs = max(7, min(14, int(200 / n)))
        for cell, letter in ((grid.start, "S"), (grid.goal, "G")):
            ax.text(cell[1], cell[0], letter, ha="center", va="center",
                    fontsize=fs + 2, color="white", fontweight="bold", zorder=8,
                    path_effects=[pe.withStroke(linewidth=3, foreground="#0a1526")])
    else:      # letters would be unreadable: use big round markers instead
        for cell, col in ((grid.start, STATE_COLORS[CELL_START]),
                          (grid.goal, STATE_COLORS[CELL_GOAL])):
            ax.scatter([cell[1]], [cell[0]], s=max(45, min(150, 9000 / n)),
                       c=col, edgecolors="white", linewidths=1.6, zorder=9,
                       clip_on=False)

    if show_numbers and search is not None and n <= LABEL_GRID_MAX:
        nfs = max(6, min(9, int(150 / n)))
        for r in range(n):
            for c in range(n):
                cell = (r, c)
                if cell == grid.start or cell == grid.goal:
                    continue
                fv = search.f_at(cell)
                if fv is None:
                    continue
                ax.text(c, r, f"{fv:.0f}", ha="center", va="center",
                        fontsize=nfs, color="#0f172a", fontweight="bold",
                        zorder=5)

    # ---- final path: dark casing + gradient route + waypoint dots ----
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

    # ---- robot marker ----
    if robot is not None:
        ax.plot([robot[1]], [robot[0]], marker="o", markersize=max(8, 300 / n),
                markerfacecolor="#fb8500", markeredgecolor="white",
                markeredgewidth=2.5, zorder=9, clip_on=False)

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
    for s in ax.spines.values():
        s.set_visible(False)
    fg = P["text"] if dark else "#0f172a"
    if search is not None and search.status == SearchStatus.FOUND:
        ax.set_title(f"\u2713  PATH FOUND   \u00B7   {n}\u00D7{n}   \u00B7   "
                     f"cost {search.path_cost:.2f}   \u00B7   {len(search.path)} cells",
                     fontsize=12, color=P["green"], fontweight="bold", pad=8)
    elif search is not None and search.status == SearchStatus.NO_PATH:
        ax.set_title(f"NO PATH EXISTS   \u00B7   {n}\u00D7{n}", fontsize=12, color=P["red"],
                     fontweight="bold", pad=8)
    else:
        ax.set_title(title, fontsize=11, color=fg, pad=8)


# =============================================================================
# HEADLESS SIMULATION API
# =============================================================================
def make_grid(size=20, density=0.2, seed: Optional[int] = None,
              start=None, goal=None, ensure_path: bool = False) -> Grid:
    g = Grid(size)
    if start:
        g.start = tuple(start)
    if goal:
        g.goal = tuple(goal)
    g.regenerate_random(density, seed, ensure_path)
    return g


def simulate(grid: Grid, diagonal: bool = False) -> AStarSearch:
    errs = grid.validate()
    if errs:
        raise ValueError(" ".join(errs))
    return AStarSearch(grid, diagonal).run_to_end()


def _title(grid, diagonal, search=None):
    h = "Octile (8-way)" if diagonal else "Manhattan (4-way)"
    extra = ""
    if search is not None and search.status == SearchStatus.FOUND:
        extra = f"  ·  cost {search.path_cost:.2f}  ·  {search.expanded} expanded"
    elif search is not None and search.status == SearchStatus.NO_PATH:
        extra = "  ·  NO PATH"
    return f"A*  ·  {h}  ·  {grid.size}×{grid.size}{extra}"


def save_png(grid: Grid, search: AStarSearch, path: str, diagonal: bool):
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor(P["panel"])
    ax.set_facecolor(P["bg"])
    render_state(ax, grid, search, title=_title(grid, diagonal, search))
    fig.tight_layout(pad=1.0)
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_gif(grid: Grid, diagonal: bool, path: str, every: int = 1,
             fps: int = 10, max_frames: int = 400):
    """Step the search and record an animation. Needs Pillow."""
    from matplotlib.animation import PillowWriter
    errs = grid.validate()
    if errs:
        raise ValueError(" ".join(errs))
    search = AStarSearch(grid, diagonal)
    every = max(every, (grid.size * grid.size) // 200)   # keep the GIF short
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor(P["panel"])
    ax.set_facecolor(P["bg"])
    writer = PillowWriter(fps=fps)
    frames = 0
    with writer.saving(fig, path, dpi=80):
        while True:
            search.step(every)
            if frames + 1 >= max_frames:
                search.run_to_end()                  # make the last frame final
            render_state(ax, grid, search, title=_title(grid, diagonal, search))
            fig.tight_layout(pad=1.0)
            writer.grab_frame(facecolor=fig.get_facecolor())
            frames += 1
            if search.finished or frames >= max_frames:
                break
        for _ in range(fps):  # hold final frame ~1 second
            writer.grab_frame(facecolor=fig.get_facecolor())
    plt.close(fig)
    return search


def animate_notebook(size=20, density=25, seed=0, diagonal=False,
                     interval=150, every=1):
    """Jupyter/Colab: returns an interactive HTML animation."""
    from matplotlib.animation import FuncAnimation
    from IPython.display import HTML
    grid = make_grid(size, density / 100.0, seed)
    search = AStarSearch(grid, diagonal)
    every = max(every, (size * size) // 400)
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor(P["panel"])
    ax.set_facecolor(P["bg"])

    def frame(_):
        search.step(every)
        render_state(ax, grid, search, title=_title(grid, diagonal, search))

    n_frames = size * size // max(1, every) + 5
    anim = FuncAnimation(fig, frame, frames=n_frames, interval=interval,
                         repeat=False)
    plt.close(fig)
    return HTML(anim.to_jshtml())


def benchmark(trials: int, size: int, density: float, seed: int = 0,
              ensure_path: bool = False):
    """Compare Manhattan vs Octile on the same random grids."""
    rows = []
    for t in range(trials):
        g = make_grid(size, density, seed + t, ensure_path=ensure_path)
        for diag in (False, True):
            s = simulate(g, diag)
            rows.append((t, "Octile" if diag else "Manhattan", s.status.value,
                         s.expanded, s.path_cost, len(s.path),
                         s.algorithm_time * 1000))
    print(f"{'trial':>5} {'heuristic':<10} {'result':<10} {'expanded':>9} "
          f"{'cost':>8} {'cells':>6} {'ms':>8}")
    for r in rows[:20]:
        print(f"{r[0]:>5} {r[1]:<10} {r[2]:<10} {r[3]:>9} {r[4]:>8.2f} "
              f"{r[5]:>6} {r[6]:>8.2f}")
    if len(rows) > 20:
        print(f"  ... ({len(rows) - 20} more rows)")
    print("\nSummary (grid %dx%d, density %.0f%%, %d trials)" %
          (size, size, density * 100, trials))
    for name in ("Manhattan", "Octile"):
        sub = [r for r in rows if r[1] == name]
        ok = [r for r in sub if r[2] == "Path found"]
        print(f"  {name:<10} solved {len(ok):>3}/{len(sub)}  "
              f"avg expanded {np.mean([r[3] for r in sub]):8.1f}  "
              f"avg cost {np.mean([r[4] for r in ok]) if ok else float('nan'):6.2f}  "
              f"avg time {np.mean([r[6] for r in sub]):6.2f} ms")
    return rows


# =============================================================================
# GUI
# =============================================================================
MODE_PLACE_REMOVE = "Place / Remove"
MODE_START = "Move Start"
MODE_GOAL = "Move Goal"
MODE_INSPECT = "Inspect Cell"
EDIT_MODES = [MODE_PLACE_REMOVE, MODE_START, MODE_GOAL, MODE_INSPECT]

HEUR_MANHATTAN = "Manhattan (4-way)"
HEUR_OCTILE = "Octile (8-way)"
HEURISTICS = [HEUR_MANHATTAN, HEUR_OCTILE]


def fmt_ms(ms):
    return f"{ms:,.1f} ms" if ms < 1000 else f"{ms/1000:,.2f} s"


class AStarApp:
    def __init__(self, root):
        self.root = root
        self.root.title("A* Pathfinding Visualizer")
        self.root.configure(bg=P["bg"])
        self._configure_ttk()

        self.grid = Grid(DEFAULT_GRID_SIZE)
        self.search: Optional[AStarSearch] = None
        self.running = False
        self._after_id = None
        self._robot_id = None
        self.robot_pos = None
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
        style.configure("Vertical.TScrollbar", background=P["panel"],
                        troughcolor=P["bg"], bordercolor=P["bg"],
                        arrowcolor=P["muted"])
        style.configure("Vertical.TScrollbar", background=P["border_soft"],
                        troughcolor=P["card"], bordercolor=P["card"],
                        lightcolor=P["border_soft"], darkcolor=P["border_soft"],
                        arrowcolor=P["muted"])
        style.configure("Dark.Treeview", background=P["card"],
                        fieldbackground=P["card"], foreground=P["text"],
                        borderwidth=0, rowheight=26, font=(MONO, 9))
        style.configure("Dark.Treeview.Heading", background=P["panel"],
                        foreground=P["muted"], relief="flat", borderwidth=0,
                        font=(FONT, 8, "bold"))
        style.map("Dark.Treeview.Heading",
                  background=[("active", P["panel"])])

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
        tk.Label(header, text="A* Pathfinding Visualizer", bg=P["bg"],
                 fg=P["text"], font=(FONT, 20, "bold")).pack(side=tk.LEFT)
        tk.Label(header,
                 text="Grid-based shortest-path search  ·  "
                      "Manhattan & Octile heuristics",
                 bg=P["bg"], fg=P["muted"], font=(FONT, 10)).pack(
                     side=tk.LEFT, padx=(16, 0), pady=(8, 0))

    def _build_main_area(self):
        main = tk.Frame(self.root, bg=P["bg"])
        main.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 16))
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=0, minsize=440)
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
        self.delay_var = tk.IntVar(value=DEFAULT_DELAY_MS)

        # ---- row 1: action buttons ----
        r1 = tk.Frame(body, bg=P["panel"])
        r1.pack(fill=tk.X)

        def action(text, bg, fg, cmd):
            b = self._make_button(r1, text, bg, fg, command=cmd)
            b.configure(font=(FONT, 11, "bold"), padx=16, pady=5)
            b.pack(side=tk.LEFT, padx=(0, 8))
            return b

        self.run_btn = action("▶  Run", P["green"], "#04210f", self._run)
        self.pause_btn = action("❚❚  Pause", "#fbbf24", "#2b1d00",
                                self._pause_clicked)
        action("Restart", "#a78bfa", "#1b1038", self._restart)
        for text, cmd in (("Step", self._step_once), ("Instant", self._run_instant)):
            self._make_button(r1, text, P["bg"], P["text"], border=P["border_soft"],
                              command=cmd).pack(side=tk.LEFT, padx=(0, 8))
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
                side=tk.LEFT, fill=tk.Y, padx=10, pady=6)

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
        for m, txt in ((MODE_PLACE_REMOVE, "Place/Remove"), (MODE_START, "Start"),
                       (MODE_GOAL, "Goal"), (MODE_INSPECT, "Inspect")):
            radio(txt, self.edit_var, m)
        sep()
        label("SHOW")
        self.numbers_var = tk.BooleanVar(value=False)
        self.robot_var = tk.BooleanVar(value=True)
        for txt, var, cmd in (("f-values", self.numbers_var, self._redraw),
                              ("Robot", self.robot_var, None)):
            tk.Checkbutton(r3, text=txt, variable=var, bg=P["card"], fg=P["text"],
                           selectcolor=P["bg"], activebackground=P["card"],
                           activeforeground=P["cyan"], font=(FONT, 10),
                           command=cmd).pack(side=tk.LEFT, padx=(0, 4))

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
        tk.Label(r4, text="cells (Place/Remove)", bg=P["card"], fg=P["dim"],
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
                                    fg=P["muted"], font=(FONT, 11), anchor="w")
        self.msg_caption.pack(side=tk.TOP, fill=tk.X, padx=18, pady=(12, 0))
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
        for key in (CELL_FREE, CELL_OBSTACLE, CELL_OPEN, CELL_CLOSED,
                    CELL_CURRENT, CELL_PATH, CELL_START, CELL_GOAL):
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
        outer.configure(width=440)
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

        metric_card(0, "expanded", "EXPANDED", "nodes popped", P["cyan"])
        metric_card(1, "path_cost", "PATH COST", "g(goal)", P["green"])
        metric_card(2, "path_len", "LENGTH", "cells on path", P["orange"])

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

        fgh = tk.Frame(cell_card, bg=P["card"])
        fgh.pack(fill=tk.X, pady=(0, 2))
        self.fgh_vars: Dict[str, tk.StringVar] = {}
        items = [("f", P["purple"], "F · total"), ("g", P["green"], "G · from start"),
                 ("h", P["orange"], "H · to goal")]
        for col, (key, colour, name) in enumerate(items):
            fgh.grid_columnconfigure(col * 2, weight=1, uniform="fgh")
            sub = tk.Frame(fgh, bg=P["card"])
            sub.grid(row=0, column=col * 2, sticky="nsew")
            small_caps(sub, name, colour).pack(anchor="w", padx=16, pady=(10, 0))
            v = tk.StringVar(value="—")
            tk.Label(sub, textvariable=v, bg=P["card"], fg=P["text"],
                     font=(MONO, 15, "bold"), anchor="w").pack(
                         anchor="w", padx=16, pady=(2, 12))
            self.fgh_vars[key] = v
            if col < 2:
                tk.Frame(fgh, bg=P["border_soft"], width=1).grid(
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
        cols = (("grid", "GRID", 56, "w"), ("heur", "HEURISTIC", 66, "w"),
                ("obst", "OBST", 38, "e"), ("exp", "EXPANDED", 62, "e"),
                ("cost", "COST", 46, "e"), ("cells", "CELLS", 44, "e"),
                ("time", "TIME", 60, "e"))
        self.history_tree = ttk.Treeview(
            rbody, columns=[c[0] for c in cols], show="headings",
            style="Dark.Treeview", selectmode="none", height=6)
        for key, text, w, anc in cols:
            self.history_tree.heading(key, text=text, anchor=anc)
            self.history_tree.column(key, width=w, minwidth=w, anchor=anc,
                                     stretch=(key == "heur"))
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

        stat_card(0, "open", "OPEN SET", P["orange"])
        stat_card(1, "discovered", "DISCOVERED", P["cyan"])
        stat_card(2, "exec", "SEARCH TIME", P["green"])

    # ================================================================ RENDER
    def _redraw(self):
        render_state(self.map_ax, self.grid, self.search, self.inspect_cell,
                     title=f"A*  \u00B7  {self.heur_var.get()}  \u00B7  "
                           f"{self.grid.size}\u00D7{self.grid.size}",
                     show_numbers=self.numbers_var.get(),
                     robot=self.robot_pos)
        self.map_fig.tight_layout(pad=1.0)
        self.map_canvas.draw_idle()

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
            self._refresh_cell_info()
            self._set_message("info", self._describe_cell(cell))
            self._redraw()
            return

        if mode == MODE_PLACE_REMOVE:
            cells, text = self.grid.paint(cell, self._brush())
            changed = bool(cells)
        elif mode == MODE_START:
            changed, text = self.grid.set_start(cell)
        else:
            changed, text = self.grid.set_goal(cell)

        if changed:
            self._pause()
            self.search = None
        self._set_message("info" if changed else "warning", text)
        self._update_status()
        self._refresh_cell_info()
        self._redraw()

    def _describe_cell(self, cell):
        g = self.grid
        if cell == g.start:
            return f"{cell}: START"
        if cell == g.goal:
            return f"{cell}: GOAL"
        if g.state[cell] == OBSTACLE:
            return f"{cell}: OBSTACLE"
        s = self.search
        if s is None:
            return f"{cell}: free (no search)"
        if cell in s.path:
            return f"{cell}: on path"
        m = s.mark_at(cell)
        if m == 2:
            return f"{cell}: expanded"
        if m == 1:
            return f"{cell}: open"
        return f"{cell}: not discovered yet"

    def _refresh_cell_info(self):
        s = self.search
        if self.inspect_cell is not None:
            r, c = self.inspect_cell
        elif s is not None and s.current is not None:
            r, c = s.current
        else:
            self.cell_coord_var.set("no cell inspected")
            self.cell_state_pill.config(text=" \u2014 ", bg=P["border"], fg=P["muted"])
            for k in ("f", "g", "h"):
                self.fgh_vars[k].set("\u2014")
            return

        cell = (r, c)
        self.cell_coord_var.set(f"({r}, {c})")
        g = self.grid
        if cell == g.start:
            state, colour = "START", P["green"]
        elif cell == g.goal:
            state, colour = "GOAL", P["red"]
        elif g.state[r, c] == OBSTACLE:
            state, colour = "OBSTACLE", P["border"]
        else:
            state, colour = "FREE", P["border"]
        self.cell_state_pill.config(text=f" {state} ", bg=colour, fg="white")

        fv = gv = hv = "\u2014"
        if s is not None and s.mark_at(cell) != 0:
            fv = f"{s.f_at(cell):.2f}"
            gv = f"{s.g_at(cell):.2f}"
            hv = f"{s.h_at(cell):.2f}"
        self.fgh_vars["f"].set(fv)
        self.fgh_vars["g"].set(gv)
        self.fgh_vars["h"].set(hv)

    # ================================================================ CONTROL
    def _apply_grid_size(self):
        self._pause()
        size = max(MIN_GRID_SIZE, min(MAX_GRID_SIZE, int(self.size_var.get())))
        self.grid = Grid(size)
        self.search = None
        self.inspect_cell = None
        self._set_message("info", f"New {size}\u00D7{size} grid.")
        self._update_status()
        self._refresh_cell_info()
        self._refresh_history()
        self._redraw()

    def _on_heuristic_change(self):
        self._pause()
        self.search = None
        self._set_message("info", f"Heuristic: {self.heur_var.get()}.")
        self._update_status()
        self._refresh_cell_info()
        self._redraw()

    def _random_obstacles(self):
        self._pause()
        before = self.grid.size
        t0 = time.perf_counter()
        count = self.grid.regenerate_random(self.density_var.get() / 100.0,
                                            self._seed(), self.ensure_var.get())
        self.search = None
        pct = 100.0 * count / (before * before)
        self._set_message("info", f"Generated {count:,} obstacles "
                                  f"({pct:.1f}% of cells, density slider "
                                  f"{self.density_var.get()}%)"
                                  f"{' · path guaranteed' if self.ensure_var.get() else ''}"
                                  f" · {(time.perf_counter() - t0) * 1000:.0f} ms.")
        self._update_status()
        self._refresh_cell_info()
        self._redraw()

    def _clear_obstacles(self):
        self._pause()
        n = self.grid.clear_obstacles()
        self.search = None
        self._set_message("info", f"Cleared {n:,} obstacles.")
        self._update_status()
        self._refresh_cell_info()
        self._redraw()

    def _ensure_search(self) -> bool:
        errors = self.grid.validate()
        if errors:
            self._set_message("error", " ".join(errors))
            return False
        if self.search is None or self.search.finished:
            self.search = AStarSearch(self.grid, self.heur_var.get() == HEUR_OCTILE)
        return True

    def _run(self):
        if self.running:
            return
        self._stop_robot()
        if not self._ensure_search():
            return
        self.running = True
        self._loop()

    def _pause_clicked(self):
        self._pause()
        self._redraw()

    def _pause(self):
        self.running = False
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self._stop_robot()

    # ---- robot walking along the final path ----
    def _stop_robot(self):
        if self._robot_id is not None:
            try:
                self.root.after_cancel(self._robot_id)
            except Exception:
                pass
            self._robot_id = None
        self.robot_pos = None

    def _start_robot(self):
        self._stop_robot()
        s = self.search
        if not (s and s.status == SearchStatus.FOUND and s.path
                and self.robot_var.get()):
            return
        self._robot_tick(0)

    def _robot_tick(self, i):
        self._robot_id = None
        s = self.search
        if s is None or i >= len(s.path):
            return
        self.robot_pos = s.path[i]
        self._redraw()
        if i + 1 < len(s.path):
            stride = max(1, len(s.path) // 60)         # <= ~60 frames
            nxt = min(i + stride, len(s.path) - 1)
            self._robot_id = self.root.after(
                max(20, self.delay_var.get() // 2), lambda: self._robot_tick(nxt))

    def _after_search_step(self):
        s = self.search
        if s.finished:
            s.finalize_total_time()
            level = "success" if s.status == SearchStatus.FOUND else "error"
            self._set_message(level, self._final_message())
            self._log_run()
        else:
            self._set_message("info", f"Expanded {s.current}.")
        self._update_status()
        self._refresh_cell_info()
        self._redraw()
        if s.finished:
            self._start_robot()

    def _step_once(self):
        self._pause()
        if not self._ensure_search():
            return
        self.search.step()
        self._after_search_step()

    def _run_instant(self):
        self._pause()
        if not self._ensure_search():
            return
        self._set_message("info", "Searching\u2026")
        self.root.update_idletasks()
        self.search.run_to_end()
        self._after_search_step()

    def _restart(self):
        self._pause()
        self.search = None
        self._set_message("info", "Search reset. Press RUN.")
        self._update_status()
        self._refresh_cell_info()
        self._redraw()

    def _loop(self):
        self._after_id = None
        if not self.running or self.search is None:
            return
        self.search.step(self._batch())
        if self.search.finished:
            self._pause()
        self._after_search_step()
        if self.running:
            self._after_id = self.root.after(max(1, self.delay_var.get()), self._loop)

    def _batch(self):
        """Nodes expanded per animation tick (more on big maps)."""
        return max(1, (self.grid.size * self.grid.size) // 400)

    def _final_message(self):
        s = self.search
        if s is None:
            return ""
        t = fmt_ms(s.algorithm_time * 1000)
        if s.status == SearchStatus.FOUND:
            return (f"Path found \u00B7 {self.grid.size}\u00D7{self.grid.size} \u00B7 "
                    f"cost {s.path_cost:,.2f} \u00B7 "
                    f"{len(s.path):,} cells \u00B7 {s.expanded:,} expanded \u00B7 "
                    f"search time {t}")
        return (f"No path exists \u00B7 {self.grid.size}\u00D7{self.grid.size} \u00B7 "
                f"{s.expanded:,} expanded \u00B7 search time {t}")

    def _log_run(self):
        s = self.search
        if s is None:
            return
        self.results_log.append({
            "grid": self.grid.size,
            "obst": 100.0 * np.count_nonzero(self.grid.state == OBSTACLE)
                    / (self.grid.size ** 2),
            "heuristic": self.heur_var.get().split(" ")[0],
            "expanded": s.expanded,
            "path_cost": s.path_cost,
            "path_len": len(s.path) if s.path else 0,
            "exec_ms": s.algorithm_time * 1000,
            "found": s.status == SearchStatus.FOUND,
        })
        self._refresh_history()

    # ================================================================ STATUS
    def _set_message(self, level, text):
        colours = {"info": P["muted"], "warning": P["orange"],
                   "error": P["red"], "success": P["green"]}
        self.msg_caption.config(text=text, fg=colours.get(level, P["muted"]))

    def _update_status(self):
        s = self.search
        if s is None:
            pill_text, bg, fg = "IDLE", P["border"], P["muted"]
        elif s.status == SearchStatus.FOUND:
            pill_text, bg, fg = "PATH FOUND", P["green"], "#062815"
        elif s.status == SearchStatus.NO_PATH:
            pill_text, bg, fg = "NO PATH", P["red"], "#2a0606"
        elif s.status == SearchStatus.RUNNING:
            pill_text, bg, fg = "RUNNING", P["cyan"], "#062130"
        else:
            pill_text, bg, fg = "IDLE", P["border"], P["muted"]
        self.status_pill.config(text=pill_text, bg=bg, fg=fg)

        if s is None:
            self.stats_vars["open"].set("0")
            self.stats_vars["discovered"].set("0")
            self.stats_vars["exec"].set("\u2014")
            self.metric_vars["expanded"].set("0")
            self.metric_vars["path_cost"].set("\u2014")
            self.metric_vars["path_len"].set("\u2014")
            self.metric_values["path_cost"].config(fg=P["text"])
            self.metric_values["path_len"].config(fg=P["text"])
            return

        self.stats_vars["open"].set(f"{s.open_count:,}")
        self.stats_vars["discovered"].set(f"{s.n_discovered:,}")
        self.stats_vars["exec"].set(fmt_ms(s.algorithm_time * 1000))
        self.metric_vars["expanded"].set(f"{s.expanded:,}")

        if s.status == SearchStatus.FOUND:
            if self.heur_var.get() == HEUR_MANHATTAN:
                self.metric_vars["path_cost"].set(f"{int(round(s.path_cost)):,}")
            else:
                self.metric_vars["path_cost"].set(f"{s.path_cost:,.2f}")
            self.metric_vars["path_len"].set(f"{len(s.path):,}")
            self.metric_values["path_cost"].config(fg=P["green"])
            self.metric_values["path_len"].config(fg=P["green"])
        else:
            self.metric_vars["path_cost"].set("\u2014")
            self.metric_vars["path_len"].set("\u2014")
            self.metric_values["path_cost"].config(fg=P["text"])
            self.metric_values["path_len"].config(fg=P["text"])

    def _refresh_history(self):
        tree = self.history_tree
        tree.delete(*tree.get_children())
        self.runs_count_pill.config(text=str(len(self.results_log)))
        if not self.results_log:
            tree.insert("", "end", values=("No runs yet", "", "", "", "", "", ""),
                        tags=("empty",))
            return
        for i, row in enumerate(reversed(self.results_log[-50:])):   # newest first
            if row["found"]:
                cost = (f"{int(round(row['path_cost'])):,}"
                        if row["heuristic"] == "Manhattan"
                        else f"{row['path_cost']:,.2f}")
                cells = f"{row['path_len']:,}"
            else:
                cost = cells = "\u2014"
            tag = "latest" if i == 0 else ("even" if i % 2 else "odd")
            tree.insert("", "end", tags=(tag,), values=(
                f"{row['grid']}x{row['grid']}", row["heuristic"],
                f"{row['obst']:.0f}%", f"{row['expanded']:,}", cost, cells,
                fmt_ms(row["exec_ms"])))
        tree.yview_moveto(0)


# =============================================================================
# ENTRY
# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description="A* pathfinding visualizer / simulator")
    ap.add_argument("--headless", action="store_true",
                    help="run one simulation without opening a window")
    ap.add_argument("--benchmark", type=int, metavar="N",
                    help="compare Manhattan vs Octile over N random grids")
    ap.add_argument("--size", type=int, default=DEFAULT_GRID_SIZE)
    ap.add_argument("--density", type=float, default=20,
                    help="obstacle %% (0-%d)" % MAX_DENSITY)
    ap.add_argument("--guarantee-path", action="store_true",
                    help="open the fewest obstacles needed so a route exists")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heuristic", choices=("manhattan", "octile"),
                    default="manhattan")
    ap.add_argument("--png", help="save final state as PNG (headless)")
    ap.add_argument("--gif", help="save step-by-step animation as GIF (headless)")
    args = ap.parse_args(argv)

    size = max(MIN_GRID_SIZE, min(MAX_GRID_SIZE, args.size))
    density = max(0.0, min(float(MAX_DENSITY), args.density)) / 100.0

    if args.benchmark:
        benchmark(args.benchmark, size, density, args.seed, args.guarantee_path)
        return

    if args.headless:
        diag = args.heuristic == "octile"
        grid = make_grid(size, density, args.seed, ensure_path=args.guarantee_path)
        s = simulate(grid, diag)
        print(f"Grid {size}x{size}  density {density*100:.0f}%  seed {args.seed}  "
              f"heuristic {args.heuristic}")
        print(f"Result   : {s.status.value}")
        print(f"Expanded : {s.expanded}")
        print(f"Discovered: {s.n_discovered}")
        if s.status == SearchStatus.FOUND:
            print(f"Path cost: {s.path_cost:.3f}  ({len(s.path)} cells)")
        print(f"Search time: {s.algorithm_time*1000:.3f} ms")
        if args.png:
            save_png(grid, s, args.png, diag)
            print(f"Saved PNG: {args.png}")
        if args.gif:
            save_gif(grid, diag, args.gif, every=max(1, size // 10))
            print(f"Saved GIF: {args.gif}")
        return

    if not GUI_AVAILABLE:
        print("No desktop display / tkinter detected, so the GUI can't open.\n"
              "Use headless mode instead, e.g.:\n"
              "  python A_star.py --headless --size 30 --density 25 "
              "--png out.png --gif out.gif\n"
              "  python A_star.py --benchmark 50\n"
              "or in Jupyter/Colab:  animate_notebook(size=20, density=25, seed=3)")
        return

    root = tk.Tk()
    AStarApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
