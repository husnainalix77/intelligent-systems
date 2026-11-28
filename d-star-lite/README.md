# D* Lite Path Planning

Incremental replanning on a 2D grid (up to 500 × 500) with a Tkinter + Matplotlib desktop app. Obstacles can be added or removed while a simulated robot is moving, and the planner repairs its previous solution instead of starting over.

## Overview
A* must restart from scratch whenever the map changes. D* Lite (Koenig & Likhachev, 2002) is built for the case where the robot discovers new obstacles while driving to the goal. It reuses the work already done and only fixes the cells whose cost-to-goal is affected by the change.

## How it works
- The search runs **backward from the goal** toward the robot, so cost-to-goal values stay valid while the robot moves.
- Each cell keeps two values: `g(s)`, the best known cost-to-goal, and `rhs(s)`, a one-step lookahead: the minimum over neighbours of `c(s, s') + g(s')`.
- A cell is **consistent** when `g = rhs`. Only inconsistent cells wait in the priority queue.
- Priority key: `[min(g, rhs) + h(s_start, s) + k_m ; min(g, rhs)]`. The term `k_m` accumulates the robot's movement so old queue entries stay comparable without re-sorting the queue.
- Each expanded cell is either **over-consistent** (`g > rhs`: a cheaper route appeared, so `g` is lowered) or **under-consistent** (`g < rhs`: an old cost is no longer valid, so `g` is reset to ∞ and the neighbours are updated).
- The loop runs while the top key is smaller than the robot's key, or while the robot's cell is inconsistent.
- When a map edit happens, only the changed cells and their neighbours are updated (`notify_edges_changed`), then the loop repairs the rest.

## Implementation details
- **Language / libraries:** Python 3, NumPy, Matplotlib, Tkinter
- **Environment:** square grid, random obstacles (density + seed), optional "guarantee path"; the same seed, density and size give the **same map as the A\* folder**, so the two planners can be compared fairly
- **Movement and heuristic:** 4-way with Manhattan, or 8-way with octile (√2 diagonal cost); no corner cutting
- **Priority queue:** `heapq` with lazy deletion (stale entries are skipped). Keys are rounded and compared with a tolerance (`EPS = 1e-9`) because octile costs contain √2 and floating-point rounding would otherwise break ties
- **Time tracking:** the code separately records initial planning time and replanning time
- **GUI tools:** place or remove obstacles with a brush, move start and goal, step through expansions, show `g` and `rhs` values on small maps

## Demo
![D* Lite after replanning](images/demo_replan.png)

30 × 30 map, 25 % obstacles, seed 1. The path was planned, then a cell in the middle of it was blocked and the planner repaired the solution. Blue = explored, yellow = frontier, pink = region touched by the last edit.

## How to run
```bash
pip install -r ../requirements.txt
python d_star_lite.py          # needs a desktop display + Tkinter
```

Use as a library (no window needed):
```python
import d_star_lite as d

grid = d.Grid(30)
grid.regenerate_random(0.25, 1, True)        # density, seed, guarantee path

planner = d.DStarLite(grid, diagonal=False)
planner.run()                                 # initial plan
print(planner.expanded, planner.path_cost)

cell = planner.path[len(planner.path) // 2]   # block a cell on the path
grid.toggle_obstacle(cell)
planner.notify_edges_changed([cell])
planner.run()                                 # repair only what changed
```

## Results / observations
Single example, 30 × 30, seed 1, 25 % obstacles, 4-way:

| Step | Cells expanded | Path cost |
|---|---|---|
| Initial plan | 350 | 58.0 |
| After blocking one cell on the path | 2 more | 58.0 |

- The repair needed 2 expansions, against 350 for the initial plan. This is the point of D* Lite: a small change costs a small amount of work.
- This is one hand-picked edit, not a benchmark. How much is saved depends on where the change happens relative to the robot and the goal.
- The initial plan (350 expansions) is larger than A* on the same map (131 expansions). D* Lite is not designed to beat A* on a single plan; its advantage only appears when the map changes afterwards.

## Limitations & possible improvements
- GUI only: there is no command-line or headless mode like the A* folder has, and demo images had to be generated from the library API.
- Sensor model is not simulated: the robot is told about changes directly instead of discovering them within a sensing radius.
- Edge costs are binary (free or blocked); varying terrain costs are not supported.
- Pure Python, so very large maps are slow.
- No automated tests yet (for example, checking the repaired path cost against a fresh A* run after every edit).

## Reference
S. Koenig and M. Likhachev, "D* Lite," *Proceedings of the AAAI Conference on Artificial Intelligence*, 2002.
