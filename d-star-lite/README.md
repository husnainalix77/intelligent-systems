# D* Lite Pathfinding Visualizer

An interactive Python tool that plans and **replans** with the **D\* Lite** algorithm on a square occupancy grid, from 5 × 5 up to 500 × 500 cells. When obstacles appear or disappear, it repairs only the cells that became inconsistent instead of searching again from scratch. It is part of the *Intelligent Systems Lab* (Lab 1, Grid Path Planning with A\* and D\* Lite) at the University of Engineering & Technology, Lahore.

![D* Lite replanning on a 20 × 20 grid](images/02_replan_20x20.png)

## Features

- **Incremental replanning:** searches backward from the goal and keeps g(n) and rhs(n) for every cell. Only inconsistent cells (g ≠ rhs) wait in the priority queue, ordered by the key [min(g, rhs) + h(start, n) + km ; min(g, rhs)].
- **Robot movement:** *Step Robot* moves the robot one cell along the path; km is updated so older keys stay valid.
- **Live editing:** place or remove obstacles with a k × k brush (k = 1 to 51). One click or one brush stroke counts as one replan.
- **Two movement modes:** 4-way Manhattan and 8-way Octile (diagonal cost √2, no corner cutting).
- **Map tools:** random obstacles (density 0–60%), optional integer seed (the same size, density and seed give the same map as the A\* program), movable start and goal, and a *Guarantee path* option.
- **Clear result:** "PATH FOUND" or "NO PATH EXISTS".
- **Live GUI:** dark Tkinter window with a Matplotlib map showing consistent, over-consistent (g > rhs), under-consistent (g < rhs), expanding, affected-by-edit, path, robot and goal cells; g and rhs numbers inside cells up to 20 × 20; a cell inspector (g, rhs, key).
- **Metrics:** vertices expanded, path cost, replans, queue size, cells affected by the last edit and replan time. The recent-runs table reports initial-planning time and replanning time separately.

## Screenshots

**Initial plan on an obstacle-free 20 × 20 map (g and rhs shown)**

![D* Lite initial plan](images/01_initial_plan_20x20.png)

**Initial plan on a 500 × 500 map (20% obstacles)**

![D* Lite initial plan, 500 x 500](images/04_initial_plan_500x500_20.png)

**Replan after three edits, the last with brush 11 (500 × 500)**

![D* Lite replan, 500 x 500](images/05_replan_500x500_20.png)

**No path exists: the goal is walled in (500 × 500, 35% obstacles)**

![D* Lite no path exists](images/03_no_path_500x500_35.png)

## Requirements

- Python 3 and a desktop display (this program is GUI only)
- `numpy`, `matplotlib`
- Tkinter (included with most Python installs; on Linux: `sudo apt install python3-tk`)

```bash
pip install numpy matplotlib
```

## Run

```bash
python dstar_lite.py
```

## Using the GUI

| Control | What it does |
|---|---|
| **Plan / Pause / Step / Instant** | Run the initial plan or a repair with animation, pause it, expand one vertex, or finish at once |
| **Step Robot** | Move the robot one cell along the current path |
| **Restart / Clear / Random** | Reset the search, remove all obstacles, or generate a new random map |
| **Apply Grid Size** | Rebuild the grid after changing the size |
| **Click mode** | Place/Remove obstacles (each edit triggers one replan), set Start, set Goal, or Inspect a cell |
| **Heuristic / Seed / Brush / Guarantee path** | Manhattan or Octile, reproducible maps, brush size, route guarantee |

## Example results

Manhattan heuristic, start (0,0), goal (n−1, n−1). Each run uses a new random map (seed left empty), so single-run values vary.

| Grid | Phase | Result | Vertices expanded | Path cost | Time |
|---|---|---|---|---|---|
| 20 × 20 (0% obstacles) | Initial plan | Path found | 400 | 38 | 21.3 ms |
| 20 × 20 | Replan after 1 obstacle | Path found | 12 | 38 | 0.5 ms |
| 500 × 500 (35%) | Initial plan | No path | 2 | – | 0.1 ms |
| 500 × 500 (20%) | Initial plan | Path found | 103,862 | 998 | 4.12 s |
| 500 × 500 (20%) | Last replan (brush 11) | Path found | 220 | 998 | 5.2 ms |

### A\* restart or D\* Lite replan?

On 500 × 500 maps with 20% obstacles, after a map change:

| Method | Nodes expanded | Search time |
|---|---|---|
| A\* repeated from scratch | 16,439 | 76.4 ms |
| D\* Lite replan | 220 | 5.2 ms |

D\* Lite pays more for the first plan (103,862 expansions against 16,520 for A\*), and wins when the map keeps changing: it uses fewer expansions in total after about 5 to 6 changes.

## Project files

```
d-star-lite/
├── dstar_lite.py    # Grid, D* Lite search, rendering, Tkinter GUI
├── README.md
└── images/          # screenshots used in this README (5 files)
```

## See also

[A\* visualizer](../a-star): the non-incremental version for maps that do not change.
