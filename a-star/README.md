# A* Pathfinding Visualizer

An interactive Python tool that runs and animates the **A\*** search algorithm on a square occupancy grid, from 5 × 5 up to 500 × 500 cells. It is part of the *Intelligent Systems Lab* (Lab 1, Grid Path Planning with A\* and D\* Lite) at the University of Engineering & Technology, Lahore.

![A* path found on a 20 × 20 grid](images/02_path_found_20x20.png)

## Features

- **Two movement modes:** 4-way with the Manhattan heuristic, and 8-way (diagonal cost √2) with the Octile heuristic. Diagonal moves never cut a corner.
- **Correct and optimal:** g(n) is the cost from the start, h(n) ignores obstacles, f(n) = g(n) + h(n). The open list is a binary heap ordered by (f, h) with lazy deletion, plus a closed set and parent pointers.
- **Map tools:** random obstacles (density 0–60%), optional integer seed for reproducible maps, k × k brush (k = 1 to 51), movable start and goal, and a *Guarantee path* option that opens the fewest obstacles needed (0-1 BFS).
- **Clear result:** the goal is either reached ("PATH FOUND") or the search ends with "NO PATH EXISTS".
- **Live GUI:** dark Tkinter window with a Matplotlib map showing free, obstacle, open, explored, current, path, start and goal cells; f-values inside cells up to 20 × 20; a robot marker that walks the final path; a cell inspector (f, g, h).
- **Metrics:** nodes expanded, path cost, path length, open-set size, discovered nodes and search time (timed inside the search only), plus a table of recent runs.
- **Command-line mode:** run without a display, compare the two heuristics, and export a PNG or GIF.

## Screenshots

**Search in progress (20 × 20, f-values shown)**

![A* search in progress](images/01_running_20x20.png)

**Path found on a 500 × 500 map (20% obstacles)**

![A* path found, 500 x 500](images/04_path_found_500x500_20.png)

**No path exists (500 × 500, 35% obstacles)**

![A* no path exists](images/03_no_path_500x500_35.png)

**Search repeated from scratch after a brush edit (500 × 500)**

![A* after a map edit](images/05_after_edit_500x500_20.png)

## Requirements

- Python 3
- `numpy`, `matplotlib`
- Tkinter (included with most Python installs; on Linux: `sudo apt install python3-tk`)

```bash
pip install numpy matplotlib
```

## Run

```bash
python A_star.py                    # open the GUI
python A_star.py --headless         # run without a display
python A_star.py --benchmark        # compare Manhattan and Octile on many random grids
python A_star.py --png              # save a PNG of the result
python A_star.py --gif              # save an animated GIF
python A_star.py --guarantee-path   # open the fewest obstacles so a route exists
```

## Using the GUI

| Control | What it does |
|---|---|
| **Run / Pause / Step / Instant** | Animate the search, pause it, expand one node, or finish at once |
| **Restart / Clear / Random** | Reset the search, remove all obstacles, or generate a new random map |
| **Apply Grid Size** | Rebuild the grid after changing the size slider or typing a size |
| **Sliders** | Grid size, obstacle density and animation speed |
| **Heuristic** | Manhattan (4-way) or Octile (8-way) |
| **Click mode** | Place/Remove obstacles (with brush), set Start, set Goal, or Inspect a cell |
| **Seed / Brush / Guarantee path** | Reproducible maps, brush size, and the 0-1 BFS route guarantee |

## Example results

Manhattan heuristic, start (0,0), goal (n−1, n−1). Each run uses a new random map (seed left empty), so single-run values vary.

| Grid | Density | Result | Nodes expanded | Path cost | Cells | Search time |
|---|---|---|---|---|---|---|
| 20 × 20 | 20% | Path found | 52 | 38 | 39 | 2.7 ms |
| 500 × 500 | 20% | Path found | 16,520 | 998 | 999 | 181.5 ms |
| 500 × 500 | 35% | No path | 153,419 | – | – | 1.93 s |

Expansion counts are the reliable measure; times depend on the computer.

## Project files

```
a-star/
├── A_star.py        # Grid, A* search, rendering, Tkinter GUI, command-line mode
├── README.md
└── images/          # screenshots used in this README (5 files)
```

## See also

[D* Lite visualizer](../d-star-lite): the incremental version that repairs its plan when the map changes. It builds the same maps from the same size, density and seed.
