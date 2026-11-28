# A* Path Planning

Interactive A* pathfinding on a 2D occupancy grid (up to 500 × 500), with a Tkinter + Matplotlib GUI, a headless mode for scripts, and a benchmark mode.

## Overview
A* finds the lowest-cost path from a start cell to a goal cell around obstacles. It is the standard *offline* planner: it searches once on a known map and returns a path. This implementation also shows the search live (open / explored cells) so the behaviour of the algorithm can be seen, not only its result.

## How it works
- Each cell has `g(n)` (cost from start) and `h(n)` (heuristic estimate to goal); the cell with the smallest `f(n) = g(n) + h(n)` is expanded next.
- The open list is a binary heap (`heapq`) with entries `(f, h, index)`, so ties on `f` are broken in favour of the smaller `h`.
- A cell has three marks: never seen, open (frontier), closed (expanded). Cheaper routes found later push a new heap entry, and outdated entries are skipped when popped (lazy deletion).
- The search stops when the goal is popped; the path is rebuilt by following parent pointers back to the start.
- If the heap empties first, the status is `NO_PATH`.

## Implementation details
- **Language / libraries:** Python 3, NumPy, Matplotlib, Tkinter (GUI only), Pillow (GIF export only)
- **Environment:** square grid, random obstacles with chosen density and seed, optional "guarantee path" that opens the fewest obstacles needed to make the map solvable
- **Movement model and heuristic** (selected together by `--heuristic`):

  | Option | Moves | Step cost | Heuristic |
  |---|---|---|---|
  | `manhattan` | 4-way | 1 | Manhattan distance |
  | `octile` | 8-way | 1 or √2 | Octile distance |

- Diagonal moves are not allowed to cut corners between two blocked cells.
- Cells are stored as flat indices in plain lists, so the hot loop avoids NumPy scalars; this keeps 500 × 500 maps practical in pure Python.

## Demo
| Manhattan (4-way) | Octile (8-way) |
|---|---|
| ![Manhattan](images/demo_manhattan.png) | ![Octile](images/demo_octile.png) |

Blue = explored, yellow = frontier, purple line = final path. Both images use the same map (30 × 30, 25 % obstacles, seed 1).

## How to run
```bash
pip install -r ../requirements.txt

# GUI (needs a desktop display)
python a_star.py

# Headless run, saves a picture
python a_star.py --headless --size 30 --density 25 --seed 1 --guarantee-path --heuristic octile --png images/demo_octile.png

# Animated GIF of the search
python a_star.py --headless --size 30 --density 25 --seed 1 --guarantee-path --gif images/search.gif

# Benchmark over 20 random maps
python a_star.py --benchmark 20 --size 100 --density 25 --seed 1 --guarantee-path
```

## Results / observations
Seed 1, 30 × 30, 25 % obstacles, path guaranteed:

| Mode | Path cost | Cells expanded | Search time |
|---|---|---|---|
| Manhattan (4-way) | 58.00 | 131 | 0.26 ms |
| Octile (8-way) | 48.04 | 230 | 0.46 ms |

Benchmark, 100 × 100, 25 % obstacles, 20 maps (all solved):

| Mode | Avg cost | Avg expanded | Avg time |
|---|---|---|---|
| Manhattan (4-way) | 198.70 | 1198.8 | 1.63 ms |
| Octile (8-way) | 166.89 | 3354.6 | 6.31 ms |

- 8-way movement gives shorter paths but expands more cells, because each cell has twice as many neighbours and many more ties in `f`.
- This is **not** a pure heuristic comparison: the `--heuristic` flag changes the movement model as well as the heuristic, so the two rows solve slightly different problems.
- Timings depend on the machine; the costs and expansion counts are reproducible with the same seed.
- On a large grid a route stops existing near the percolation threshold (about 40 % obstacles), so "No path" can be the correct answer. Use `--guarantee-path` to avoid it.

## Limitations & possible improvements
- Plans once on a static map. If an obstacle changes, it must search again from scratch. See [`../d-star-lite`](../d-star-lite) for incremental replanning.
- Pure Python, so large maps are slower than a C++ implementation would be.
- Only two heuristics. Adding Euclidean, Chebyshev, or weighted A* would allow a real heuristic comparison.
- No automated tests yet (for example comparing path cost with Dijkstra on random maps).
