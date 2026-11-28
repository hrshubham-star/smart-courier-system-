# Intelligent Courier Planner (Capstone Prototype)

Given a list of parcels and a road network, the system produces **(1)** a priority-ordered
parcel list, **(2)** an optimal load for one van trip, and **(3)** an ordered delivery route
with its length. It combines **sorting, dynamic programming, graph algorithms and an
approximation algorithm** in one pipeline.

```
python main.py --all-trips --plot results/route_map.png   # full demo (output in results/sample_output.txt)
python -m unittest discover -s tests -v                   # 11 correctness tests
python benchmark.py                                       # runtime tests + charts
```
Requirements: Python 3.9+ and `matplotlib` (only for the charts/map).

---

## Phase 1 - Problem design and planning

### Problem statement
A courier depot (node 0) holds many parcels. The van can carry only `W` kg per trip.
Choose which parcels go on the trip, then find a short route that visits every chosen customer and
returns to the depot.

### Data design
| Entity | Fields | Used by |
|---|---|---|
| **Parcel** | `pid`, `weight` (kg, int), `priority` (1-5), `deadline` (h, int), `destination` (node id) | all steps |
| **Value** (derived) | `10 * priority + max(0, 24 - deadline)` | knapsack |
| **Road network** | undirected weighted graph, adjacency list `{node: [(neighbour, km), ...]}` | Dijkstra |
| **Van** | capacity `W` kg | knapsack |

*Why an adjacency list?* Roads are sparse (E is about 2-3 x V), so it needs O(V+E) memory; a matrix needs O(V^2).

### Algorithm selection
| Sub-problem | Algorithm | Why this one |
|---|---|---|
| Order parcels | **Merge sort** (key: earliest deadline, then highest priority, then id) | O(n log n) in *every* case, stable, no bad inputs (quick sort can hit O(n^2)) |
| Choose the load | **0/1 knapsack, Dynamic Programming** | Each parcel is taken whole or not at all; overlapping sub-problems -> DP gives the *exact* optimum, which greedy does not guarantee |
| Real road distances | **Dijkstra** (binary heap) | All road lengths >= 0; O((V+E) log V) |
| Visit order | **Nearest-neighbour TSP** (approximation) | TSP is NP-hard; the heuristic is O(k^2) and simple |
| Improvement (Phase 4) | **2-opt** local search | Removes crossing legs left by nearest neighbour |

### How the pieces work together
```mermaid
flowchart LR
    A[Parcels + road graph] --> B[Merge sort<br/>deadline, priority]
    B --> C[0/1 Knapsack DP<br/>best load for one trip]
    C --> D[Unique delivery stops]
    D --> E[Dijkstra from depot<br/>and every stop]
    E --> F[Stop-to-stop<br/>distance table]
    F --> G[Nearest-neighbour TSP<br/>+ optional 2-opt]
    G --> H[Ordered route,<br/>road path and km]
    C -. unloaded parcels .-> B
```
Sorting sets the order the DP considers parcels in (also giving a readable priority list);
the knapsack decides *what* to carry; Dijkstra turns map roads into stop-to-stop distances;
the TSP heuristic decides *in which order* to visit. Unloaded parcels go back to the queue for the next trip
(`--all-trips`).

### Module map
| File | Role |
|---|---|
| `models.py` | `Parcel` dataclass and value function |
| `data_generator.py` | seeded random parcels |
| `sorting.py` | merge sort (+ quick / insertion sort for comparison) |
| `knapsack.py` | DP with back-tracking, greedy baseline, table printer |
| `graph.py` | `Graph`, Dijkstra, path rebuild, random connected road-map generator |
| `route_planner.py` | distance table, nearest neighbour, 2-opt, brute-force optimum, delivery simulation |
| `planner.py` | pipeline + per-step timing |
| `main.py`, `visualize.py` | demo / route map |
| `benchmark.py`, `tests/` | Phase 4 evidence |

---

## Phase 2 - Package prioritisation and box filling

Run: `python main.py` (seed 7, 15 parcels, 40 kg van). Full trace: `results/sample_output.txt`.

**Sorted order (first rows):** P3 (due 3h, prio 5), P6 (3h, prio 4), P4 (4h), P11 (5h, prio 5), P14 (5h) ...
Ties on deadline are broken by higher priority.

**DP recurrence:** `dp[i][c] = max(dp[i-1][c], dp[i-1][c-w_i] + v_i)` (if `w_i <= c`, else `dp[i-1][c]`).
The program prints the DP table (sampled columns) and back-tracks it to find the chosen set.

**Result**
| | |
|---|---|
| Optimal value | **430** (greedy value-per-kg heuristic: 422) |
| Loaded parcels | P3, P6, P4, P11, P14, P1, P2, P13, P12 |
| Load | 40 / 40 kg |
| Left for next trip | P5, P9, P10, P8, P15, P7 |

Complexity: merge sort O(n log n); DP O(n*W) time and space.
Testing evidence: the DP value equals a brute-force search over all subsets on 25 random instances.

---

## Phase 3 - Route maker and graph processing

For the demo trip the stops are nodes **2, 3, 7, 9, 10, 11**.

Dijkstra shortest paths from the depot (excerpt):
```
depot ->  7:  23.24 km   via [0, 7]
depot ->  3:  55.93 km   via [0, 7, 4, 3]
depot -> 10: 100.71 km   via [0, 2, 9, 11, 10]
```
Dijkstra is run from the depot and each stop to build the full stop-to-stop table (printed in the trace).
Nearest neighbour on that table gives:

```
Route (stops)   : 0 -> 7 -> 3 -> 2 -> 9 -> 11 -> 10 -> 0
Route length    : 313.28 km          (2-opt found no improvement on this small trip)
Full road path  : [0, 7, 4, 3, 4, 7, 0, 2, 9, 11, 10, 11, 9, 2, 0]
```
Map: `results/route_map.png` (star = depot, red = stops, numbers = visiting order).
Tested: Dijkstra equals Bellman-Ford on 5 random graphs; the length of the expanded road path equals the
tour length computed from the table.

---

## Phase 4 - Performance testing and optimisation

Datasets: 25 to 1600 parcels (graph nodes = parcels/2, van capacity = 30 % of total parcel weight so the trip
grows with the input). Median of 3 runs; every run is also **verified** (sorted order valid, capacity respected,
DP value >= greedy, tour visits each stop once, road length matches).
Raw data: `results/benchmark_results.csv`.

| Parcels | Stops | Sort | Knapsack DP | Dijkstra (all stops) | Nearest neighbour | 2-opt |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 7 | 0.04 ms | 0.08 ms | 0.07 ms | 0.01 ms | 0.01 ms |
| 100 | 37 | 0.13 ms | 1.06 ms | 1.11 ms | 0.07 ms | 0.27 ms |
| 400 | 126 | 0.62 ms | 19.7 ms | 15.7 ms | 0.87 ms | 4.96 ms |
| 800 | 253 | 1.48 ms | 121.8 ms | 74.5 ms | 4.82 ms | 25.1 ms |
| 1600 | 510 | 3.39 ms | 411.6 ms | 470.1 ms | 24.4 ms | 244.8 ms |

Charts: `results/runtime_by_step.png`, `results/sort_comparison.png`, `results/route_quality.png`.

![runtime](results/runtime_by_step.png)

### Observations
* **Sorting is negligible** (3.4 ms at 1600 parcels). Merge sort beat quick sort (3.2 vs 4.9 ms) and was about 20x faster than
  insertion sort at 1600 (65 ms), where the O(n^2) growth is clearly visible. Python's built-in `sorted` is faster still
  (0.33 ms) because it is written in C; the hand-written merge sort is used because the assignment requires implementing the algorithm.
* **Knapsack DP and Dijkstra dominate.** DP time grows with n x W (both grow with input size here), Dijkstra grows with the number
  of stops x graph size. Each becomes roughly 3-6x slower when the input doubles, in line with their theory.
* **Nearest neighbour is cheap** (O(k^2)); **2-opt costs roughly 5-10x more** than nearest neighbour but is still far smaller than DP/Dijkstra.

### Approximation quality (exact optimum by brute force, 8 stops, 40 instances)
| Method | Mean length / optimal | Worst case |
|---|---:|---:|
| Nearest neighbour | **1.090** (9 % longer) | 1.372 |
| Nearest neighbour + 2-opt | **1.005** | 1.107 |

On large trips 2-opt shortened routes by 4-18 % (e.g. 1600 parcels: 3118.8 km -> 2604.2 km, -16.5 %).
DP versus greedy: identical on most sizes, but DP won at 100 and 200 parcels (2225 vs 2222, 4523 vs 4518),
showing the exact method is never worse and sometimes better.

### Suggested future optimisations
1. **Knapsack memory/time:** keep only two DP rows plus a bit-matrix for the choices (memory O(W) + n*W bits), or use NumPy vectorisation per row (typically 20-50x faster).
2. **Dijkstra:** stop early once all stops are settled (already done), run it in parallel per stop, or precompute city distances once and reuse them across trips; for huge maps use A* or contraction hierarchies.
3. **Route quality:** Or-opt / Christofides (1.5-approximation) / Lin-Kernighan instead of plain nearest neighbour.
4. **Deadline-aware routing:** see the limitation below.
5. **Multi-constraint packing:** add volume (2-D knapsack), fragile/stacking rules.

### Limitations (honest notes)
* The route minimises **distance only**. The delivery simulation (40 km/h, 6 min/stop) shows that in the demo trip 3 of 9 parcels
  (P3, P6, P11 - the most urgent) would arrive late, because the tour ignores deadlines. Future work: a deadline-weighted
  nearest-neighbour or time-window TSP so urgent stops are visited first.
* Data is synthetic and the road network is randomly generated; one van, one depot, undirected roads, no traffic.
* Capacities and weights must be integers for the DP table.

---

## Phase 5 - Report and demonstration

* **Output trace:** `results/sample_output.txt` (all steps, DP table, distances, route, ETAs, timings) and
  `results/benchmark_output.txt`.
* **Evidence of correctness:** 11 unit tests pass (`python -m unittest discover -s tests -v`): sorting vs built-in and stability;
  DP vs brute force; DP >= greedy; Dijkstra vs Bellman-Ford; tours valid, NN >= optimum, 2-opt <= NN; every parcel delivered exactly once across trips.
* **Reproducibility:** all datasets use fixed seeds.
* **Originality:** all algorithms (merge/quick/insertion sort, DP knapsack, Dijkstra, nearest neighbour, 2-opt, brute-force TSP,
  Prim-based graph generator) are implemented from scratch with the standard library; only `heapq` is used for the priority queue.
