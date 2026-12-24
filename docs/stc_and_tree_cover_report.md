# Spanning Tree Coverage, Turn Reduction, and Min-Max Tree Cover Report

Code: `src/coverage/stc.py`, `src/coverage/turn_reduction.py`, `src/theory/tree_cover_bounds.py`, `experiments/run_coverage_analysis.py`. Tests: `tests/test_stc.py` (Member 3 contract), `tests/test_stc_comprehensive.py`, `tests/test_turn_reduction.py`, `tests/test_tree_cover_bounds.py`, `tests/test_coverage_analysis.py`.

Regenerate all logs, tables, and figures with `python experiments/run_coverage_analysis.py` (full 30-run benchmark) or `python experiments/run_coverage_analysis.py --quick` (smoke run, overwrites `results/coverage_analysis`).

## 1. Problem Formulation and Pipeline Role

This work addresses **Multi-robot CCPP: partitioning + STC and min-max tree cover**: $k$ robots starting at distinct free cells $s_0, \dots, s_{k-1}$ jointly cover a 2D occupancy grid $\mathcal{G} \in \{0, 1\}^{H \times W}$ ($0$ = free, $1$ = obstacle) while minimizing makespan. Let $G_{\text{fine}} = (V_{\text{fine}}, E_{\text{fine}})$ be the 4-neighbor free-cell grid graph. Two complementary paradigms are studied:

1. **Area Partitioning + Per-Robot Coverage (STC / TMSTC\*):** Partition the reachable free cells into pairwise disjoint regions $V_{\text{fine}} = \bigsqcup_{i=0}^{k-1} R_i$ such that $s_i \in R_i$ and each induced subgraph $G_{\text{fine}}[R_i]$ is 4-neighbor connected (explicitly verified by `check_partition_4_connectivity` in `src/coverage/stc.py` for every input partition from Member 1 DARP or Member 3 Voronoi/k-means baselines). Each robot then executes a 4-connected coverage trajectory $\pi_i$ on $R_i$.
2. **Min-Max Rooted / Unrooted Tree Cover:** Given a connected weighted graph $G = (V, E, w)$ with $w : E \to \mathbb{R}_{\ge 0}$ and $k$ distinct roots $R = (r_0, \dots, r_{k-1}) \in V^k$ (or unrooted budget $k$), find $k$ subtrees $T_0, \dots, T_{k-1}$ of $G$ with $r_i \in V(T_i)$ (rooted case) and $\bigcup_{i=0}^{k-1} V(T_i) = V$ minimizing $\max_{0 \le i < k} W(T_i)$, where $W(T_i) = \sum_{e \in E(T_i)} w(e)$. Note that in Tree Cover, vertex sets $V(T_i)$ are **not** required to be disjoint.

Base evaluation metrics are computed read-only by Member 3's `src/evaluation/metrics.py`; supplementary breakdowns (`workload_std_dev`, `workload_max_min_ratio`, `assigned_cells_std_dev`, `assigned_cells_max_min_ratio`, exact 90-degree vs 180-degree heading changes, and separated `partition_runtime_sec` vs `stc_runtime_sec`) are computed exclusively in `experiments/run_coverage_analysis.py`.

## 2. Spanning Tree Coverage (STC)

### 2.1 Algorithm

1. Verify 4-neighbor connectivity of every input partition via `check_partition_4_connectivity(grid, assignment, robot_starts)` (enforcing strict rejection when `strict_connectivity=True`, and gracefully restricting each robot to its reachable 4-connected start component when `strict_connectivity=False` for compatibility with Member 3's `pipeline.py` on disconnected k-means/Euclidean Voronoi baselines).
2. Group reachable free fine cells of $R_i$ into $2 \times 2$ coarse megacells. `select_best_alignment` tests all four phase alignments `((0, 0), (1, 1), (0, 1), (1, 0))`, maximizing the number of complete megacells (all 4 subcells free and in $R_i$) with tie-break favoring a complete start megacell.
3. For each 4-connected coarse component $C$ of complete megacells, build a coarse spanning tree $T_C$ (`dfs`, `bfs`, `spiral`, `tmstc`, or `tmstc_star`) and circumnavigate $T_C$ via `build_stc_cycle_from_tree`.
4. Recover cells belonging to partially occupied megacells or 1-cell corridors by (a) splicing adjacent unassigned domino pairs into cycle edges (`_splice_fringe_dominoes`) and (b) connecting all remaining cycles and singleton cells with a Union-Find bridge tree traversed iteratively (`_assemble_component_tour_iterative`).

```
STC(grid, assignment, robot_starts):
    verify 4-neighbor connectivity of assignment
    for each robot i with start s_i:
        R_i <- reachable 4-connected component of s_i in (assignment == i) & (grid == 0)
        align <- best phase in {(0,0), (1,1), (0,1), (1,0)}
        for each coarse component C of complete 2x2 megacells in R_i:
            T_C <- spanning_tree(C, method)
            cycle_C <- circumnavigate(T_C, align)
            splice fringe dominoes from unassigned into cycle_C
        S <- union-find bridge tree over cycles and leftover cells of R_i
        tour_i <- iterative Euler-style walk of S from s_i
        if not closed_tour: trim trailing return tail after last newly visited cell
```

### 2.2 Formal Correctness

**Proposition 1 (Hamiltonian Single-Cycle Circumnavigation).** Let $T = (V_T, E_T)$ be a spanning tree on $m = |V_T| \ge 1$ complete $2 \times 2$ megacells. The clockwise transition map `next_cell` in `build_stc_cycle_from_tree` forms a single directed Hamiltonian cycle over all $4m$ fine subcells of $V_T$, with exact length $4m$ and all transitions being 4-neighbor moves.

*Proof.* Each megacell $u = (r_u, c_u) \in V_T$ has four quadrants $\text{tl}, \text{tr}, \text{br}, \text{bl}$. Under `build_stc_cycle_from_tree`:
- $\text{tl}(u) \to \text{bl}(u + (-1, 0))$ if $(u, u + (-1, 0)) \in E_T$, else $\text{tr}(u)$;
- $\text{tr}(u) \to \text{tl}(u + (0, 1))$ if $(u, u + (0, 1)) \in E_T$, else $\text{br}(u)$;
- $\text{br}(u) \to \text{tr}(u + (1, 0))$ if $(u, u + (1, 0)) \in E_T$, else $\text{bl}(u)$;
- $\text{bl}(u) \to \text{br}(u + (0, -1))$ if $(u, u + (0, -1)) \in E_T$, else $\text{tl}(u)$.

Every subcell has out-degree 1, and by symmetry of undirected tree edges in $E_T$ (e.g., $\text{tl}(u)$ receives a unique incoming arc from $\text{tr}(u + (0, -1))$ if the West tree edge exists, else from $\text{bl}(u)$), every subcell also has in-degree 1. Thus `next_cell` is a bijection on the $4m$ subcells. We prove by induction on $m \ge 1$ that this bijection is a single cycle:
- *Base case ($m = 1$, $E_T = \emptyset$):* `next_cell` yields $\text{tl} \to \text{tr} \to \text{br} \to \text{bl} \to \text{tl}$, a single 4-cycle.
- *Inductive step ($m \ge 2$):* Any tree $T$ with $m \ge 2$ vertices has a leaf megacell $u$ attached to a unique neighbor $v \in V_T$ by edge $e = (u, v)$. By the inductive hypothesis, $T' = T \setminus \{u\}$ induces a single cycle $\mathcal{C}'$ of length $4(m - 1)$ containing the boundary intra-megacell arc $x \to y$ on the side of $v$ facing $u$. Adding $u$ and edge $(u, v)$ replaces the single arc $x \to y$ by the 5-arc detour $x \to u_1 \to u_2 \to u_3 \to u_4 \to y$ traversing all four quadrants of $u$, yielding a single cycle $\mathcal{C}$ of length $4(m - 1) + 4 = 4m$. $\square$

**Proposition 2 (100% Reachable Fine-Grid Coverage).** For any 4-connected region $R_i$ containing $s_i$, `stc_single_region(..., full_coverage=True)` visits every cell of $R_i$ using only 4-neighbor moves inside $R_i$.

*Proof.* In `_splice_fringe_dominoes`, replacing cycle arc $u \to v$ with $u \to u' \to v' \to v$ where $u', v' \in \text{unassigned}$ are perpendicular 4-neighbors of $u, v$ preserves the single-cycle invariant with zero overlap. Contracting each resulting cycle into a super-node and each remaining unassigned cell into a singleton super-node yields a connected multigraph (since $R_i$ is 4-connected). Union-Find constructs a spanning tree $S$ over all super-nodes, and `_assemble_component_tour_iterative` traverses every super-node cycle and every bridge edge of $S$ in both directions, starting and ending at $s_i$. $\square$

### 2.3 Complexity and Empirical Scaling

Let $N$ be the number of free cells. Connectivity checking, alignment selection, coarse component BFS, spanning tree construction, cycle generation, domino splicing, and iterative bridge traversal each visit every cell a constant number of times (with Union-Find taking $O(N \alpha(N))$ time). Total time is $O(N)$ and space is $O(N)$. In `results/coverage_analysis/figures/stc_runtime_scaling_loglog.png`, the fitted log-log slopes across grids up to $128 \times 128$ are **0.96** (`0.9635`) for STC (DFS) and **1.09** (`1.0890`) for TMSTC\* (reference slope 1.00), confirming linear scaling.

![STC runtime scaling](../results/coverage_analysis/figures/stc_runtime_scaling_loglog.png)

## 3. Turn Reduction (TMSTC\*-Style)

**Proposition 3 (Exact 4-Bit Local Turn Decomposition).** Let $T$ be a coarse spanning tree on $m$ megacells, and for each $u \in V(T)$ let $(b_N, b_S, b_W, b_E) \in \{0, 1\}^4$ denote the presence of incident tree edges to the North, South, West, and East coarse neighbors. The total cyclic 90-degree turn count of the STC cycle $\mathcal{C}_T$ is:
$$\text{Turns}(\mathcal{C}_T) = \sum_{u \in V(T)} \tau(u), \qquad \tau(u) = \mathbb{I}[b_N = b_W] + \mathbb{I}[b_N = b_E] + \mathbb{I}[b_S = b_W] + \mathbb{I}[b_S = b_E].$$

*Proof.* At quadrant $\text{tl}(u)$ (adjacent to the North and West sides), the incoming heading is East $(0, +1)$ if $b_W = 1$ and North $(-1, 0)$ if $b_W = 0$; the outgoing heading is North $(-1, 0)$ if $b_N = 1$ and East $(0, +1)$ if $b_N = 0$. Hence the walk continues straight (0 turns) iff $b_N \ne b_W$, and makes a 90-degree turn (1 turn) iff $b_N = b_W$. By 90-degree rotational symmetry across $\text{tr}(u)$ $(N, E)$, $\text{br}(u)$ $(S, E)$, and $\text{bl}(u)$ $(S, W)$, the turns inside $u$ sum to $\tau(u)$ (0 for straight passes, 2 for leaves, corners, and T-junctions, 4 for isolated megacells and degree-4 crosses). This matches `_compute_node_turns_lut` and `compute_tree_turn_cost` in `src/coverage/turn_reduction.py`. $\square$

Planners evaluated in `experiments/run_coverage_analysis.py`:
- `bfs_stc`, `dfs_stc`, `spiral_stc`: baseline coarse spanning trees.
- `tmstc_greedy`: Kruskal with lazily updated marginal turn cost $\Delta \tau(u) + \Delta \tau(v)$ and horizontal/vertical orientation tie-breaking.
- `tmstc_star`: greedy tree followed by fundamental-cycle 1-edge-swap local search (`local_search_tree_turns`, strictly decreasing $\sum \tau(u)$) and 4-connected path smoothing (`smooth_coverage_path`, pruning redundant U-turns and flipping 2x2 diagonal corners while preserving 100% coverage and 4-neighbor tour closure).
- `even_tree_cover`: Even et al. (2004) rooted 4-approximation directly on the fine grid graph followed by `double_tree_walk` (theoretical reference).

### 3.1 Benchmark Results Across Member 1 (DARP) and Member 3 (Voronoi / k-means) Partitions

Setup: **7 benchmark maps** — 4 synthetic $24\times 24$ maps (`maze_24x24`, `open_obstacles_24x24`, `room_24x24`, `warehouse_24x24`) plus 3 downsampled $48\times 48$ real MovingAI Lab maps (`movingai_berlin_48x48`, `movingai_den312d_48x48`, `movingai_warehouse_48x48`; ODC-By 1.0, see `benchmarks/movingai_manifest.json`) — with $k \in \{2, 3, 4, 5, 6, 7, 8\}$ and 30 seeded runs per setting (**1,470 paired runs** per partitioner-planner pair, **38,220 total rows**), base seed 42. All five partitioners are evaluated: Member 1 `darp`, Member 3 `voronoi_geodesic`, `kmeans_connected`, `voronoi_euclidean`, and `kmeans`, paired with all five Member 2 STC/TMSTC\* variants (`bfs_stc`, `dfs_stc`, `spiral_stc`, `tmstc_greedy`, `tmstc_star`), plus `even_tree_cover` as the Min-Max Rooted Tree Cover reference. Executed on one machine (`Windows-11-10.0.26300-SP0`, `Intel64 Family 6 Model 141 Stepping 1, GenuineIntel`, 6 CPUs, Python `3.12.10`, `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`).

Following the validity convention in `results/tables/summary_table.md`, any method with runs below 100% coverage (`voronoi_euclidean` and `kmeans`) is marked **`Invalid (<100% cov)`** and excluded from makespan, total length, turns, overlap, and workload-balance comparisons as well as Wilcoxon tests on those metrics (only their `coverage_pct` is compared via Wilcoxon against `darp`).

#### Cross-Partitioner Head-to-Head Comparison (`results/coverage_analysis/tables/stc_partitioner_comparison.md`)

| Partitioner | Planner | Valid 100% Cov | 4-Conn (%) | Coverage (%) | Makespan (Med [IQR]) | Total Len (Med) | Balance (Med) | Jain (Med) | Turns (Med [IQR]) | Overlap (%) | Conflicts | Part. (ms) | STC (ms) | Total (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| darp | dfs_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 174.0 [215.5] | 490.0 | 1.109 | 0.994 | 239.0 [381.0] | 19.77 | 0.00 | 9.71 | 3.56 | 14.93 |
| darp | tmstc_star | 1470/1470 (100.0%) | 100.0 | 100.00 | 174.0 [215.5] | 490.0 | 1.109 | 0.994 | 222.5 [368.8] | 19.77 | 0.00 | 9.71 | 18.75 | 31.09 |
| voronoi_geodesic | dfs_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 223.0 [356.0] | 464.0 | 1.659 | 0.824 | 220.0 [374.0] | 9.97 | 0.00 | 0.72 | 3.60 | 4.32 |
| voronoi_geodesic | tmstc_star | 1470/1470 (100.0%) | 100.0 | 100.00 | 223.0 [357.5] | 464.0 | 1.659 | 0.824 | 201.5 [363.0] | 9.98 | 0.00 | 0.72 | 18.93 | 19.65 |
| kmeans_connected | dfs_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 222.0 [386.0] | 459.0 | 1.783 | 0.675 | 211.0 [369.8] | 9.01 | 0.00 | 4.02 | 3.52 | 7.45 |
| kmeans_connected | tmstc_star | 1470/1470 (100.0%) | 100.0 | 100.00 | 222.0 [386.0] | 460.0 | 1.784 | 0.675 | 190.0 [363.0] | 9.02 | 0.00 | 4.02 | 18.97 | 22.92 |
| voronoi_euclidean | dfs_stc | 403/1470 (27.4%) | 27.4 | 92.15 | Invalid (<100% cov) | -- | -- | -- | -- | -- | -- | 0.11 | 3.50 | 3.61 |
| voronoi_euclidean | tmstc_star | 403/1470 (27.4%) | 27.4 | 92.15 | Invalid (<100% cov) | -- | -- | -- | -- | -- | -- | 0.11 | 18.76 | 18.83 |
| kmeans | dfs_stc | 210/1470 (14.3%) | 14.3 | 69.41 | Invalid (<100% cov) | -- | -- | -- | -- | -- | -- | 2.59 | 3.17 | 5.69 |
| kmeans | tmstc_star | 210/1470 (14.3%) | 14.3 | 69.41 | Invalid (<100% cov) | -- | -- | -- | -- | -- | -- | 2.59 | 15.78 | 18.44 |
| rooted_tree_cover | even_tree_cover | 1470/1470 (100.0%) | 100.0 | 100.00 | 356.0 [367.5] | 898.0 | 1.342 | 0.948 | 329.0 [548.8] | 103.85 | 0.48 | 0.00 | 45.10 | 45.10 |

#### STC / TMSTC\* Planner Ablation on 4-Connected Partitions (`results/coverage_analysis/tables/stc_metrics_summary.md`)

| Partitioner | Planner | Valid 100% Cov | 4-Conn (%) | Coverage (%) | Overlap (%) | Makespan (Med [IQR]) | Total Length (Med) | Workload Balance | Total Turns (Med [IQR]) | Turn Red. vs BFS (%) | Conflicts | Runtime (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| darp | bfs_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 19.92 | 174.0 [216.0] | 490.0 | 1.109 | 260.0 [377.0] | 0.0 | 0.00 | 14.76 |
| darp | dfs_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 19.77 | 174.0 [215.5] | 490.0 | 1.109 | 239.0 [381.0] | 8.1 | 0.00 | 14.93 |
| darp | spiral_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 19.77 | 174.0 [215.5] | 490.0 | 1.109 | 243.5 [387.0] | 6.3 | 0.00 | 14.76 |
| darp | tmstc_greedy | 1470/1470 (100.0%) | 100.0 | 100.00 | 19.77 | 174.0 [215.5] | 490.0 | 1.109 | 227.0 [373.0] | 12.7 | 0.00 | 15.32 |
| darp | tmstc_star | 1470/1470 (100.0%) | 100.0 | 100.00 | 19.77 | 174.0 [215.5] | 490.0 | 1.109 | 222.5 [368.8] | 14.4 | 0.00 | 31.09 |
| voronoi_geodesic | bfs_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 10.17 | 224.0 [357.5] | 464.0 | 1.657 | 246.0 [370.8] | 0.0 | 0.00 | 4.19 |
| voronoi_geodesic | dfs_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 9.97 | 223.0 [356.0] | 464.0 | 1.659 | 220.0 [374.0] | 10.6 | 0.00 | 4.32 |
| voronoi_geodesic | spiral_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 9.97 | 223.0 [357.5] | 464.0 | 1.660 | 227.0 [379.0] | 7.7 | 0.00 | 4.24 |
| voronoi_geodesic | tmstc_greedy | 1470/1470 (100.0%) | 100.0 | 100.00 | 9.97 | 223.0 [356.0] | 464.0 | 1.659 | 208.0 [368.0] | 15.4 | 0.00 | 4.66 |
| voronoi_geodesic | tmstc_star | 1470/1470 (100.0%) | 100.0 | 100.00 | 9.98 | 223.0 [357.5] | 464.0 | 1.659 | 201.5 [363.0] | 18.1 | 0.00 | 19.65 |
| kmeans_connected | bfs_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 9.13 | 222.0 [386.0] | 460.0 | 1.781 | 235.0 [360.8] | 0.0 | 0.00 | 7.41 |
| kmeans_connected | dfs_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 9.01 | 222.0 [386.0] | 459.0 | 1.783 | 211.0 [369.8] | 10.2 | 0.00 | 7.45 |
| kmeans_connected | spiral_stc | 1470/1470 (100.0%) | 100.0 | 100.00 | 9.01 | 222.0 [386.0] | 458.0 | 1.783 | 218.0 [377.0] | 7.2 | 0.00 | 7.40 |
| kmeans_connected | tmstc_greedy | 1470/1470 (100.0%) | 100.0 | 100.00 | 9.01 | 222.0 [386.0] | 460.0 | 1.784 | 192.0 [368.8] | 18.3 | 0.00 | 7.98 |
| kmeans_connected | tmstc_star | 1470/1470 (100.0%) | 100.0 | 100.00 | 9.02 | 222.0 [386.0] | 460.0 | 1.784 | 190.0 [363.0] | 19.1 | 0.00 | 22.92 |
| rooted_tree_cover | even_tree_cover | 1470/1470 (100.0%) | 100.0 | 100.00 | 103.85 | 356.0 [367.5] | 898.0 | 1.342 | 329.0 [548.8] | -26.5 | 0.48 | 45.10 |

#### Per-Map Summary Under TMSTC\* (`results/coverage_analysis/tables/stc_per_map_summary.md`)

| Map | Partitioner | Valid 100% Cov | 4-Conn (%) | Coverage (%) | Makespan (Med [IQR]) | Balance (Med) | Total Turns (Med) | Total Time (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| maze_24x24 | darp | 210/210 (100.0%) | 100.0 | 100.00 | 88.0 [57.5] | 1.101 | 132.0 | 24.45 |
| maze_24x24 | voronoi_geodesic | 210/210 (100.0%) | 100.0 | 100.00 | 119.0 [67.5] | 1.517 | 114.0 | 15.42 |
| maze_24x24 | kmeans_connected | 210/210 (100.0%) | 100.0 | 100.00 | 143.0 [74.0] | 1.739 | 102.0 | 17.83 |
| maze_24x24 | voronoi_euclidean | 58/210 (27.6%) | 27.6 | 92.65 | Invalid (<100% cov) | -- | -- | 14.41 |
| maze_24x24 | kmeans | 40/210 (19.0%) | 19.0 | 70.34 | Invalid (<100% cov) | -- | -- | 13.04 |
| maze_24x24 | rooted_tree_cover | 210/210 (100.0%) | 100.0 | 100.00 | 196.0 [150.0] | 1.397 | 389.0 | 29.55 |
| movingai_berlin_48x48 | darp | 210/210 (100.0%) | 100.0 | 100.00 | 411.0 [274.5] | 1.143 | 912.5 | 124.42 |
| movingai_berlin_48x48 | voronoi_geodesic | 210/210 (100.0%) | 100.0 | 100.00 | 695.0 [312.5] | 1.881 | 877.5 | 60.10 |
| movingai_berlin_48x48 | kmeans_connected | 210/210 (100.0%) | 100.0 | 100.00 | 713.0 [322.0] | 2.000 | 868.0 | 67.68 |
| movingai_berlin_48x48 | voronoi_euclidean | 1/210 (0.5%) | 0.5 | 86.36 | Invalid (<100% cov) | -- | -- | 51.59 |
| movingai_berlin_48x48 | kmeans | 0/210 (0.0%) | 0.0 | 62.02 | Invalid (<100% cov) | -- | -- | 42.23 |
| movingai_berlin_48x48 | rooted_tree_cover | 210/210 (100.0%) | 100.0 | 100.00 | 755.0 [618.5] | 1.352 | 1137.5 | 150.48 |
| movingai_den312d_48x48 | darp | 210/210 (100.0%) | 100.0 | 100.00 | 293.0 [156.0] | 1.150 | 555.0 | 89.08 |
| movingai_den312d_48x48 | voronoi_geodesic | 210/210 (100.0%) | 100.0 | 100.00 | 464.0 [252.5] | 2.047 | 523.0 | 41.06 |
| movingai_den312d_48x48 | kmeans_connected | 210/210 (100.0%) | 100.0 | 100.00 | 482.0 [259.5] | 2.283 | 516.0 | 46.83 |
| movingai_den312d_48x48 | voronoi_euclidean | 1/210 (0.5%) | 0.5 | 79.95 | Invalid (<100% cov) | -- | -- | 32.82 |
| movingai_den312d_48x48 | kmeans | 9/210 (4.3%) | 4.3 | 57.18 | Invalid (<100% cov) | -- | -- | 27.47 |
| movingai_den312d_48x48 | rooted_tree_cover | 210/210 (100.0%) | 100.0 | 100.00 | 592.0 [320.0] | 1.329 | 773.0 | 98.31 |
| movingai_warehouse_48x48 | darp | 210/210 (100.0%) | 100.0 | 100.00 | 300.0 [200.5] | 1.178 | 289.5 | 51.76 |
| movingai_warehouse_48x48 | voronoi_geodesic | 210/210 (100.0%) | 100.0 | 100.00 | 465.0 [212.0] | 1.691 | 249.0 | 38.98 |
| movingai_warehouse_48x48 | kmeans_connected | 210/210 (100.0%) | 100.0 | 100.00 | 499.0 [207.5] | 1.929 | 231.5 | 43.97 |
| movingai_warehouse_48x48 | voronoi_euclidean | 45/210 (21.4%) | 21.4 | 92.56 | Invalid (<100% cov) | -- | -- | 35.88 |
| movingai_warehouse_48x48 | kmeans | 29/210 (13.8%) | 13.8 | 67.05 | Invalid (<100% cov) | -- | -- | 29.51 |
| movingai_warehouse_48x48 | rooted_tree_cover | 210/210 (100.0%) | 100.0 | 100.00 | 516.0 [421.0] | 1.326 | 145.0 | 91.32 |
| open_obstacles_24x24 | darp | 210/210 (100.0%) | 100.0 | 100.00 | 102.0 [70.0] | 1.057 | 220.0 | 26.11 |
| open_obstacles_24x24 | voronoi_geodesic | 210/210 (100.0%) | 100.0 | 100.00 | 152.0 [79.5] | 1.581 | 200.5 | 19.06 |
| open_obstacles_24x24 | kmeans_connected | 210/210 (100.0%) | 100.0 | 100.00 | 151.0 [94.0] | 1.507 | 189.0 | 22.19 |
| open_obstacles_24x24 | voronoi_euclidean | 169/210 (80.5%) | 80.5 | 99.90 | Invalid (<100% cov) | -- | -- | 18.53 |
| open_obstacles_24x24 | kmeans | 64/210 (30.5%) | 30.5 | 78.27 | Invalid (<100% cov) | -- | -- | 17.15 |
| open_obstacles_24x24 | rooted_tree_cover | 210/210 (100.0%) | 100.0 | 100.00 | 248.0 [166.0] | 1.354 | 204.5 | 41.84 |
| room_24x24 | darp | 210/210 (100.0%) | 100.0 | 100.00 | 106.0 [59.0] | 1.098 | 185.0 | 24.53 |
| room_24x24 | voronoi_geodesic | 210/210 (100.0%) | 100.0 | 100.00 | 137.0 [76.0] | 1.574 | 155.0 | 17.23 |
| room_24x24 | kmeans_connected | 210/210 (100.0%) | 100.0 | 100.00 | 148.0 [101.0] | 1.583 | 144.5 | 20.09 |
| room_24x24 | voronoi_euclidean | 10/210 (4.8%) | 4.8 | 94.54 | Invalid (<100% cov) | -- | -- | 16.52 |
| room_24x24 | kmeans | 12/210 (5.7%) | 5.7 | 74.17 | Invalid (<100% cov) | -- | -- | 14.98 |
| room_24x24 | rooted_tree_cover | 210/210 (100.0%) | 100.0 | 100.00 | 214.0 [166.0] | 1.314 | 329.0 | 34.77 |
| warehouse_24x24 | darp | 210/210 (100.0%) | 100.0 | 100.00 | 90.0 [50.0] | 1.099 | 167.5 | 21.21 |
| warehouse_24x24 | voronoi_geodesic | 210/210 (100.0%) | 100.0 | 100.00 | 116.0 [61.5] | 1.519 | 159.0 | 14.21 |
| warehouse_24x24 | kmeans_connected | 210/210 (100.0%) | 100.0 | 100.00 | 129.0 [76.0] | 1.569 | 154.5 | 16.43 |
| warehouse_24x24 | voronoi_euclidean | 119/210 (56.7%) | 56.7 | 99.12 | Invalid (<100% cov) | -- | -- | 13.79 |
| warehouse_24x24 | kmeans | 56/210 (26.7%) | 26.7 | 76.85 | Invalid (<100% cov) | -- | -- | 12.38 |
| warehouse_24x24 | rooted_tree_cover | 210/210 (100.0%) | 100.0 | 100.00 | 191.0 [110.0] | 1.333 | 263.0 | 28.63 |

#### Supplementary Workload Balance, Heading Changes, and Runtime Breakdown (`results/coverage_analysis/tables/stc_workload_runtime_breakdown.md`)

| Partitioner | Planner | Valid 100% Cov | 4-Conn (%) | Len Std (Med) | Len Max/Min (Med) | Area Std (Med) | Area Max/Min (Med) | 90-deg Turns (Med) | 180-deg Turns (Med) | Part. Time (ms) | STC/Route Time (ms) | Total Time (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| darp | bfs_stc | 1470/1470 (100.0%) | 100.0 | 8.68 | 1.231 | 0.47 | 1.008 | 216.0 | 25.0 | 9.71 | 3.56 | 14.76 |
| darp | dfs_stc | 1470/1470 (100.0%) | 100.0 | 8.91 | 1.231 | 0.47 | 1.008 | 195.0 | 25.0 | 9.71 | 3.56 | 14.93 |
| darp | spiral_stc | 1470/1470 (100.0%) | 100.0 | 8.91 | 1.231 | 0.47 | 1.008 | 200.5 | 25.0 | 9.71 | 3.56 | 14.76 |
| darp | tmstc_greedy | 1470/1470 (100.0%) | 100.0 | 8.73 | 1.232 | 0.47 | 1.008 | 182.0 | 25.0 | 9.71 | 3.98 | 15.32 |
| darp | tmstc_star | 1470/1470 (100.0%) | 100.0 | 8.79 | 1.231 | 0.47 | 1.008 | 179.0 | 24.0 | 9.71 | 18.75 | 31.09 |
| voronoi_geodesic | bfs_stc | 1470/1470 (100.0%) | 100.0 | 53.00 | 4.111 | 50.47 | 4.406 | 211.0 | 20.0 | 0.72 | 3.47 | 4.19 |
| voronoi_geodesic | dfs_stc | 1470/1470 (100.0%) | 100.0 | 53.00 | 4.111 | 50.47 | 4.406 | 182.5 | 20.0 | 0.72 | 3.60 | 4.32 |
| voronoi_geodesic | spiral_stc | 1470/1470 (100.0%) | 100.0 | 53.00 | 4.111 | 50.47 | 4.406 | 188.0 | 20.0 | 0.72 | 3.54 | 4.24 |
| voronoi_geodesic | tmstc_greedy | 1470/1470 (100.0%) | 100.0 | 53.00 | 4.111 | 50.47 | 4.406 | 166.0 | 20.0 | 0.72 | 3.97 | 4.66 |
| voronoi_geodesic | tmstc_star | 1470/1470 (100.0%) | 100.0 | 53.08 | 4.111 | 50.47 | 4.406 | 162.0 | 19.0 | 0.72 | 18.93 | 19.65 |
| kmeans_connected | bfs_stc | 1470/1470 (100.0%) | 100.0 | 72.84 | 1.524 | 67.50 | 122.000 | 206.0 | 17.0 | 4.02 | 3.49 | 7.41 |
| kmeans_connected | dfs_stc | 1470/1470 (100.0%) | 100.0 | 72.84 | 1.522 | 67.50 | 122.000 | 179.0 | 17.0 | 4.02 | 3.52 | 7.45 |
| kmeans_connected | spiral_stc | 1470/1470 (100.0%) | 100.0 | 72.84 | 1.524 | 67.50 | 122.000 | 183.5 | 17.0 | 4.02 | 3.51 | 7.40 |
| kmeans_connected | tmstc_greedy | 1470/1470 (100.0%) | 100.0 | 72.84 | 1.522 | 67.50 | 122.000 | 158.0 | 17.0 | 4.02 | 4.01 | 7.98 |
| kmeans_connected | tmstc_star | 1470/1470 (100.0%) | 100.0 | 72.84 | 1.522 | 67.50 | 122.000 | 154.0 | 16.0 | 4.02 | 18.97 | 22.92 |
| voronoi_euclidean | dfs_stc | 403/1470 (27.4%) | 27.4 | Invalid (<100% cov) | -- | -- | -- | -- | -- | 0.11 | 3.50 | 3.61 |
| voronoi_euclidean | tmstc_star | 403/1470 (27.4%) | 27.4 | Invalid (<100% cov) | -- | -- | -- | -- | -- | 0.11 | 18.76 | 18.83 |
| kmeans | dfs_stc | 210/1470 (14.3%) | 14.3 | Invalid (<100% cov) | -- | -- | -- | -- | -- | 2.59 | 3.17 | 5.69 |
| kmeans | tmstc_star | 210/1470 (14.3%) | 14.3 | Invalid (<100% cov) | -- | -- | -- | -- | -- | 2.59 | 15.78 | 18.44 |
| rooted_tree_cover | even_tree_cover | 1470/1470 (100.0%) | 100.0 | 56.12 | 1.839 | -- | -- | 180.0 | 74.0 | 0.00 | 45.10 | 45.10 |

#### Selected Paired Wilcoxon Signed-Rank Tests with Holm-Bonferroni Correction (`results/coverage_analysis/tables/stc_wilcoxon_tests.md`)

| Metric | Comparison | Median A | Median B | Adj. p | Sig (0.05) | A12 |
| --- | --- | ---: | ---: | ---: | :---: | ---: |
| total_turns | darp+tmstc_star vs darp+bfs_stc | 222.50 | 260.00 | 7.232e-230 | Yes | 0.438 |
| total_turns | darp+tmstc_star vs darp+dfs_stc | 222.50 | 239.00 | 7.397e-234 | Yes | 0.463 |
| total_turns | darp+tmstc_star vs darp+spiral_stc | 222.50 | 243.50 | 3.725e-236 | Yes | 0.452 |
| total_turns | darp+tmstc_star vs darp+tmstc_greedy | 222.50 | 227.00 | 8.316e-188 | Yes | 0.489 |
| makespan | darp+tmstc_star vs darp+dfs_stc | 174.00 | 174.00 | 0.007576 | Yes | 0.500 |
| total_turns | voronoi_geodesic+tmstc_star vs voronoi_geodesic+bfs_stc | 201.50 | 246.00 | 1.17e-231 | Yes | 0.418 |
| total_turns | kmeans_connected+tmstc_star vs kmeans_connected+bfs_stc | 190.00 | 235.00 | 3.076e-232 | Yes | 0.409 |
| makespan | darp+tmstc_star vs voronoi_geodesic+tmstc_star | 174.00 | 223.00 | 1.755e-235 | Yes | 0.375 |
| workload_balance_ratio | darp+tmstc_star vs voronoi_geodesic+tmstc_star | 1.11 | 1.66 | 7.658e-240 | Yes | 0.077 |
| makespan | darp+tmstc_star vs kmeans_connected+tmstc_star | 174.00 | 222.00 | 3.832e-221 | Yes | 0.368 |
| workload_balance_ratio | darp+tmstc_star vs kmeans_connected+tmstc_star | 1.11 | 1.78 | 1.188e-232 | Yes | 0.118 |
| makespan | voronoi_geodesic+tmstc_star vs kmeans_connected+tmstc_star | 223.00 | 222.00 | 3.405e-12 | Yes | 0.485 |
| workload_balance_ratio | voronoi_geodesic+tmstc_star vs kmeans_connected+tmstc_star | 1.66 | 1.78 | 9.062e-18 | Yes | 0.444 |
| coverage_pct | darp+tmstc_star vs voronoi_euclidean+tmstc_star | 100.00 | 96.00 | 3.147e-175 | Yes | 0.863 |
| coverage_pct | darp+tmstc_star vs kmeans+tmstc_star | 100.00 | 69.63 | 1.74e-206 | Yes | 0.929 |
| makespan | darp+tmstc_star vs even_tree_cover | 174.00 | 356.00 | 2.877e-240 | Yes | 0.248 |

Key findings:
- **DARP (Member 1) + TMSTC\* (Member 2) dominates valid full-coverage makespan and workload balance:** Across all 7 maps (1,470 paired runs), `darp + tmstc_star` cuts median makespan by **22.0%** vs `voronoi_geodesic + tmstc_star` (`174.0` vs `223.0`, adj. $p = 1.755 \times 10^{-235}$) and by **21.6%** vs `kmeans_connected + tmstc_star` (`174.0` vs `222.0`, adj. $p = 3.832 \times 10^{-221}$), while reducing workload balance ratio to **`1.109`** vs `1.659` (`voronoi_geodesic`) and `1.784` (`kmeans_connected`), with Jain fairness `0.994` vs `0.824` and `0.675`, 100% 4-connectivity, 100% coverage, and 0 conflicts. On the three real $48\times 48$ MovingAI maps the makespan advantage widens further: `411.0` vs `695.0`/`713.0` on `movingai_berlin_48x48`, `293.0` vs `464.0`/`482.0` on `movingai_den312d_48x48`, and `300.0` vs `465.0`/`499.0` on `movingai_warehouse_48x48`. The trade-off is higher total length (`490.0` vs `464.0`/`460.0`), overlap (`19.77%` vs `9.98%`/`9.02%`), and partitioning time (`9.71 ms` vs `0.72 ms`/`4.02 ms`).
- **4-connectivity is essential for STC coverage (invalid methods excluded from makespan/balance comparisons):** Unrepaired `voronoi_euclidean` (`403/1470 = 27.4%` valid, mean coverage `92.15%`) and `kmeans` (`210/1470 = 14.3%` valid, mean coverage `69.41%`) produce disconnected islands behind obstacles—dropping to `0.5%` and `0.0%` valid on `movingai_berlin_48x48`—and are therefore marked `Invalid (<100% cov)` and excluded from makespan/length/turns/balance comparisons and Wilcoxon tests on those metrics.
- **TMSTC\* turn reduction generalizes across all valid 4-connected partitioners:** `tmstc_star` significantly reduces median total turns vs `bfs_stc` on `darp` (**14.4%**, `222.5` vs `260.0`, adj. $p = 7.232 \times 10^{-230}$), `voronoi_geodesic` (**18.1%**, `201.5` vs `246.0`, adj. $p = 1.170 \times 10^{-231}$), and `kmeans_connected` (**19.1%**, `190.0` vs `235.0`, adj. $p = 3.076 \times 10^{-232}$), while preserving identical median makespan (`174.0` vs `174.0`, $A_{12} = 0.500$).

![Partitioner makespan vs k](../results/coverage_analysis/figures/partitioner_comparison_makespan_vs_k.png)
![Partitioner connectivity coverage balance](../results/coverage_analysis/figures/partitioner_connectivity_coverage_balance.png)
![4-way partitioner paths demo](../results/coverage_analysis/figures/partitioner_4way_paths_demo.png)
![Turns vs k](../results/coverage_analysis/figures/turns_vs_k.png)
![Makespan and turns](../results/coverage_analysis/figures/stc_metrics_comparison.png)
![STC vs TMSTC* paths](../results/coverage_analysis/figures/stc_vs_tmstc_paths_demo.png)

## 4. Min-Max Tree Cover Theory

### 4.1 Theorem 1: NP-Hardness via Polynomial Reduction from PARTITION

**Problem (`PARTITION`).** Given a non-empty sequence of positive integers $A = (a_0, \dots, a_{n-1}) \in \mathbb{Z}_{>0}^n$ with total sum $S = \sum_{j=0}^{n-1} a_j$, decide whether there exists an index subset $I_0 \subseteq \{0, \dots, n-1\}$ such that $\sum_{j \in I_0} a_j = \sum_{j \notin I_0} a_j = S / 2$.

**Theorem 1.** *Decision Min-Max Rooted Tree Cover (and Unrooted Tree Cover) is NP-hard even for $k = 2$.*

*Proof (Rooted Case, $k = 2$, matching `reduce_partition_to_tree_cover`).* Given $A = (a_0, \dots, a_{n-1}) \in \mathbb{Z}_{>0}^n$, construct the complete bipartite weighted graph $G = (V, E, w) \cong K_{2, n}$:
- Vertices: $V = \{0, 1\} \cup \{v_j : 0 \le j < n\}$ where $v_j = 2 + j$, so $|V| = n + 2$.
- Roots: $r_0 = 0$ and $r_1 = 1$.
- Edges: for each $j \in \{0, \dots, n-1\}$, add $(0, 2 + j)$ and $(1, 2 + j)$ each with weight $w(0, 2 + j) = w(1, 2 + j) = a_j > 0$, so $|E| = 2n$.
- Decision threshold: $B_{\text{rooted}} = S / 2$.

*Polynomial-time complexity:* With binary input length $L = \sum_{j=0}^{n-1} \lceil \log_2(a_j + 1) \rceil + n$, constructing $G$ creates $n + 2$ vertices and $2n$ edges whose weights copy $a_j$, requiring $O(n + L)$ time and space.

*$(\Rightarrow)$ Forward direction (`map_partition_to_rooted_trees`):* Suppose $I_0 \subseteq \{0, \dots, n-1\}$ satisfies $\sum_{j \in I_0} a_j = \sum_{j \in I_1} a_j = S / 2$ where $I_1 = \{0, \dots, n-1\} \setminus I_0$. Define star trees $T_0 = (\{0\} \cup \{2 + j : j \in I_0\}, \{(0, 2 + j) : j \in I_0\})$ and $T_1 = (\{1\} \cup \{2 + j : j \in I_1\}, \{(1, 2 + j) : j \in I_1\})$. Then $0 \in V(T_0)$, $1 \in V(T_1)$, $V(T_0) \cup V(T_1) = V$, and $W(T_0) = W(T_1) = S / 2 = B_{\text{rooted}}$.

*$(\Leftarrow)$ Reverse direction (`extract_partition_from_rooted_trees`, without assuming disjointness):* Suppose two subtrees $T_0, T_1$ of $G$ with $0 \in V(T_0)$, $1 \in V(T_1)$, and $V(T_0) \cup V(T_1) = V$ satisfy $\max(W(T_0), W(T_1)) \le S / 2$. For each $j \in \{0, \dots, n-1\}$, define $m_j = \deg_{T_0}(v_j) + \deg_{T_1}(v_j)$ (taking $\deg_{T_i}(v_j) = 0$ if $v_j \notin V(T_i)$). Since $v_j \in V(T_0) \cup V(T_1)$ and $v_j \notin \{0, 1\}$, any tree $T_i$ containing $v_j$ has $|V(T_i)| \ge 2$ (as $r_i \in V(T_i)$) and is connected, hence $\deg_{T_i}(v_j) \ge 1$. Therefore $m_j \ge 1$ for every $j$. Because $G$ is bipartite between $\{0, 1\}$ and $\{v_0, \dots, v_{n-1}\}$, every edge of $G$ has a unique item endpoint $v_j$ and weight $a_j > 0$. Summing edge weights over both trees gives:
$$S = \sum_{j=0}^{n-1} a_j \le \sum_{j=0}^{n-1} m_j a_j = W(T_0) + W(T_1) \le \frac{S}{2} + \frac{S}{2} = S.$$
Equality must hold throughout. Since $a_j > 0$ for all $j$:
1. $W(T_0) = W(T_1) = S / 2$ (which forces $S$ to be even, as $W(T_0)$ is a sum of integers).
2. $m_j = \deg_{T_0}(v_j) + \deg_{T_1}(v_j) = 1$ for every $j \in \{0, \dots, n-1\}$.

From $m_j = 1$, each $v_j$ belongs to **exactly one** of $V(T_0)$ and $V(T_1)$ and has degree 1 in that tree. Furthermore, $1 \notin V(T_0)$ (otherwise a path $0 - v_{j^*} - 1$ inside $T_0$ would give $\deg_{T_0}(v_{j^*}) \ge 2 \implies m_{j^*} \ge 2$, a contradiction), and symmetrically $0 \notin V(T_1)$. Hence every edge of $T_0$ is of the form $(0, v_j)$ for $v_j \in V(T_0) \setminus \{0\}$. Setting $I_0 = \{j : 2 + j \in V(T_0)\}$ yields $\sum_{j \in I_0} a_j = W(T_0) = S / 2$.

*Extension to Unrooted Tree Cover ($k = 2$, matching `map_partition_to_unrooted_trees` and `extract_partition_from_unrooted_trees`):* Augment $G$ with two pendant vertices $p_0 = n + 2$, $p_1 = n + 3$ and pendant edges $(0, p_0)$ and $(1, p_1)$, each of weight $S$, and set $B_{\text{unrooted}} = \frac{3}{2} S$.
- $(\Rightarrow)$ Attaching $(0, p_0)$ to $T_0$ and $(1, p_1)$ to $T_1$ yields $W(T_0) = W(T_1) = S + S/2 = \frac{3}{2} S$.
- $(\Leftarrow)$ Suppose unrooted trees $T_0, T_1$ cover $V \cup \{p_0, p_1\}$ with $\max(W(T_0), W(T_1)) \le \frac{3}{2} S$. Neither $p_0$ nor $p_1$ can form a 0-edge singleton tree: if $T_0 = (\{p_0\}, \emptyset)$, then $T_1$ must cover $\{p_1, 0, 1, v_0, \dots, v_{n-1}\}$, forcing $T_1$ to include $(1, p_1)$ (weight $S$) plus at least one edge per $v_j$ (weight $\ge S$), giving $W(T_1) \ge 2S > \frac{3}{2} S$, a contradiction. Thus both pendant edges $(0, p_0)$ and $(1, p_1)$ must be used. They cannot belong to the same tree (which would have weight $\ge 2S > \frac{3}{2} S$), so WLOG $(0, p_0) \in E(T_0)$ (hence $0 \in V(T_0)$) and $(1, p_1) \in E(T_1)$ (hence $1 \in V(T_1)$). Deleting both pendant edges yields a rooted tree cover of $G$ with $\max(W(T'_0), W(T'_1)) \le \frac{3}{2} S - S = S / 2$, reducing to the rooted case. $\square$

Both rooted and unrooted `iff` equivalences are verified against exact HiGHS MILP on 8 instances (`results/coverage_analysis/tables/partition_reduction_verification.md`): `all_partition_iff_verified = True`. Because edge weights encode $a_j$ in binary, this establishes weak NP-hardness for fixed $k = 2$ (and via dummy roots for any fixed $k \ge 2$).

### 4.2 Theorem 2: Tree Tour Bound $\le 2 W(T)$ and Exact Mapping to $2 \times 2$ STC

**Theorem 2.** *For any tree $T = (V_T, E_T)$ with non-negative edge weights $w : E_T \to \mathbb{R}_{\ge 0}$ and root $r \in V_T$, let $W(T) = \sum_{e \in E_T} w(e)$. Then:*
1. *The closed Euler tour on the doubled tree $2T$ (`closed_euler_walk` in `double_tree_walk`) has exact length $L_{\text{closed}}(T) = 2 W(T)$.*
2. *The open walk terminating at a farthest vertex $v^* \in \arg\max_{v \in V_T} d_T(r, v)$ (`open_deepest_leaf_walk`) has exact length $L_{\text{open}}(T) = 2 W(T) - \max_{v \in V_T} d_T(r, v) \le 2 W(T)$.*
3. *Under any metric $d$ with $d(u, v) \le w(u, v)$ for $(u, v) \in E_T$, preorder shortcutting (`shortcut_tour`) satisfies $L_{\text{shortcut}}(T) \le 2 W(T)$.*
4. *On a coarse STC tree $T_{\text{coarse}}$ spanning $m \ge 1$ complete $2 \times 2$ megacells ($W_{\text{coarse}}(T_{\text{coarse}}) = m - 1$ coarse edges), the induced fine-grid closed STC cycle has exact length:*
   $$L_{\text{STC}}^{\text{closed}}(T_{\text{coarse}}) = \underbrace{2(m - 1)}_{\text{inter-megacell}} + \underbrace{(2m + 2)}_{\text{intra-megacell}} = 4m = 4 W_{\text{coarse}}(T_{\text{coarse}}) + 4 = 2 \widetilde{W}(T_{\text{coarse}}),$$
   *where $\widetilde{W}(T_{\text{coarse}}) = 2(m - 1) + 2 = 2m$ (`subdivided_tree_weight` in `stc_tour_vs_coarse_tree_bound`) is the center-to-center fine-scale tree weight $W_{\text{center}} = 2(m - 1)$ plus the $+2$ root-megacell half-perimeter offset.*

*Proof.* (1) Doubling each edge of $T$ yields a connected multigraph $2T$ where every vertex $v$ has even degree $2 \deg_T(v)$, so an Euler circuit traverses every edge of $T$ exactly twice, giving cost $2 W(T)$. (2) Ordering DFS children so the branch containing $v^*$ is visited last ensures all vertices are visited upon reaching $v^*$; omitting the final return path $v^* \leadsto r$ subtracts $d_T(r, v^*)$. (3) Replacing each repeated-vertex sub-walk in the Euler circuit by a direct metric edge cannot increase length by the triangle inequality. (4) In `build_stc_cycle_from_tree`, each of the $m - 1$ coarse edges opens one shared side between two megacells and induces 2 opposite fine-grid crossings ($2(m - 1)$ inter-megacell steps). Out of $4m$ total megacell sides, $2(m - 1)$ are opened by tree edges, leaving $4m - 2(m - 1) = 2m + 2$ closed outer sides, each inducing 1 intra-megacell step. Summing gives $2(m - 1) + (2m + 2) = 4m$ (and $4m - 1$ for an open walk). For $m = 1$, $W_{\text{coarse}} = 0$, $W_{\text{center}} = 0$, $\widetilde{W} = 2$, and $L_{\text{STC}}^{\text{closed}} = 4 = 2 \widetilde{W}$. $\square$

### 4.3 Theorem 3: Even et al. (ORL 2004) 4-Approximation and Tang & Ma (RA-L 2023) 4x Bound

**Theorem 3 (Even et al., ORL 2004, matching `even_et_al_rooted_tree_cover` and `even_et_al_unrooted_tree_cover`).** *For any connected weighted graph $G = (V, E, w)$ and $k$ distinct roots $R = (r_0, \dots, r_{k-1})$, `even_et_al_rooted_tree_cover` returns a valid rooted tree cover $(T_0, \dots, T_{k-1})$ with $\max_j W(T_j) \le 4 B^*$, where $B^*$ is the optimal min-max rooted tree weight.*

*Proof.* Let $(T_0^*, \dots, T_{k-1}^*)$ be an optimal rooted cover with $\max_i W(T_i^*) = B^*$. Consider the decision procedure `_test_bound_rooted(B)` for any guess $B \ge B^*$:
1. **Reachability & Heavy-Edge Pruning:** Every $v \in V$ belongs to some $T_i^*$ with $W(T_i^*) \le B^* \le B$, so $\min_i d_G(r_i, v) \le B$ and every edge $e \in \bigcup_i E(T_i^*)$ has $w(e) \le B$. Thus pruning edges with $w(e) > B$ to form $G_{\le B}$ retains the entire optimal cover.
2. **Minimum $k$-Rooted Spanning Forest $F = (F_0, \dots, F_{k-1})$:** Contracting $R$ into a single super-root $r_{\text{super}}$ turns $k$-rooted spanning forests of $G_{\le B}$ into spanning trees of $G_{\le B} / R$. The root-separating Kruskal loop in `_test_bound_rooted` computes a minimum spanning tree $F$ of $G_{\le B} / R$. Since $\bigcup_i E(T_i^*)$ spans $G_{\le B} / R$, matroid optimality gives:
   $$\sum_{i=0}^{k-1} W(F_i) = W(F) \le \sum_{i=0}^{k-1} W(T_i^*) \le k B^* \le k B.$$
3. **Heavy-Subtree Decomposition (`_split_rooted_tree_chunks`):** While a tree $F_i$ has weight $> 2B$, let $u_{\text{split}}$ be a deepest vertex with subtree weight $\text{sub\_w}(u_{\text{split}}) > B$. Every child $c$ of $u_{\text{split}}$ satisfies $\text{sub\_w}(c) \le B$ and $w(u_{\text{split}}, c) \le B$, so its branch weight $b(c) = w(u_{\text{split}}, c) + \text{sub\_w}(c) \le 2B$. Sorting branches in non-increasing order $b_1 \ge b_2 \ge \dots \ge b_d$ and accumulating until $\ge B$ yields a chunk $C$ with weight in $[B, 2B]$: if $b_1 \ge B$, one branch is taken ($b_1 \in [B, 2B]$); if $b_1 < B$, all $b_r < B$, so stopping at the first index $m$ with $\sum_{r=1}^m b_r \ge B$ gives $\sum_{r=1}^{m-1} b_r < B$ and $\sum_{r=1}^m b_r < 2B$. Promoting any residual of weight $> B$ (which has weight $\in (B, 2B]$) to `chunks` produces $p$ edge-disjoint chunks $C_0, \dots, C_{p-1}$ each with $W(C_q) \in [B, 2B]$ and $k$ residuals $R_0, \dots, R_{k-1}$ each with $W(R_i) \le B$.
4. **Chunk Count & Hall's Marriage Matching (`linear_sum_assignment`):** Let $\mathcal{Q} \subseteq \{0, \dots, p-1\}$ be any non-empty subset of chunks, let $E_{\mathcal{Q}} = \bigcup_{q \in \mathcal{Q}} E(C_q) \subseteq E(F)$, and let $N(\mathcal{Q}) = \{r_j \in R : \exists q \in \mathcal{Q},\; d_G(r_j, C_q) \le B\}$. Every vertex of $V_{\mathcal{Q}} = \bigcup_{q \in \mathcal{Q}} V(C_q)$ must be covered in $OPT$ solely by $\{T_j^* : r_j \in N(\mathcal{Q})\}$. Hence $H_{N(\mathcal{Q})} = \bigcup_{r_j \in N(\mathcal{Q})} E(T_j^*)$ connects all of $(V_{\mathcal{Q}} \setminus R) \cup \{r_{\text{super}}\}$ in $G_{\le B} / R$. Replacing $E_{\mathcal{Q}}$ by $H_{N(\mathcal{Q})}$ in the MST $F$ keeps $G_{\le B} / R$ connected, so MST optimality implies:
   $$|\mathcal{Q}| \cdot B \le \sum_{q \in \mathcal{Q}} W(C_q) = W(E_{\mathcal{Q}}) \le W(H_{N(\mathcal{Q})}) \le \sum_{r_j \in N(\mathcal{Q})} W(T_j^*) \le |N(\mathcal{Q})| \cdot B \implies |N(\mathcal{Q})| \ge |\mathcal{Q}|.$$
   In particular $p \le k$, and by Hall's Marriage Theorem a matching of all $p$ chunks to distinct roots within distance $\le B$ always exists when $B \ge B^*$.
5. **Upper Bound & Dual-Approximation Binary Search:** Each root $r_j$ combines its residual $R_j$ ($\le B$), at most one matched chunk $C_q$ ($\le 2B$), and a shortest path of length $d_G(r_j, C_q) \le B$, yielding $W(T_j) \le B + 2B + B = 4B$. Because `_test_bound_rooted(B)` never fails for $B \ge B^*$, binary search over $[\text{lo}, \text{hi}]$ maintains that any failure proves $\text{mid} < B^*$, while any success records a valid cover of max weight $\le 4 \cdot \text{mid}$; at termination $\text{hi} \le B^*$ and $\max_j W(T_j) \le 4 B^*$. (For the unrooted case in `_test_bound_unrooted`, each component $G_r$ covered by $k_r$ optimal trees satisfies $W(\text{MST}(G_r)) \le (2 k_r - 1) B$, and chunking with `chunk_min_weight = 2B`, `stop_tree_weight = 4B` produces $q_r + 1 \le k_r$ trees each of weight $\le 4B$.) $\square$

**Connection to Tang & Ma (RA-L 2023) 4x Makespan Guarantee:**
- On a general graph or fine grid (`even_tree_cover` / `tree_cover_grid_paths`), doubling a 4-approximate tree gives closed-tour makespan $\le 2 \cdot (4 B^*) = 8 B^* \le 8 \cdot \text{OPT}_{\text{closed-tour}}$.
- On the **coarse $2 \times 2$ STC graph** (Tang & Ma, RA-L 2023), circumnavigating a coarse tree $T_i$ of edge weight $W_{\text{coarse}}(T_i)$ yields a single-visit fine tour of exact length $4 W_{\text{coarse}}(T_i) + 4$ *without* doubling fine cells. Thus a 4-approximate coarse tree cover ($W_{\text{coarse}}(T_i) \le 4 W_{\text{coarse}}^*$) induces fine-grid STC makespan (`coarse_tree_cover_to_stc_makespan_bound`):
  $$\max_i L_{\text{STC}}^{\text{closed}}(T_i) \le 4(4 W_{\text{coarse}}^*) + 4 = 16 W_{\text{coarse}}^* + 4 < 4(4 W_{\text{coarse}}^* + 4) = 4 L_{\text{STC}}^*,$$
  preserving the **$4\times$** makespan guarantee all the way to the fine-grid robot paths.

Empirical verification against exact HiGHS MILP on 24 small instances (`results/coverage_analysis/tables/tree_cover_4approx_vs_milp.md`): approximation ratios range from **1.000 to 2.500** (median **1.550**), with `all_within_4x = True` and `all_tours_within_2x_tree = True`.

![Approximation ratio](../results/coverage_analysis/figures/tree_cover_approx_ratio.png)

## 5. Limitations and Notes

- `even_tree_cover` exhibits 103.85% overlap and 0.48 conflicts/run because Min-Max Tree Cover does not enforce disjoint partitions and uses double-tree walks; it serves as a theoretical makespan reference rather than a collision-free planner.
- Unconstrained geometric partitioners (`voronoi_euclidean` and `kmeans`) frequently produce disconnected robot regions around obstacles, reducing mean STC coverage to 92.15% (27.4% valid) and 69.41% (14.3% valid); they are marked `Invalid (<100% cov)` and excluded from makespan/length/turns/balance comparisons. Full 100% coverage under STC requires 4-connected partitioners (`darp`, `voronoi_geodesic`, or `kmeans_connected`).
- Reproduction of the published TMSTC\* turn reduction (22.4%) is partial on our 7-map suite (4 synthetic 24x24 + 3 downsampled 48x48 MovingAI maps): 14.4% median reduction vs BFS on DARP partitions, 18.1% on Geodesic Voronoi partitions, and 19.1% on Connected k-means partitions, because smaller and fragmented regions have a higher ratio of partial-megacell fringe boundaries.
- Exact MILP verification covers only small rooted grid instances ($N \le 80$ free cells); full-benchmark optimality gaps in `results/tables/summary_table.md` are computed against an analytical closed-tour lower bound rather than the true optimum.
- Authors' code was not used. Libraries: `numpy 2.5.5`, `scipy 1.18.1` (HiGHS MILP), `matplotlib 3.11.2`. Declare in the final appendix that an AI assistant was used for coding and documentation support.
