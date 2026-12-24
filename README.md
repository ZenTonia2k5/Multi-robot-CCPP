# Multi-robot CCPP
DARP, tree cover, local search Description k robots jointly cover an area, minimizing makespan. Two lines of work: partitioning + STC (DARP) and min-max rooted tree cover (MIP + heuristics, within 4× of optimal – RA-L 2023). Recent: LS-MCPP (100 robots on 256×256 grids), TMSTC* (22.4% fewer turns). Minimum requirements Implement DARP + STC and a partitioning baseline (Voronoi or k-means); k = 2–8 robots, ≥ 3 maps; report makespan, total length, workload balance, coverage, turns and runtime. Algorithm analysis Min-max tree cover is NP-hard (reduction from Partition), and the constant-factor approximation idea (Even et al. 2004); a tour around a tree has length ≤ 2 × the tree weight; complexity and convergence conditions of DARP. Extensions (optional) Local search / GA / ALNS to refine the partition; partially reproduce LS-MCPP; heterogeneous robots. Benchmarks Downsampled MovingAI grids; instances shipped with LS-MCPP

## DARP Partitioning Module (Member 1)

- `src/partitioning/darp.py`: DARP core partitioning (`darp_partition`, `DARP`, `DARPConfig`) with geodesic/euclidean distance, additive & multiplicative weighting, connectivity repair, and exact load balancing. Auto-detects `0/1` and `0/-1` input grids and always outputs `-1` for obstacles.
- `src/partitioning/darp_refine.py`: Partition refinement extensions (`ls`, `alns`, `ga`) and heterogeneous robot speeds (`Robot`).
- `src/visualization/darp_visualizer.py`: Exports static dashboard (`darp_dashboard.png`), pipeline stages (`darp_stages.png`), and evolution GIF (`darp_evolution.gif`).
- `src/visualization/darp_app.py`: Local interactive browser UI (**DARP Studio**) to edit maps, drag robot starts, switch metrics/weighting, and step through DARP phases.
- `experiments/run_extensions.py`: Extension benchmark across `warehouse`, `rooms`, and `maze` maps (`k = 2..8`, paired Wilcoxon test).
- `src/partitioning/ablation.py` : Runs three controlled experiments to validate DARP design choices and theoretical complexity:

**Ablation 1 (Learning rate schedule):** Compares fixed learning rates (`0.02, 0.05, 0.10, 0.20`) against decaying schedules (`gamma_0 = 0.10, 0.20` with `alpha = 0.95`) in `multiplicative` mode.

**Ablation 2 (Distance metric):** Compares `euclidean` vs `geodesic` (4-connected BFS) distance on a non-convex `48x48` U-shaped obstacle map for both `multiplicative` and `additive` modes.

**Log-log runtime scaling:** Measures median runtime and IQR across grid sizes `16x16`, `32x32`, `64x64`, and `128x128` (`k = 4`) to empirically compare against `O(k * |V|)`.

### Testing DARP Individually

```bash
# 1. Unit test for DARP (balance, connectivity, start ownership)
python3 -m pytest tests/test_darp.py -v

# 2. Visualizer CLI (demo map or MovingAI .map)
python3 src/visualization/darp_visualizer.py --demo --k 4 --out results/darp_demo
python3 src/visualization/darp_visualizer.py --map benchmarks/room_24x24.map --k 4 --out results/darp_room

# 3. Interactive browser UI (DARP Studio)
python3 src/visualization/darp_app.py --maps-dir benchmarks

# 4. Extension experiments (LS / ALNS / GA vs DARP)
python3 experiments/run_extensions.py --quick
python3 experiments/run_extensions.py --seeds 30 --jobs 4 --out results_ext
python3 experiments/run_extensions.py --hetero --out results_het

# 5. Run ablation
python3 src/partitioning/darp_ablation.py --out results/darp_ablation --k 4 --repeats 7
```

### Demo
<p align="center">
  <img width="2988" height="1824" alt="90521" src="https://github.com/user-attachments/assets/5de89a4c-cb2d-4b8f-a049-930f52eae615" />
  <br />
  <em><sub>Interactive browser UI (DARP Studio)</sub></em>
</p>
<p align="center">
  <img width="907" alt="DARP Evolution" src="results/darp_demo/darp_evolution.gif" />
  <br />
  <em><sub>DARP Evolution</sub></em>
</p>

## Coverage & Theory Modules (STC, TMSTC*, Min-Max Tree Cover) (Member 2)

- `src/coverage/stc.py`: Linear-time `O(N)` Spanning Tree Coverage (coarse `2x2` Hamiltonian circumnavigation, partial-cell analysis, and fringe domino splicing + bridge tree for `100%` coverage).
- `src/coverage/turn_reduction.py`: Turn-Minimizing Spanning Tree Coverage (`TMSTC*`) via exact local XOR turn cost, greedy Kruskal, 1-edge-swap local search, and path smoothing.
- `src/theory/tree_cover_bounds.py`: Polynomial-time `PARTITION` to Min-Max Tree Cover NP-hardness reduction, `<= 2 * W(T)` double-tree walk bound, Even et al. (2004) `4`-approximation, and exact MILP verifier.
- `experiments/run_coverage_analysis.py`: Automated evaluation for STC, TMSTC*, and Min-Max Tree Cover (outputs to `results/coverage_analysis/`).
- `docs/stc_and_tree_cover_report.md`: Technical report covering STC, TMSTC*, metrics, and algorithm analysis.

### Quick Run

```bash
python -m pytest -v
python experiments/run_coverage_analysis.py
python experiments/run_coverage_analysis.py --quick
```

## Baseline Partitioning, Evaluation, Benchmarks & Unit Tests (Member 3)

- `src/partitioning/baseline_voronoi.py`: Partitioning baselines — Geodesic (level-ordered multi-source BFS) Voronoi (`O(H * W)`, provably 4-connected with deterministic tie-breaking), Euclidean & Manhattan Voronoi, Lloyd k-means with Hungarian 1-to-1 cluster-to-robot matching (`linear_sum_assignment`), `kmeans_connected` (k-means followed by `repair_partition_connectivity`, which keeps each robot's start-connected component and re-absorbs orphan cells by geodesic expansion, guaranteeing 4-connected regions and 100% coverage), and `verify_partition` connectivity/ownership checks.
- `src/utils/map_loader.py` & `benchmarks/*.map`: MovingAI `.map` parser/writer, block-occupancy grid downsampler (`downsample_grid`), largest 4-connected component pocket sealer (`seal_unreachable_pockets`), deterministic seeded start sampler (`sample_robot_starts`), and 4 connected 24×24 benchmark maps (`room_24x24`, `warehouse_24x24`, `maze_24x24`, `open_obstacles_24x24`). These maps are hand-designed synthetic layouts stored in the MovingAI `.map` format; they are **not** downsampled maps from the MovingAI repository (`downsample_grid` supports converting real MovingAI maps).
- `src/evaluation/metrics.py`: Standard multi-robot CCPP metrics (makespan, total path length, coverage %, overlap %, 90°/180° turns, workload balance ratio, CV, Jain's fairness index, vertex & edge-swap conflict checker, runtime, peak memory), valid analytical lower bounds (open-walk & closed-tour), exact small-instance MILP lower bounds (`compute_mip_lower_bound` via `scipy.optimize.milp`), and optimality gaps.
- `src/evaluation/statistical_tests.py`: Descriptive summaries (median + IQR, mean ± 95% CI), paired Wilcoxon signed-rank test, Mann–Whitney U test, rank-biserial & Vargha–Delaney $\hat{A}_{12}$ effect sizes, Holm–Bonferroni correction, and Markdown/LaTeX table generators.
- `src/evaluation/pipeline.py`: End-to-end evaluation pipeline integrating Member 1 (`darp_partition`), Member 3 (`voronoi_*`, `kmeans`, `kmeans_connected`), and Member 2 (`stc_cover`, with a turn-aware DFS spanning-tree fallback when STC is absent).
- `src/visualization/visualizer.py`: Partition heatmaps, trajectory overlays (`plot_partition`, `plot_coverage_paths`), and step-by-step GIF coverage animation (`animate_coverage`).
- `experiments/run_benchmarks.py` & `experiments/plot_results.py`: Full benchmark runner (`4 maps × k=2..8 × 30 paired runs` + small-instance MILP gap suite) and automated generator for Markdown/LaTeX tables (`results/tables/`) and figures (`results/figures/`).
- `tests/`: Full unit and integration test suite (`test_voronoi.py`, `test_map_loader.py`, `test_metrics.py`, `test_statistical_tests.py`, `test_visualizer.py`, `test_pipeline.py`, plus contract tests in `test_darp.py` and `test_stc.py`).

### Theoretical Guarantees (Member 3)

- **Geodesic Voronoi Correctness & $O(HW)$ Complexity:** Because shortest paths in an unweighted 4-connected grid graph $G = (V_{\text{free}}, E)$ obey optimal substructure and deterministic lexicographic tie-breaking $(\text{dist}_G(s_i, v), i)$, every prefix of a shortest path from $s_i$ to $v \in V_i$ remains in $V_i$, proving $G[V_i]$ is 4-connected. In contrast, Euclidean Voronoi and unconstrained k-means can cut across walls and create disconnected islands.
- **Lower Bound Validity & Optimality Gap:** Every valid coverage schedule with $k$ robots over $N$ reachable free cells satisfies:
  - *Area / Pigeonhole bound:* $M^* \ge \lceil N / k \rceil - 1$ (open walk) and $M^* \ge \text{even\_ceil}(\lceil N / k \rceil)$ when $N > k$ (closed tour on bipartite grids).
  - *Eccentricity bound:* $M^* \ge \max_{v \in V_{\text{free}}} \min_j \text{dist}_G(s_j, v)$ (open) and $2 \cdot \max_v \min_j \text{dist}_G(s_j, v)$ (closed).
  - *Small-instance MILP bound ($N \le 80$):* Assignment MILP enforcing both area and per-cell geodesic distance constraints simultaneously yields $LB_{\text{analytical}} \le LB_{\text{MIP}} \le M^*$.

### Running Member 3 Benchmarks, Plots & Tests

```bash
# Run all unit, contract, and integration tests (all 3 members)
python -m pytest -v

# Run full 30-seed integrated benchmark (DARP + Voronoi + k-means + connected k-means + STC)
python experiments/run_benchmarks.py

# Fast smoke benchmark (k=2,4,6, runs=5)
python experiments/run_benchmarks.py --quick

# Regenerate Markdown/LaTeX tables and figures in results/tables/ and results/figures/
python experiments/plot_results.py
```

### Integrated Benchmark Summary (`results/tables/summary_table.md`)

Evaluated over 4 maps × $k \in \{2,\dots,8\}$ × 30 paired seeds (840 runs per method) using Member 2's closed-tour STC (`stc_cover`). A run is **valid** only if coverage is 100%; makespan, total length, turns, balance and gap are reported only for methods whose runs are all valid, because a partition that skips cells trivially has a shorter makespan.

| Method | Valid 100% Cov | Conn. (%) | Cov. (%) | Makespan (Med [IQR]) | Total Len (Med) | Turns (Med) | Balance Ratio | Opt. Gap (%) | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `darp` | 840/840 (100.0%) | 100.0 | 100.00 | 96.0 [54.0] | 428.0 | 179.0 | 1.085 | 17.07 | 76.16 |
| `voronoi_geodesic` | 840/840 (100.0%) | 100.0 | 100.00 | 132.0 [80.0] | 400.0 | 164.5 | 1.548 | 39.02 | 26.89 |
| `kmeans_connected` | 840/840 (100.0%) | 100.0 | 100.00 | 136.0 [72.0] | 400.0 | 160.0 | 1.589 | 39.66 | 48.57 |
| `voronoi_euclidean` | 356/840 (42.4%) | 42.4 | 96.55 | Invalid (<100% cov) | -- | -- | -- | -- | 17.57 |
| `kmeans` | 172/840 (20.5%) | 20.5 | 74.91 | Invalid (<100% cov) | -- | -- | -- | -- | 29.33 |

Paired Wilcoxon signed-rank tests (Holm–Bonferroni adjusted, full table in `results/tables/wilcoxon_table.md`) show that `darp + stc` significantly outperforms `voronoi_geodesic + stc` on makespan (`96.0` vs `132.0`, adj. $p = 9.07 \times 10^{-136}$, $\hat{A}_{12} = 0.294$), workload balance (`1.09` vs `1.55`, adj. $p = 6.94 \times 10^{-138}$), and optimality gap (`17.07%` vs `39.02%`, adj. $p = 1.41 \times 10^{-135}$). The same holds against `kmeans_connected` (makespan `96.0` vs `136.0`, adj. $p = 3.25 \times 10^{-120}$). `voronoi_geodesic` and `kmeans_connected` are statistically indistinguishable on makespan (adj. $p = 0.81$). DARP's trade-off is a slightly longer total path (`428` vs `400`, about 7%). Unrepaired `voronoi_euclidean` (42.4% connected) and `kmeans` (20.5% connected, 74.91% coverage) fragment behind obstacles, so their makespans are not comparable.

<p align="center">
  <img src="results/figures/partition_comparison_demo.png" alt="Partition & Coverage Demo" />
  <br />
  <em><sub>4-robot partition & STC coverage comparison on maze_24x24</sub></em>
</p>
<p align="center">
  <img src="results/figures/makespan_vs_k.png" alt="Makespan vs Lower Bound" />
  <br />
  <em><sub>Makespan (median + IQR) vs. analytical lower bound across k = 2..8</sub></em>
</p>
<p align="center">
  <img src="results/figures/optimality_gap_vs_k.png" alt="Optimality Gap vs k" />
  <br />
  <em><sub>Optimality gap (%) vs. number of robots k = 2..8</sub></em>
</p>
<p align="center">
  <img src="results/figures/runtime_scaling_loglog.png" alt="Log-log Scaling" width="520" />
  <br />
  <em><sub>Log-log runtime scaling confirming O(N) complexity (slopes: Geodesic Voronoi = 1.01, Connected k-means = 0.95)</sub></em>
</p>

