# Multi-robot CCPP: partitioning + STC and min-max tree cover (Group G_02)

[![Repo](https://img.shields.io/badge/github-Multi_Robot_CCPP-blue?logo=github)](https://github.com/ZenTonia2k5/Multi-robot-CCPP)

Multi-robot Complete Coverage Path Planning (mCCPP): `k` robots jointly cover a known 2D occupancy grid to minimize makespan. Two main paradigms are implemented and compared: (1) disjoint area partitioning + per-robot Spanning Tree Coverage (`DARP` + `STC` / `TMSTC*` and partitioning baselines), and (2) Min-Max Rooted Tree Cover (exact HiGHS MILP verifier + Even et al. 2004 `4`-approximation).

Team **G_02** (CO5115 — Advanced Algorithms):
- **Member 1:** Tran Thai Tai (`2353065`) — DARP partitioning, ablation, LS/ALNS/GA & heterogeneous extensions
- **Member 2:** Ho Cong Thanh (`2353097`) — Hybrid STC, TMSTC* turn reduction, Min-Max Tree Cover proofs & bounds
- **Member 3:** Luu Ton Thinh (`2353139`) — Voronoi/k-means baselines, real MovingAI map pipeline, metrics, statistical tests & unit tests

Advisors: Assoc. Prof. Le Hong Trang, Ph.D.; Nguyen An Khuong, Ph.D.; Tran Tuan Anh, Ph.D.

## Reproduce Everything

All experiments reported below were executed on **one machine**:
- OS / CPU: `Windows-11-10.0.26300-SP0`, `Intel64 Family 6 Model 141 Stepping 1, GenuineIntel` (`6` CPUs)
- Python & libraries: Python `3.12.10`, `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pillow 13.0.0`, `pytest 9.2.0`

Run from the repository root in order:

```bash
# 0. Install dependencies (includes pytest)
pip install -r requirements.txt

# 1. Prepare real downsampled MovingAI reporting + disjoint tuning maps and tuning audit
python experiments/prepare_movingai_maps.py

# 2. Run the full test suite (all 3 members)
python -m pytest -v

# 3. Integrated partitioning + STC benchmark (7 maps x k=2..8 x 30 seeds + small MILP bounds)
python experiments/run_benchmarks.py
python experiments/plot_results.py

# 4. Member 2 STC / TMSTC* / Min-Max Tree Cover evaluation (30 seeds)
python experiments/run_coverage_analysis.py

# 5. Member 1 DARP ablation & log-log scaling (k=4, 30 repeats)
python src/partitioning/darp_ablation.py --out results/darp_ablation --k 4 --repeats 30

# 6. Member 1 refinement extensions (LS / ALNS / GA vs DARP; homogeneous & heterogeneous)
python experiments/run_extensions.py --seeds 30 --jobs 4 --out results_ext
python experiments/run_extensions.py --hetero --seeds 30 --jobs 4 --out results_het
```

## Benchmark Maps & Disjoint Tuning/Reporting Split

### Reporting Maps (7 total)
- **4 synthetic `24×24` grid layouts** (hand-designed, stored in `.map` format — **not** sourced from MovingAI): `room_24x24`, `warehouse_24x24`, `maze_24x24`, `open_obstacles_24x24`.
- **3 real downsampled MovingAI Lab maps (`48×48`)** prepared via `load_movingai_map`, `downsample_grid`, `seal_unreachable_pockets`, and `save_movingai_map` in `src/utils/map_loader.py` (full provenance and SHA-256 hashes in `benchmarks/movingai_manifest.json`):
  - `movingai_berlin_48x48.map` (`Berlin_1_256.map`, raw `256×256`, `city_street`, 1326 reachable free cells after sealing)
  - `movingai_den312d_48x48.map` (`den312d.map`, raw `81×65`, `game_dungeon`, 953 reachable free cells after sealing)
  - `movingai_warehouse_48x48.map` (`warehouse-10-20-10-2-1.map`, raw `63×161`, `warehouse`, 906 reachable free cells after sealing)
- **Source & license:** Nathan Sturtevant Moving AI Lab 2D Grid / MAPF Benchmarks (`https://movingai.com/benchmarks/mapf/mapf-map.zip`, pages `https://movingai.com/benchmarks/grids.html` and `https://movingai.com/benchmarks/mapf.html`). Licensed under **ODC-By 1.0** (`https://opendatacommons.org/licenses/by/1-0/`); Dragon Age maps distributed with BioWare permission for research and testing purposes.
- **Downsampling parameters:** `target_shape = [48, 48]`, `obstacle_threshold = 0.25`, `seal_unreachable_pockets = true`.

### Disjoint Tuning Set (`benchmarks/tuning/`) & Parameter Provenance
To avoid tuning on reporting maps, three separate MovingAI maps are reserved strictly for tuning and post-hoc sensitivity checks: `tuning_lak303d_48x48.map` (376 free cells), `tuning_ht_chantry_48x48.map` (626 free cells), and `tuning_room64_48x48.map` (1224 free cells).

- **Selected on tuning set (`results/tables/tuning_table.md`):** `obstacle_threshold = 0.25` (mean raw free `53.65%`, sealed free `32.20%`, pocket loss `28.52%`, 100% 4-connectivity for DARP and `kmeans_connected`), compared against `0.35` (`34.79%` sealed) and `0.50` (`36.49%` sealed).
- **Honest note on pre-existing algorithm defaults:** It is **unknown** how the original pre-existing defaults (`DARP` `additive+geodesic`, `kmeans_connected` `max_iters=100`, `tmstc_star` `max_swaps=250`) were chosen before this audit. A post-hoc sensitivity audit on the disjoint tuning set shows:
  - `darp`: `additive+geodesic` `230.0` median makespan (`53.19 ms`) vs `additive+euclidean` `230.0` (`59.34 ms`), `multiplicative+geodesic` `232.0` (`110.34 ms`), `multiplicative+euclidean` `232.0` (`93.65 ms`).
  - `kmeans_connected`: `max_iters=50/100/200` all yielded `346.0` median makespan (`7.22 ms` at default `100`).
  - `tmstc_star`: `max_swaps=50/100/250` all yielded `120.0` coarse turns (`4.51 ms` at default `250`).

## Module Ownership

### DARP Partitioning Module (Member 1)
- `src/partitioning/darp.py`: DARP core partitioning (`darp_partition`, `DARP`, `DARPConfig`) with geodesic/euclidean distance, additive & multiplicative weighting, connectivity repair, and exact load balancing. Auto-detects `0/1` and `0/-1` input grids and always outputs `-1` for obstacles.
- `src/partitioning/darp_refine.py`: Partition refinement extensions (`ls`, `alns`, `ga`) and heterogeneous robot speeds (`Robot`).
- `src/partitioning/darp_ablation.py`: Controlled ablations (learning rate schedule, euclidean vs geodesic distance metric on a `48×48` U-shaped obstacle map, and log-log runtime scaling across `16×16` to `128×128`).
- `src/visualization/darp_visualizer.py`: Exports static dashboard (`darp_dashboard.png`), pipeline stages (`darp_stages.png`), and evolution GIF (`darp_evolution.gif`).
- `src/visualization/darp_app.py`: Local interactive browser UI (**DARP Studio**).
- `experiments/run_extensions.py`: Extension benchmark across `k in {2, 4, 6, 8}`, 30 seeds, budget 600 (homogeneous `results_ext/` and heterogeneous speeds `[1.0, 2.0, 0.5, 1.5]` `results_het/`).

### Coverage & Theory Modules (Member 2)
- `src/coverage/stc.py`: Linear-time `O(N)` Spanning Tree Coverage (coarse `2×2` Hamiltonian circumnavigation, partial-cell analysis, and fringe domino splicing + bridge tree for `100%` coverage).
- `src/coverage/turn_reduction.py`: Turn-Minimizing Spanning Tree Coverage (`TMSTC*`) via exact 4-bit local XOR turn cost, greedy Kruskal, 1-edge-swap local search, and path smoothing.
- `src/theory/tree_cover_bounds.py`: Polynomial-time `PARTITION` to Min-Max Tree Cover NP-hardness reduction, `<= 2 * W(T)` double-tree walk bound, Even et al. (2004) `4`-approximation, and exact HiGHS MILP verifier.
- `experiments/run_coverage_analysis.py`: Automated evaluation for STC, TMSTC*, and Min-Max Tree Cover (outputs to `results/coverage_analysis/`), marking any method with `<100%` coverage as `Invalid (<100% cov)` and excluding it from makespan/length/turns/balance comparisons and Wilcoxon tests on those metrics.

### Baseline Partitioning, Evaluation, Benchmarks & Tests (Member 3)
- `src/partitioning/baseline_voronoi.py`: Geodesic Voronoi (`O(H*W)`, provably 4-connected), Euclidean & Manhattan Voronoi, Lloyd k-means with Hungarian 1-to-1 matching (`kmeans`), and connectivity-repaired `kmeans_connected`.
- `src/utils/map_loader.py` & `benchmarks/*.map`: `.map` parser/writer, `downsample_grid`, `seal_unreachable_pockets`, `sample_robot_starts`.
- `src/evaluation/metrics.py`: Standard metrics, conflict checker, analytical lower bounds (open-walk & closed-tour), and exact small-instance MILP lower bounds (`compute_mip_lower_bound` via `scipy.optimize.milp`).
- `src/evaluation/statistical_tests.py`: Descriptive summaries (median + IQR), paired Wilcoxon signed-rank test, Vargha–Delaney $\hat{A}_{12}$ effect sizes, Holm–Bonferroni correction, and Markdown/LaTeX table generators.
- `src/evaluation/pipeline.py`: Unified end-to-end pipeline integrating DARP, baselines, and STC.
- `experiments/prepare_movingai_maps.py`, `experiments/run_benchmarks.py`, `experiments/plot_results.py`, `tests/`.

## Lower Bound & Optimality Gap Clarification

- The reported **optimality gap** in `summary_table.md` and `per_map_summary_table.md` is computed against an **analytical lower bound** ($\max(\text{area bound}, \text{eccentricity bound})$), **not** the true global optimum $M^*$. Because $LB_{\text{analytical}} \le M^*$, the true gap to $M^*$ is at most the reported gap.
- Exact **MILP lower bounds** (`scipy.optimize.milp` / HiGHS) are computed **only on small verification instances** ($N \le 80$ free cells: `small_empty_6x6`, `small_pillar_6x6`, `small_corridor_8x8`).

## Integrated Benchmark Summary (`results/tables/summary_table.md`)

Evaluated on one machine over **7 maps** (4 synthetic `24×24` + 3 real downsampled MovingAI `48×48`) × $k \in \{2,\dots,8\}$ × 30 paired seeds (**1,470 runs per method**) using closed-tour STC (`stc_cover`). A run is **valid** only if coverage is 100%; methods with runs below 100% coverage are marked `Invalid (<100% cov)` and excluded from makespan, total length, turns, balance, and gap comparisons.

| Method | Valid 100% Cov | Conn. (%) | Cov. (%) | Makespan (Med [IQR]) | Total Len (Med) | Turns (Med) | Balance Ratio | Opt. Gap (%) | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `darp` | 1470/1470 (100.0%) | 100.0 | 100.00 | 174.0 [215.5] | 490.0 | 239.0 | 1.109 | 25.64 | 85.67 |
| `voronoi_geodesic` | 1470/1470 (100.0%) | 100.0 | 100.00 | 223.0 [356.0] | 464.0 | 220.0 | 1.659 | 45.65 | 23.35 |
| `kmeans_connected` | 1470/1470 (100.0%) | 100.0 | 100.00 | 222.0 [386.0] | 459.0 | 211.0 | 1.783 | 49.51 | 46.57 |
| `voronoi_euclidean` | 403/1470 (27.4%) | 27.4 | 92.15 | Invalid (<100% cov) | -- | -- | -- | -- | 17.70 |
| `kmeans` | 210/1470 (14.3%) | 14.3 | 69.41 | Invalid (<100% cov) | -- | -- | -- | -- | 30.50 |

Paired Wilcoxon signed-rank tests (Holm–Bonferroni adjusted, `results/tables/wilcoxon_table.md`):
- `darp` vs `voronoi_geodesic`: makespan `174.00` vs `223.00` (adj. $p = 7.221 \times 10^{-236}$, $\hat{A}_{12} = 0.375$), balance `1.11` vs `1.66` (adj. $p = 3.106 \times 10^{-240}$, $\hat{A}_{12} = 0.077$), gap `25.64%` vs `45.65%` (adj. $p = 1.029 \times 10^{-237}$, $\hat{A}_{12} = 0.169$). Trade-off: longer total length `490.00` vs `464.00` (adj. $p = 3.974 \times 10^{-215}$, $\hat{A}_{12} = 0.580$).
- `darp` vs `kmeans_connected`: makespan `174.00` vs `222.00` (adj. $p = 1.803 \times 10^{-221}$, $\hat{A}_{12} = 0.368$), balance `1.11` vs `1.78` (adj. $p = 4.113 \times 10^{-233}$, $\hat{A}_{12} = 0.118$), gap `25.64%` vs `49.51%` (adj. $p = 3.916 \times 10^{-224}$, $\hat{A}_{12} = 0.189$).
- **Updated finding vs. earlier 4-map run:** `voronoi_geodesic` and `kmeans_connected` are **no longer statistically indistinguishable** on the 7-map benchmark: makespan `223.00` vs `222.00` (adj. $p = 2.567 \times 10^{-12}$, $\hat{A}_{12} = 0.485$), balance `1.66` vs `1.78` (adj. $p = 7.589 \times 10^{-18}$), gap `45.65%` vs `49.51%` (adj. $p = 0.0001763$).
- Coverage vs unrepaired baselines: `darp` vs `voronoi_euclidean` (`100.00%` vs `96.00%` median, adj. $p = 1.967 \times 10^{-175}$, $\hat{A}_{12} = 0.863$); `darp` vs `kmeans` (`100.00%` vs `69.63%` median, adj. $p = 8.029 \times 10^{-207}$, $\hat{A}_{12} = 0.929$).

### Small-Instance MILP Bounds (`results/tables/small_mip_gap_table.md`)
On `small_corridor_8x8` (Analytical LB `20.60`, MILP LB `20.67`), `darp` achieves mean makespan `27.80` (gap `26.24%`), `kmeans_connected` `29.40` (`29.12%`), and `voronoi_geodesic` `32.00` (`34.71%`). On `small_empty_6x6` (LB `13.40`), `kmeans_connected` achieves `16.53` (`18.67%`) vs `darp` `17.27` (`22.41%`) and `voronoi_geodesic` `20.40` (`33.26%`). On `small_pillar_6x6` (LB `12.47`), `darp` achieves `14.67` (`14.76%`) vs `kmeans_connected` `15.27` (`17.18%`) and `voronoi_geodesic` `16.13` (`21.96%`).

### DARP Refinement Extensions (`results_ext/` and `results_het/`)
Evaluated with `k in {2, 4, 6, 8}`, 30 seeds, 1,440 runs per suite, `budget = 600`:
- **Homogeneous (`results_ext/`):** `darp` (border `91.5`, maxdev `0.25%`, `0.03 s`), `ls` (border `91.0`, maxdev `1.27%`, `0.97 s`, vs darp `225/135/0`, $p = 1.1 \times 10^{-38}$), `alns` (border `80.5`, maxdev `1.27%`, `1.45 s`, vs darp `234/126/0`, $p = 3.7 \times 10^{-40}$), `ga` (border `91.5`, maxdev `0.25%`, `1.64 s`, vs darp `46/308/6`, $p = 7.3 \times 10^{-7}$).
- **Heterogeneous speeds `[1.0, 2.0, 0.5, 1.5]` (`results_het/`):** `darp` (border `91.5`, maxdev `0.17%`, `0.04 s`), `ls` (border `97.5`, maxdev `2.21%`, `1.18 s`, vs darp `302/58/0`, $p = 2.8 \times 10^{-51}$), `alns` (border `97.5`, maxdev `1.98%`, `1.69 s`, vs darp `298/62/0`, $p = 1.3 \times 10^{-50}$), `ga` (border `92.0`, maxdev `0.76%`, `1.86 s`, vs darp `192/63/105`, $p = 4.5 \times 10^{-14}$).

<p align="center">
  <img src="results/figures/partition_comparison_demo.png" alt="Partition & Coverage Demo" />
  <br />
  <em><sub>4-robot partition & STC coverage comparison</sub></em>
</p>
<p align="center">
  <img src="results/figures/makespan_vs_k.png" alt="Makespan vs Lower Bound" />
  <br />
  <em><sub>Makespan (median + IQR) vs. analytical lower bound across k = 2..8</sub></em>
</p>
<p align="center">
  <img src="results/figures/optimality_gap_vs_k.png" alt="Optimality Gap vs k" />
  <br />
  <em><sub>Optimality gap (%) vs. analytical lower bound across k = 2..8</sub></em>
</p>
<p align="center">
  <img src="results/figures/runtime_scaling_loglog.png" alt="Log-log Scaling" width="520" />
  <br />
  <em><sub>Log-log runtime scaling</sub></em>
</p>
