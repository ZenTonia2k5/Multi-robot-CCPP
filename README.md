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
- `../report/stc_and_tree_cover_report.md`: Technical report covering STC, TMSTC*, metrics, and algorithm analysis.

### Quick Run

```bash
python -m pytest -v
python experiments/run_coverage_analysis.py
python experiments/run_coverage_analysis.py --quick
```

