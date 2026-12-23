# Multi-robot CCPP
DARP, tree cover, local search Description k robots jointly cover an area, minimizing makespan. Two lines of work: partitioning + STC (DARP) and min-max rooted tree cover (MIP + heuristics, within 4× of optimal – RA-L 2023). Recent: LS-MCPP (100 robots on 256×256 grids), TMSTC* (22.4% fewer turns). Minimum requirements Implement DARP + STC and a partitioning baseline (Voronoi or k-means); k = 2–8 robots, ≥ 3 maps; report makespan, total length, workload balance, coverage, turns and runtime. Algorithm analysis Min-max tree cover is NP-hard (reduction from Partition), and the constant-factor approximation idea (Even et al. 2004); a tour around a tree has length ≤ 2 × the tree weight; complexity and convergence conditions of DARP. Extensions (optional) Local search / GA / ALNS to refine the partition; partially reproduce LS-MCPP; heterogeneous robots. Benchmarks Downsampled MovingAI grids; instances shipped with LS-MCPP

## Coverage & Theory Modules (STC, TMSTC*, Min-Max Tree Cover)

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
