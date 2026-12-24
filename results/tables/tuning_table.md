### Downsampling Threshold Selection on Disjoint Tuning Set (`benchmarks/tuning/`)

| Obstacle Threshold | Target Shape | Mean Raw Free (%) | Mean Sealed Free (%) | Mean Pocket Loss (%) | DARP 4-Conn (%) | Connected k-means 4-Conn (%) | Selected |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.25 | 48x48 | 53.65 | 32.20 | 28.52 | 100.0 | 100.0 | Yes |
| 0.35 | 48x48 | 53.65 | 34.79 | 26.54 | 100.0 | 100.0 | No |
| 0.50 | 48x48 | 53.65 | 36.49 | 25.02 | 100.0 | 100.0 | No |

### Post-Hoc Parameter Sensitivity Audit on Disjoint Tuning Set (`benchmarks/tuning/`)

| Algorithm | Parameter Setting | 4-Conn (%) | Median Makespan / Coarse Turns | Median Runtime (ms) | Pre-Existing Default |
| --- | --- | ---: | ---: | ---: | :---: |
| darp | weighting=additive, metric=geodesic | 100.0 | 230.0 (makespan) | 53.19 | Yes |
| darp | weighting=additive, metric=euclidean | 100.0 | 230.0 (makespan) | 59.34 | No |
| darp | weighting=multiplicative, metric=geodesic | 100.0 | 232.0 (makespan) | 110.34 | No |
| darp | weighting=multiplicative, metric=euclidean | 100.0 | 232.0 (makespan) | 93.65 | No |
| kmeans_connected | max_iters=50 | 100.0 | 346.0 (makespan) | 6.34 | No |
| kmeans_connected | max_iters=100 | 100.0 | 346.0 (makespan) | 7.22 | Yes |
| kmeans_connected | max_iters=200 | 100.0 | 346.0 (makespan) | 5.84 | No |
| tmstc_star | max_swaps=50 | 100.0 | 120.0 (coarse turns) | 4.82 | No |
| tmstc_star | max_swaps=100 | 100.0 | 120.0 (coarse turns) | 5.30 | No |
| tmstc_star | max_swaps=250 | 100.0 | 120.0 (coarse turns) | 4.51 | Yes |
