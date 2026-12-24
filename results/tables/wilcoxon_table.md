| Metric | Comparison | Test | Median A | Median B | Statistic | p-value | Adj. p | Sig (0.05) | A12 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| makespan | darp vs voronoi_geodesic | Wilcoxon signed-rank | 96.00 | 132.00 | 714.00 | 6.973e-137 | 9.065e-136 | Yes | 0.294 |
| total_length | darp vs voronoi_geodesic | Wilcoxon signed-rank | 428.00 | 400.00 | 12161.50 | 8.833e-116 | 6.183e-115 | Yes | 0.658 |
| workload_balance_ratio | darp vs voronoi_geodesic | Wilcoxon signed-rank | 1.09 | 1.55 | 50.00 | 4.954e-139 | 6.935e-138 | Yes | 0.060 |
| optimality_gap_pct | darp vs voronoi_geodesic | Wilcoxon signed-rank | 17.07 | 39.02 | 839.50 | 1.176e-136 | 1.411e-135 | Yes | 0.141 |
| makespan | darp vs kmeans_connected | Wilcoxon signed-rank | 96.00 | 136.00 | 9071.00 | 4.059e-121 | 3.247e-120 | Yes | 0.296 |
| total_length | darp vs kmeans_connected | Wilcoxon signed-rank | 428.00 | 400.00 | 4244.00 | 2.32e-128 | 2.32e-127 | Yes | 0.687 |
| workload_balance_ratio | darp vs kmeans_connected | Wilcoxon signed-rank | 1.09 | 1.59 | 1810.50 | 8.136e-133 | 8.95e-132 | Yes | 0.139 |
| optimality_gap_pct | darp vs kmeans_connected | Wilcoxon signed-rank | 17.07 | 39.66 | 8654.50 | 1.015e-121 | 9.138e-121 | Yes | 0.207 |
| makespan | voronoi_geodesic vs kmeans_connected | Wilcoxon signed-rank | 132.00 | 136.00 | 165875.00 | 0.8117 | 0.8117 | No | 0.492 |
| total_length | voronoi_geodesic vs kmeans_connected | Wilcoxon signed-rank | 400.00 | 400.00 | 76168.00 | 3.505e-34 | 1.402e-33 | Yes | 0.546 |
| workload_balance_ratio | voronoi_geodesic vs kmeans_connected | Wilcoxon signed-rank | 1.55 | 1.59 | 153791.00 | 0.003523 | 0.01057 | Yes | 0.473 |
| optimality_gap_pct | voronoi_geodesic vs kmeans_connected | Wilcoxon signed-rank | 39.02 | 39.66 | 159209.50 | 0.2208 | 0.4417 | No | 0.486 |
| coverage_pct | darp vs voronoi_euclidean | Wilcoxon signed-rank | 100.00 | 99.52 | 0.00 | 5.109e-81 | 2.554e-80 | Yes | 0.788 |
| coverage_pct | darp vs kmeans | Wilcoxon signed-rank | 100.00 | 75.00 | 0.00 | 4.72e-111 | 2.832e-110 | Yes | 0.898 |
