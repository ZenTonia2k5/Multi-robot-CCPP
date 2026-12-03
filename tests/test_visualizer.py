"""Unit tests for visualization and GIF animation helpers."""

from pathlib import Path

import numpy as np

from src.evaluation.pipeline import run_ccpp_pipeline
from src.visualization.visualizer import (
    animate_coverage,
    plot_coverage_paths,
    plot_partition,
)


def test_visualizer_outputs_png_and_gif(tmp_path: Path) -> None:
    grid = np.zeros((8, 8), dtype=np.uint8)
    grid[2:6, 4] = 1
    starts = [(0, 0), (7, 7)]
    res = run_ccpp_pipeline(grid, starts, partitioner="voronoi_geodesic", include_mip_lb=False)

    part_png = tmp_path / "partition.png"
    path_png = tmp_path / "paths.png"
    sim_gif = tmp_path / "sim.gif"

    plot_partition(grid, res.partition.assignment, starts, output_path=part_png)
    plot_coverage_paths(grid, res.paths, starts, assignment=res.partition.assignment, output_path=path_png)
    animate_coverage(grid, res.paths, starts, output_gif=sim_gif, fps=5, max_frames=20)

    assert part_png.exists() and part_png.stat().st_size > 0
    assert path_png.exists() and path_png.stat().st_size > 0
    assert sim_gif.exists() and sim_gif.stat().st_size > 0
