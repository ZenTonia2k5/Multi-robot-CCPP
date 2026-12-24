"""End-to-end integration tests for the Multi-Robot CCPP pipeline and benchmarks."""

from pathlib import Path

import numpy as np
import pytest

from experiments.run_benchmarks import run_benchmarks
from src.evaluation.pipeline import run_ccpp_pipeline
from src.utils.map_loader import load_benchmark_maps, sample_robot_starts, seal_unreachable_pockets


def _assert_valid_4_connected_path(grid: np.ndarray, path: list[tuple[int, int]], start: tuple[int, int]) -> None:
    assert len(path) >= 1
    assert path[0] == start
    for r, c in path:
        assert grid[r, c] == 0
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) <= 1


@pytest.mark.parametrize("partitioner", ["voronoi_geodesic", "kmeans_connected"])
@pytest.mark.parametrize("k", [2, 4, 8])
def test_connected_partitioners_achieve_full_coverage_zero_conflicts(
    partitioner: str, k: int
) -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    maps = load_benchmark_maps(benchmarks_dir, map_names=["room_24x24", "maze_24x24"])

    for _, raw_grid in maps.items():
        grid = seal_unreachable_pockets(raw_grid)
        starts = sample_robot_starts(grid, k=k, seed=42, min_manhattan_separation=2)
        res = run_ccpp_pipeline(grid, starts, partitioner=partitioner, include_mip_lb=False)

        assert res.partition.is_connected is True
        assert res.metrics.coverage_pct == pytest.approx(100.0)
        assert res.metrics.remaining_conflicts == 0
        ref_lb = (
            res.metrics.lower_bounds.lb_makespan_closed
            if res.metrics.is_closed_tour
            else res.metrics.lower_bounds.lb_makespan_open
        )
        assert res.metrics.makespan >= ref_lb
        for i, p in enumerate(res.paths):
            _assert_valid_4_connected_path(grid, p, starts[i])


def test_benchmark_runner_smoke_e2e(tmp_path: Path) -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    out_dir = tmp_path / "results"
    summary = run_benchmarks(
        benchmarks_dir=benchmarks_dir,
        output_dir=out_dir,
        k_values=[2, 4],
        runs=3,
        base_seed=42,
        methods=["voronoi_geodesic", "kmeans_connected", "kmeans"],
        include_small_mip=True,
    )

    assert (out_dir / "benchmark_runs.csv").exists()
    assert (out_dir / "small_instance_mip_gap.csv").exists()
    assert (out_dir / "benchmark_summary.json").exists()
    assert len(summary["wilcoxon_tests"]) >= 1
    assert summary["overall_by_method"]["voronoi_geodesic"]["connected_rate"] == pytest.approx(1.0)
    assert summary["overall_by_method"]["voronoi_geodesic"]["valid_rate"] == pytest.approx(1.0)
    assert summary["overall_by_method"]["kmeans_connected"]["connected_rate"] == pytest.approx(1.0)
    assert summary["overall_by_method"]["kmeans_connected"]["valid_rate"] == pytest.approx(1.0)


@pytest.mark.parametrize("partitioner", ["darp", "voronoi_geodesic", "kmeans_connected"])
def test_movingai_48x48_full_coverage_zero_conflicts(partitioner: str) -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    maps = load_benchmark_maps(benchmarks_dir, map_names=["movingai_warehouse_48x48"])
    grid = seal_unreachable_pockets(maps["movingai_warehouse_48x48"])
    starts = sample_robot_starts(grid, k=4, seed=42, min_manhattan_separation=2)
    res = run_ccpp_pipeline(grid, starts, partitioner=partitioner, include_mip_lb=False)

    assert res.partition.is_connected is True
    assert res.metrics.coverage_pct == pytest.approx(100.0)
    assert res.metrics.remaining_conflicts == 0
    for i, p in enumerate(res.paths):
        _assert_valid_4_connected_path(grid, p, starts[i])
