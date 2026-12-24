"""Unit tests for Voronoi and k-means baseline partitioners."""

import numpy as np
import pytest

from src.partitioning.baseline_voronoi import (
    kmeans_partition,
    verify_partition,
    voronoi_partition,
)
from src.utils.map_loader import sample_robot_starts


def _u_shape_obstacle_grid() -> np.ndarray:
    """Grid with a vertical wall creating a non-convex detour where Euclidean Voronoi disconnects."""
    grid = np.zeros((10, 10), dtype=np.uint8)
    grid[1:9, 4] = 1
    return grid


def test_geodesic_voronoi_guarantees_connectivity_with_obstacles() -> None:
    grid = _u_shape_obstacle_grid()
    starts = [(5, 3), (5, 5), (0, 0), (9, 9)]
    res = voronoi_partition(grid, starts, metric="geodesic")

    assert res.is_connected is True
    assert res.all_starts_owned is True
    assert res.disconnected_robots == []
    assert sum(res.cell_counts) == int(np.count_nonzero(grid == 0))
    stats = verify_partition(grid, res.assignment, starts)
    assert stats["obstacles_clean"] is True
    assert stats["coverage_fraction"] == pytest.approx(1.0)


def test_euclidean_voronoi_can_disconnect_across_walls() -> None:
    # Wall open only at row 0, where Robot 1 sits at (0, 5). Robot 0 at (5, 3) is
    # closer in Euclidean distance to (5, 5) across the wall, creating an island!
    grid = np.zeros((11, 11), dtype=np.uint8)
    grid[1:11, 4] = 1
    starts = [(5, 3), (0, 5)]
    euc = voronoi_partition(grid, starts, metric="euclidean")
    geo = voronoi_partition(grid, starts, metric="geodesic")

    assert euc.is_connected is False
    assert 0 in euc.disconnected_robots
    assert geo.is_connected is True


def test_kmeans_partition_covers_all_reachable_cells_and_owns_starts() -> None:
    grid = np.zeros((12, 12), dtype=np.uint8)
    grid[3:9, 5] = 1
    starts = sample_robot_starts(grid, k=4, seed=7, min_manhattan_separation=3)
    res = kmeans_partition(grid, starts)

    assert res.all_starts_owned is True
    assert sum(res.cell_counts) == int(np.count_nonzero(grid == 0))
    assert np.all(res.assignment[grid != 0] == -1)


def test_kmeans_connected_guarantees_4_connectivity_on_maze() -> None:
    grid = np.zeros((12, 12), dtype=np.uint8)
    grid[1:10, 4] = 1
    grid[2:11, 8] = 1
    starts = [(5, 3), (1, 5), (9, 7), (5, 10)]
    res = kmeans_partition(grid, starts, repair_connectivity=True)

    assert res.method == "kmeans_connected"
    assert res.is_connected is True
    assert res.all_starts_owned is True
    assert res.disconnected_robots == []
    assert sum(res.cell_counts) == int(np.count_nonzero(grid == 0))
    stats = verify_partition(grid, res.assignment, starts)
    assert stats["is_connected"] is True
    assert stats["coverage_fraction"] == pytest.approx(1.0)


def test_voronoi_rejects_invalid_starts() -> None:
    grid = np.zeros((5, 5), dtype=np.uint8)
    grid[2, 2] = 1
    with pytest.raises(ValueError):
        voronoi_partition(grid, [(2, 2), (0, 0)], metric="geodesic")
    with pytest.raises(ValueError):
        voronoi_partition(grid, [(0, 0), (0, 0)], metric="geodesic")
