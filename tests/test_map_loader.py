"""Unit tests for MovingAI map loader, downsampler, and start sampler."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.utils.map_loader import (
    connected_components_4,
    downsample_grid,
    load_benchmark_maps,
    load_movingai_map,
    sample_robot_starts,
    save_movingai_map,
    seal_unreachable_pockets,
)


def test_save_and_load_movingai_roundtrip(tmp_path: Path) -> None:
    grid = np.array(
        [
            [1, 1, 1, 1],
            [1, 0, 0, 1],
            [1, 0, 1, 1],
            [1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    out = tmp_path / "tiny.map"
    save_movingai_map(grid, out)
    loaded = load_movingai_map(out)
    assert np.array_equal(loaded, grid)


def test_downsample_grid_threshold() -> None:
    grid = np.zeros((8, 8), dtype=np.uint8)
    grid[0:2, 0:2] = 1  # 4/4 = 1.0 obstacle in top-left 2x2 block
    grid[2, 2] = 1      # 1/4 = 0.25 obstacle in next block
    down = downsample_grid(grid, factor=2, obstacle_threshold=0.5)
    assert down.shape == (4, 4)
    assert down[0, 0] == 1
    assert down[1, 1] == 0


def test_seal_unreachable_pockets_and_sampling() -> None:
    grid = np.ones((7, 7), dtype=np.uint8)
    grid[1:6, 1:4] = 0  # Main component: 15 cells
    grid[1, 5] = 0      # Isolated 1-cell pocket
    assert len(connected_components_4(grid)) == 2

    sealed = seal_unreachable_pockets(grid)
    assert len(connected_components_4(sealed)) == 1
    assert sealed[1, 5] == 1

    s1 = sample_robot_starts(sealed, k=4, seed=123, min_manhattan_separation=2)
    s2 = sample_robot_starts(sealed, k=4, seed=123, min_manhattan_separation=2)
    assert s1 == s2
    assert len(set(s1)) == 4
    assert all(sealed[r, c] == 0 for r, c in s1)


def test_benchmark_maps_are_valid_and_connected() -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    maps = load_benchmark_maps(benchmarks_dir)
    assert len(maps) >= 7
    expected_movingai = {
        "movingai_berlin_48x48",
        "movingai_den312d_48x48",
        "movingai_warehouse_48x48",
    }
    assert expected_movingai.issubset(set(maps.keys()))
    for name, grid in maps.items():
        assert grid.ndim == 2
        comps = connected_components_4(grid)
        assert len(comps) == 1, f"Benchmark map {name} should have a single connected free component"
        if name in expected_movingai:
            assert grid.shape == (48, 48)


def test_tuning_maps_are_disjoint_and_manifest_reproducible() -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    reporting_maps = load_benchmark_maps(benchmarks_dir)
    tuning_dir = benchmarks_dir / "tuning"
    tuning_maps = load_benchmark_maps(tuning_dir)
    assert len(tuning_maps) == 3
    assert set(reporting_maps.keys()).isdisjoint(set(tuning_maps.keys()))
    for name, grid in tuning_maps.items():
        assert grid.shape == (48, 48)
        assert len(connected_components_4(grid)) == 1

    manifest_path = benchmarks_dir / "movingai_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "movingai.com" in manifest["source_url"]
    assert "ODC-By" in manifest["license"]
    assert manifest["downsampling_parameters"]["target_shape"] == [48, 48]
    assert manifest["downsampling_parameters"]["obstacle_threshold"] == pytest.approx(0.25)

    raw_warehouse = benchmarks_dir / "raw_movingai" / "warehouse-10-20-10-2-1.map"
    assert raw_warehouse.exists()
    rebuilt = seal_unreachable_pockets(
        downsample_grid(load_movingai_map(raw_warehouse), target_shape=(48, 48), obstacle_threshold=0.25)
    )
    assert np.array_equal(rebuilt, reporting_maps["movingai_warehouse_48x48"])
