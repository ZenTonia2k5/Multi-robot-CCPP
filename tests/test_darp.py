"""
Contract unit tests for Member 1's DARP partitioning module.

Automatically skipped while `src/partitioning/darp.py` is unimplemented; once Member 1
exposes `darp_partition` / `solve_darp` / `run_darp`, verifies connectivity,
start ownership, and area balance.
"""

import numpy as np
import pytest

from src.evaluation.pipeline import is_darp_available, run_partitioner
from src.utils.map_loader import sample_robot_starts


def test_darp_balance_and_connectivity() -> None:
    if not is_darp_available():
        pytest.skip("Member 1's DARP is not implemented yet in src/partitioning/darp.py")

    grid = np.zeros((16, 16), dtype=np.uint8)
    grid[4:12, 8] = 1
    starts = sample_robot_starts(grid, k=4, seed=42, min_manhattan_separation=3)
    res = run_partitioner("darp", grid, starts)

    assert res.is_connected is True
    assert res.all_starts_owned is True
    assert sum(res.cell_counts) == int(np.count_nonzero(grid == 0))
    assert max(res.cell_counts) - min(res.cell_counts) <= max(2, int(0.1 * np.mean(res.cell_counts)))
