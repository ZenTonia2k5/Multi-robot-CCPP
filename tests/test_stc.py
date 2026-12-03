"""
Contract unit tests for Member 2's Spanning Tree Coverage (STC) module.

Automatically skipped while `src/coverage/stc.py` is unimplemented; once Member 2
exposes `stc_cover` / `plan_stc` / `plan_coverage` / `generate_stc_paths`,
verifies 100% single-visit coverage, closed-tour validity, and zero conflicts.
"""

import numpy as np
import pytest

from src.evaluation.metrics import evaluate_ccpp_solution
from src.evaluation.pipeline import is_stc_available, plan_coverage_paths
from src.partitioning.baseline_voronoi import voronoi_partition


def test_stc_full_coverage_and_valid_tour() -> None:
    if not is_stc_available():
        pytest.skip("Member 2's STC is not implemented yet in src/coverage/stc.py")

    grid = np.zeros((12, 12), dtype=np.uint8)
    starts = [(0, 0), (11, 11)]
    part = voronoi_partition(grid, starts, metric="geodesic")
    paths, planner_used, used_closed = plan_coverage_paths(
        grid, part.assignment, starts, planner="stc", closed_tour=True
    )
    assert planner_used == "stc"
    assert used_closed is True

    metrics = evaluate_ccpp_solution(grid, paths, starts, is_closed_tour=True)
    assert metrics.coverage_pct == pytest.approx(100.0)
    assert metrics.remaining_conflicts == 0
    for i, path in enumerate(paths):
        assert path[0] == starts[i]
        assert path[-1] == starts[i]
