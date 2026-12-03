"""Unit tests for CCPP metrics, conflict checker, and analytical/MILP lower bounds."""

import numpy as np
import pytest

from src.evaluation.metrics import (
    compute_lower_bounds,
    compute_mip_lower_bound,
    count_path_conflicts,
    count_turns,
    evaluate_ccpp_solution,
    path_length,
)


def test_path_length_and_turns() -> None:
    straight = [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert path_length(straight) == 3
    assert count_turns(straight) == 0

    with_turns = [(0, 0), (0, 1), (1, 1), (1, 1), (0, 1)]  # 90 deg, wait, 180 deg U-turn
    assert count_turns(with_turns) == 3


def test_conflict_detection_vertex_and_swap() -> None:
    p1 = [(0, 0), (0, 1), (0, 2)]
    p2 = [(0, 2), (0, 1), (0, 0)]  # Vertex collision at t=1 at (0,1)
    v, e, tot = count_path_conflicts([p1, p2])
    assert v == 1
    assert e == 0
    assert tot == 1

    p3 = [(0, 0), (0, 1)]
    p4 = [(0, 1), (0, 0)]  # Edge swap conflict between t=0 and t=1
    v2, e2, tot2 = count_path_conflicts([p3, p4])
    assert v2 == 0
    assert e2 == 1
    assert tot2 == 1


def test_lower_bounds_are_valid_and_mip_is_at_least_analytical() -> None:
    grid = np.zeros((4, 4), dtype=np.uint8)
    starts = [(0, 0), (3, 3)]
    lbs = compute_lower_bounds(grid, starts, include_mip=True, mip_max_cells=64)

    # 16 cells, 2 robots -> ceil(16/2) - 1 = 7 steps open walk; closed tour >= 8
    assert lbs.lb_area_open == 7
    assert lbs.lb_makespan_open >= 7
    assert lbs.lb_area_closed == 8
    assert lbs.lb_makespan_closed >= 8
    assert lbs.lb_mip_open is not None
    assert lbs.lb_mip_open >= lbs.lb_makespan_open
    assert lbs.lb_mip_closed is not None
    assert lbs.lb_mip_closed >= lbs.lb_makespan_closed


def test_mip_lb_captures_imbalanced_corner_starts() -> None:
    # Both robots start in top-left corner of a 6x6 grid:
    # farthest cell (5,5) is at distance 10 -> eccentricity LB = 10, area LB = 17.
    grid = np.zeros((6, 6), dtype=np.uint8)
    starts = [(0, 0), (0, 1)]
    lb_mip = compute_mip_lower_bound(grid, starts, closed_tour=False, max_cells=64)
    assert lb_mip is not None
    assert lb_mip >= 17


def test_evaluate_ccpp_solution_full_coverage_4x2_grid() -> None:
    grid = np.zeros((2, 4), dtype=np.uint8)
    starts = [(0, 0), (0, 2)]
    p0 = [(0, 0), (1, 0), (1, 1), (0, 1)]
    p1 = [(0, 2), (1, 2), (1, 3), (0, 3)]
    metrics = evaluate_ccpp_solution(grid, [p0, p1], starts, is_closed_tour=False)

    assert metrics.makespan == 3
    assert metrics.total_length == 6
    assert metrics.coverage_pct == pytest.approx(100.0)
    assert metrics.overlap_pct == pytest.approx(0.0)
    assert metrics.remaining_conflicts == 0
    assert metrics.workload_balance_ratio == pytest.approx(1.0)
    assert metrics.jains_fairness_index == pytest.approx(1.0)
    assert metrics.optimality_gap_pct == pytest.approx(0.0)
