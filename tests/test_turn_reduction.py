"""
Unit and stress tests for TMSTC* turn reduction and trajectory smoothing.

Verifies the exact 4-bit local turn formula, greedy Kruskal tree construction,
1-edge-swap local search, path smoothing on edge-case topologies, and integration
with Member 3's turn and CCPP evaluation metrics.

Owned by Member 2.
"""

from pathlib import Path

import numpy as np
import pytest

from src.coverage.stc import (
    analyze_coarse_grid,
    build_coarse_spanning_tree,
    build_stc_cycle_from_tree,
)
from src.coverage.turn_reduction import (
    build_tmstc_spanning_tree,
    compare_turn_reduction,
    compute_tree_turn_cost,
    local_search_tree_turns,
    smooth_coverage_path,
    tmstc_star_cover,
)
from src.evaluation.metrics import count_turns, evaluate_ccpp_solution
from src.partitioning.baseline_voronoi import voronoi_partition
from src.utils.map_loader import (
    load_benchmark_maps,
    sample_robot_starts,
    seal_unreachable_pockets,
)


def _cyclic_turns_of_simple_cycle(cycle: list[tuple[int, int]]) -> int:
    n = len(cycle)
    extended = cycle + [cycle[0], cycle[1]]
    return count_turns(extended)


@pytest.mark.parametrize("method", ["bfs", "dfs", "spiral", "tmstc", "tmstc_star"])
def test_exact_xor_tree_turn_formula_matches_actual_cycle_turns(method: str) -> None:
    grid = np.zeros((12, 14), dtype=np.uint8)
    grid[4:8, 6:8] = 1
    analysis = analyze_coarse_grid(grid, grid == 0, start=(0, 0), alignment=(0, 0))
    comp = analysis.coarse_components[0]

    edges = build_coarse_spanning_tree(comp, root_mega=(0, 0), method=method)
    formula_turns = compute_tree_turn_cost(comp, edges)

    cycle = build_stc_cycle_from_tree(comp, edges, alignment=(0, 0), start_cell=(0, 0))
    actual_cyclic_turns = _cyclic_turns_of_simple_cycle(cycle)
    assert formula_turns == actual_cyclic_turns


def test_tmstc_achieves_global_minimum_24_turns_on_6x6_coarse_grid() -> None:
    grid = np.zeros((12, 12), dtype=np.uint8)
    analysis = analyze_coarse_grid(grid, grid == 0, start=(4, 4), alignment=(0, 0))
    comp = analysis.coarse_components[0]

    bfs_edges = build_coarse_spanning_tree(comp, root_mega=(2, 2), method="bfs")
    bfs_turns = compute_tree_turn_cost(comp, bfs_edges)

    tmstc_edges, stats = build_tmstc_spanning_tree(
        comp, orientation="auto", use_local_search=True
    )
    assert stats.optimized_tree_turns == 24
    assert compute_tree_turn_cost(comp, tmstc_edges) == 24
    assert stats.optimized_tree_turns < bfs_turns


def test_local_search_improves_suboptimal_bfs_tree() -> None:
    grid = np.zeros((10, 10), dtype=np.uint8)
    analysis = analyze_coarse_grid(grid, grid == 0, start=(4, 4), alignment=(0, 0))
    comp = analysis.coarse_components[0]

    bfs_edges = build_coarse_spanning_tree(comp, root_mega=(2, 2), method="bfs")
    before_turns = compute_tree_turn_cost(comp, bfs_edges)

    improved_edges, swaps = local_search_tree_turns(comp, bfs_edges, max_swaps=100)
    after_turns = compute_tree_turn_cost(comp, improved_edges)

    assert swaps >= 1
    assert after_turns < before_turns
    assert len(improved_edges) == len(comp) - 1
    cycle = build_stc_cycle_from_tree(comp, improved_edges, alignment=(0, 0))
    assert len(set(cycle)) == 4 * len(comp)


def test_smooth_coverage_path_prunes_redundant_uturn_but_keeps_unique_leaves() -> None:
    grid = np.zeros((4, 4), dtype=np.uint8)
    mask = grid == 0

    redundant = [(0, 0), (0, 1), (1, 1), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0), (0, 0)]
    smoothed = smooth_coverage_path(grid, mask, redundant, closed_tour=True)
    assert set(smoothed) == set(redundant)
    assert smoothed[0] == (0, 0) and smoothed[-1] == (0, 0)
    assert len(smoothed) < len(redundant)
    assert count_turns(smoothed) < count_turns(redundant)

    mandatory_leaf = [(0, 0), (0, 1), (0, 2), (0, 1), (1, 1), (1, 0), (0, 0)]
    kept = smooth_coverage_path(grid, mask, mandatory_leaf, closed_tour=True)
    assert (0, 2) in set(kept)
    assert set(kept) == set(mandatory_leaf)


def test_tmstc_star_reduces_turns_on_benchmark_maps() -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    maps = load_benchmark_maps(
        benchmarks_dir, map_names=["room_24x24", "warehouse_24x24", "open_obstacles_24x24"]
    )

    total_bfs_turns = 0
    total_dfs_turns = 0
    total_tmstc_turns = 0

    for _, raw_grid in maps.items():
        grid = seal_unreachable_pockets(raw_grid)
        starts = sample_robot_starts(grid, k=4, seed=42, min_manhattan_separation=3)
        part = voronoi_partition(grid, starts, metric="geodesic")

        rows = compare_turn_reduction(grid, part.assignment, starts, closed_tour=True)
        by_name = {r.planner_name: r for r in rows}

        assert by_name["tmstc_star"].coverage_pct == pytest.approx(100.0)
        assert by_name["tmstc_star"].remaining_conflicts == 0
        assert by_name["tmstc_star"].total_turns <= by_name["bfs_stc"].total_turns
        assert by_name["tmstc_star"].total_turns <= by_name["tmstc_greedy"].total_turns

        total_bfs_turns += by_name["bfs_stc"].total_turns
        total_dfs_turns += by_name["dfs_stc"].total_turns
        total_tmstc_turns += by_name["tmstc_star"].total_turns

        paths = tmstc_star_cover(grid, part.assignment, starts)
        m = evaluate_ccpp_solution(grid, paths, starts, is_closed_tour=True, include_mip_lb=False)
        assert m.coverage_pct == pytest.approx(100.0)
        assert m.remaining_conflicts == 0

    assert total_tmstc_turns < total_bfs_turns
    assert total_tmstc_turns < total_dfs_turns


@pytest.mark.parametrize("closed_tour", [True, False])
def test_tmstc_star_stress_corridors_dead_ends_and_strict_connectivity(
    closed_tour: bool,
) -> None:
    grid = np.ones((7, 9), dtype=np.uint8)
    grid[3, :] = 0
    for c in (0, 2, 4, 6, 8):
        grid[0:7, c] = 0
    starts = [(0, 0), (6, 8)]
    part = voronoi_partition(grid, starts, metric="geodesic")

    paths = tmstc_star_cover(
        grid,
        part.assignment,
        starts,
        use_local_search=True,
        smooth_paths=True,
        closed_tour=closed_tour,
        strict_connectivity=True,
    )
    m = evaluate_ccpp_solution(
        grid, paths, starts, is_closed_tour=closed_tour, include_mip_lb=False
    )
    assert m.coverage_pct == pytest.approx(100.0)
    assert m.remaining_conflicts == 0
    for i, p in enumerate(paths):
        assert p[0] == starts[i]
        if closed_tour:
            assert p[-1] == starts[i]
        for (r1, c1), (r2, c2) in zip(p, p[1:]):
            assert abs(r1 - r2) + abs(c1 - c2) == 1

    wall_grid = np.zeros((11, 11), dtype=np.uint8)
    wall_grid[1:11, 4] = 1
    euc = voronoi_partition(wall_grid, [(5, 3), (0, 5)], metric="euclidean")
    with pytest.raises(ValueError):
        tmstc_star_cover(
            wall_grid, euc.assignment, [(5, 3), (0, 5)], strict_connectivity=True
        )


def test_smooth_coverage_path_closes_open_walk_without_teleport() -> None:
    grid = np.zeros((4, 4), dtype=np.uint8)
    mask = grid == 0
    open_walk = [(0, 0), (0, 1), (0, 2), (1, 2)]
    closed = smooth_coverage_path(grid, mask, open_walk, closed_tour=True)
    assert closed[0] == (0, 0)
    assert closed[-1] == (0, 0)
    assert set(open_walk).issubset(set(closed))
    for (r1, c1), (r2, c2) in zip(closed, closed[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1
