"""
Comprehensive unit and edge-case stress tests for Spanning Tree Coverage (STC).

Validates 2x2 Hamiltonian circumnavigation, partial-cell recovery, 4-neighbor input
partition connectivity checks, narrow corridors, odd shapes, dead-end alcoves, and
end-to-end compatibility with Member 3's evaluation pipeline and metrics.

Owned by Member 2.
"""

from pathlib import Path

import numpy as np
import pytest

from src.coverage.stc import (
    STC,
    analyze_coarse_grid,
    assert_partition_4_connected,
    check_partition_4_connectivity,
    run_stc_planner,
    stc_cover,
    stc_single_region,
)
from src.coverage.turn_reduction import tmstc_star_cover
from src.evaluation.metrics import evaluate_ccpp_solution
from src.evaluation.pipeline import plan_coverage_paths, run_ccpp_pipeline
from src.partitioning.baseline_voronoi import kmeans_partition, voronoi_partition
from src.partitioning.darp import DARP
from src.utils.map_loader import (
    load_benchmark_maps,
    sample_robot_starts,
    seal_unreachable_pockets,
)


def _assert_valid_walk(
    grid: np.ndarray,
    path: list[tuple[int, int]],
    start: tuple[int, int],
    closed: bool = True,
) -> None:
    assert len(path) >= 1
    assert path[0] == start
    if closed:
        assert path[-1] == start
    for r, c in path:
        assert 0 <= r < grid.shape[0]
        assert 0 <= c < grid.shape[1]
        assert grid[r, c] == 0
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1


@pytest.mark.parametrize("tree_method", ["dfs", "bfs", "spiral", "tmstc", "tmstc_star"])
def test_pure_2x2_aligned_stc_has_zero_overlap_and_exact_4m_length(
    tree_method: str,
) -> None:
    grid = np.zeros((8, 10), dtype=np.uint8)
    grid[2:4, 4:6] = 1
    mask = grid == 0
    start = (0, 0)

    closed_path = stc_single_region(
        grid,
        mask,
        start,
        tree_method=tree_method,
        full_coverage=False,
        closed_tour=True,
        alignment=(0, 0),
    )
    _assert_valid_walk(grid, closed_path, start, closed=True)

    free_count = int(np.count_nonzero(mask))
    assert len(closed_path) - 1 == free_count
    assert len(set(closed_path[:-1])) == free_count

    metrics = evaluate_ccpp_solution(grid, [closed_path], [start], is_closed_tour=True)
    assert metrics.coverage_pct == pytest.approx(100.0)
    assert metrics.overlap_pct == pytest.approx(100.0 / free_count)

    open_path = stc_single_region(
        grid,
        mask,
        start,
        tree_method=tree_method,
        full_coverage=False,
        closed_tour=False,
        alignment=(0, 0),
    )
    _assert_valid_walk(grid, open_path, start, closed=False)
    assert len(open_path) == free_count
    assert len(set(open_path)) == free_count
    open_metrics = evaluate_ccpp_solution(grid, [open_path], [start], is_closed_tour=False)
    assert open_metrics.coverage_pct == pytest.approx(100.0)
    assert open_metrics.overlap_pct == pytest.approx(0.0)


def test_partially_occupied_coarse_cells_identified_and_recovered() -> None:
    grid = np.zeros((6, 6), dtype=np.uint8)
    grid[0, 5] = 1
    grid[5, 0] = 1
    mask = grid == 0
    start = (0, 0)

    analysis = analyze_coarse_grid(grid, mask, start=start, alignment=(0, 0))
    assert len(analysis.complete_megacells) == 7
    assert len(analysis.partial_megacells) == 2
    assert set(analysis.missed_partial_cells) == {
        (0, 4),
        (1, 4),
        (1, 5),
        (4, 0),
        (4, 1),
        (5, 1),
    }

    coarse_only = stc_single_region(
        grid,
        mask,
        start,
        full_coverage=False,
        closed_tour=False,
        alignment=(0, 0),
    )
    assert set(coarse_only) == set(analysis.complete_fine_cells)
    assert set(coarse_only).isdisjoint(set(analysis.missed_partial_cells))

    full_path = stc_single_region(
        grid,
        mask,
        start,
        full_coverage=True,
        closed_tour=True,
        alignment=(0, 0),
    )
    _assert_valid_walk(grid, full_path, start, closed=True)
    assert set(full_path) == set(analysis.complete_fine_cells) | set(
        analysis.missed_partial_cells
    )


def test_odd_width_rectangle_domino_splicing_achieves_hamiltonian_cycle() -> None:
    grid = np.zeros((4, 5), dtype=np.uint8)
    mask = grid == 0
    start_in_fringe = (0, 4)

    tour = stc_single_region(
        grid, mask, start_in_fringe, full_coverage=True, closed_tour=True
    )
    _assert_valid_walk(grid, tour, start_in_fringe, closed=True)
    assert len(tour) - 1 == 20
    assert len(set(tour[:-1])) == 20


def test_single_cell_and_thin_corridor_and_deep_serpentine() -> None:
    g1 = np.zeros((1, 1), dtype=np.uint8)
    p1 = stc_single_region(g1, g1 == 0, (0, 0), closed_tour=True)
    assert p1 == [(0, 0)]

    corridor = np.zeros((1, 9), dtype=np.uint8)
    pc = stc_single_region(corridor, corridor == 0, (0, 4), closed_tour=True)
    _assert_valid_walk(corridor, pc, (0, 4), closed=True)
    assert len(set(pc)) == 9

    serp = np.ones((33, 33), dtype=np.uint8)
    for r in range(0, 33, 2):
        serp[r, :] = 0
        if r + 1 < 33:
            if (r // 2) % 2 == 0:
                serp[r + 1, 32] = 0
            else:
                serp[r + 1, 0] = 0
    ps = stc_single_region(serp, serp == 0, (0, 0), closed_tour=True)
    _assert_valid_walk(serp, ps, (0, 0), closed=True)
    assert len(set(ps)) == int(np.count_nonzero(serp == 0))


def test_two_rooms_connected_by_one_cell_doorway() -> None:
    grid = np.zeros((6, 9), dtype=np.uint8)
    grid[:, 4] = 1
    grid[2, 4] = 0
    start = (0, 0)

    tour = stc_single_region(grid, grid == 0, start, closed_tour=True)
    _assert_valid_walk(grid, tour, start, closed=True)
    assert len(set(tour)) == int(np.count_nonzero(grid == 0))


def test_disconnected_partition_and_unassigned_start_safety() -> None:
    grid = np.zeros((11, 11), dtype=np.uint8)
    grid[1:11, 4] = 1
    starts = [(5, 3), (0, 5)]
    euc = voronoi_partition(grid, starts, metric="euclidean")
    paths = stc_cover(grid, euc.assignment, starts)
    for idx, p in enumerate(paths):
        _assert_valid_walk(grid, p, starts[idx], closed=True)

    km = kmeans_partition(grid, starts)
    km_paths = STC(tree_method="tmstc_star")(grid, km.assignment, starts)
    assert len(km_paths) == 2

    empty_mask = np.zeros((4, 4), dtype=bool)
    assert stc_single_region(np.zeros((4, 4), dtype=np.uint8), empty_mask, (1, 1)) == [
        (1, 1)
    ]
    assert stc_cover(np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 4), dtype=int), []) == []


def test_stc_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        stc_cover(np.zeros(4, dtype=np.uint8), np.zeros(4, dtype=int), [(0, 0)])
    with pytest.raises(ValueError):
        stc_cover(
            np.zeros((4, 4), dtype=np.uint8),
            np.zeros((3, 4), dtype=int),
            [(0, 0)],
        )
    with pytest.raises(ValueError):
        stc_single_region(
            np.zeros((4, 4), dtype=np.uint8),
            np.ones((4, 4), dtype=bool),
            (5, 0),
        )
    with pytest.raises(ValueError):
        stc_single_region(
            np.zeros((4, 4), dtype=np.uint8),
            np.ones((4, 4), dtype=bool),
            (0, 0),
            tree_method="nonexistent_method",
        )


@pytest.mark.parametrize("k", [2, 4, 6, 8])
def test_all_benchmark_maps_full_coverage_zero_conflicts(k: int) -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    maps = load_benchmark_maps(benchmarks_dir)
    for _, raw_grid in maps.items():
        grid = seal_unreachable_pockets(raw_grid)
        starts = sample_robot_starts(grid, k=k, seed=100 + k, min_manhattan_separation=2)
        part = voronoi_partition(grid, starts, metric="geodesic")
        plan_res = run_stc_planner(grid, part.assignment, starts, tree_method="dfs")
        metrics = evaluate_ccpp_solution(
            grid,
            plan_res.paths,
            starts,
            assignment=part.assignment,
            runtime_sec=plan_res.runtime_sec,
            is_closed_tour=True,
            include_mip_lb=False,
        )
        assert metrics.coverage_pct == pytest.approx(100.0)
        assert metrics.remaining_conflicts == 0
        for i, p in enumerate(plan_res.paths):
            _assert_valid_walk(grid, p, starts[i], closed=True)


def test_partition_4_connectivity_verification_and_strict_mode() -> None:
    grid = np.zeros((11, 11), dtype=np.uint8)
    grid[1:11, 4] = 1
    starts = [(5, 3), (0, 5)]

    geo = voronoi_partition(grid, starts, metric="geodesic")
    rep_geo = check_partition_4_connectivity(grid, geo.assignment, starts)
    assert rep_geo.is_connected is True
    assert rep_geo.all_starts_owned is True
    assert rep_geo.disconnected_robots == []
    assert_partition_4_connected(grid, geo.assignment, starts)
    strict_res = run_stc_planner(
        grid, geo.assignment, starts, strict_connectivity=True
    )
    assert strict_res.partition_connectivity is not None
    assert strict_res.partition_connectivity.is_connected is True

    euc = voronoi_partition(grid, starts, metric="euclidean")
    rep_euc = check_partition_4_connectivity(grid, euc.assignment, starts)
    assert rep_euc.is_connected is False
    assert len(rep_euc.disconnected_robots) >= 1
    with pytest.raises(ValueError):
        assert_partition_4_connected(grid, euc.assignment, starts)
    with pytest.raises(ValueError):
        stc_cover(grid, euc.assignment, starts, strict_connectivity=True)

    synth_grid = np.zeros((5, 5), dtype=np.uint8)
    synth_assign = np.zeros((5, 5), dtype=np.int32)
    synth_assign[:, 2] = 1
    synth_starts = [(0, 0), (0, 2)]
    rep_synth = check_partition_4_connectivity(synth_grid, synth_assign, synth_starts)
    assert rep_synth.is_connected is False
    assert 0 in rep_synth.disconnected_robots
    assert 0 in rep_synth.unreachable_cells_by_robot

    bad_owner = geo.assignment.copy()
    bad_owner[starts[0][0], starts[0][1]] = 1
    rep_owner = check_partition_4_connectivity(grid, bad_owner, starts)
    assert rep_owner.is_connected is False
    assert rep_owner.all_starts_owned is False


@pytest.mark.parametrize("tree_method", ["bfs", "dfs", "spiral", "tmstc", "tmstc_star"])
@pytest.mark.parametrize("closed_tour", [True, False])
def test_stc_stress_narrow_corridors_odd_shapes_and_dead_ends(
    tree_method: str,
    closed_tour: bool,
) -> None:
    plus_pentomino = np.ones((5, 5), dtype=np.uint8)
    for cell in ((2, 2), (1, 2), (3, 2), (2, 1), (2, 3)):
        plus_pentomino[cell] = 0

    hollow_ring = np.zeros((3, 3), dtype=np.uint8)
    hollow_ring[1, 1] = 1

    comb_corridor = np.ones((7, 9), dtype=np.uint8)
    comb_corridor[3, :] = 0
    for c in (0, 2, 4, 6, 8):
        comb_corridor[0:4, c] = 0
        comb_corridor[3:7, c] = 0

    spiked_room = np.ones((6, 6), dtype=np.uint8)
    spiked_room[2:4, 2:4] = 0
    for spike in ((1, 2), (0, 2), (4, 3), (5, 3), (2, 1), (2, 0), (3, 4), (3, 5)):
        spiked_room[spike] = 0

    cases = [
        (plus_pentomino, (2, 2)),
        (hollow_ring, (0, 0)),
        (comb_corridor, (3, 0)),
        (spiked_room, (0, 2)),
    ]
    for g, st in cases:
        path = stc_single_region(
            g,
            g == 0,
            st,
            tree_method=tree_method,
            full_coverage=True,
            closed_tour=closed_tour,
        )
        _assert_valid_walk(g, path, st, closed=closed_tour)
        expected_free = int(np.count_nonzero(g == 0))
        assert len(set(path)) == expected_free


def test_stc_pipeline_compatibility_on_edge_case_maps() -> None:
    comb = np.ones((7, 11), dtype=np.uint8)
    comb[3, :] = 0
    for c in (0, 2, 4, 6, 8, 10):
        comb[0:7, c] = 0
    starts_comb = [(0, 0), (6, 10)]

    res_geo = run_ccpp_pipeline(
        comb, starts_comb, partitioner="voronoi_geodesic", planner="auto", include_mip_lb=False
    )
    assert res_geo.planner_used == "stc"
    assert res_geo.partition.is_connected is True
    assert res_geo.metrics.coverage_pct == pytest.approx(100.0)
    assert res_geo.metrics.remaining_conflicts == 0
    for i, p in enumerate(res_geo.paths):
        _assert_valid_walk(comb, p, starts_comb[i], closed=True)

    odd_room = np.zeros((5, 7), dtype=np.uint8)
    odd_room[1:4, 3] = 1
    starts_odd = [(0, 0), (4, 6)]
    part_km = kmeans_partition(odd_room, starts_odd)
    paths_km, planner_used, used_closed = plan_coverage_paths(
        odd_room, part_km.assignment, starts_odd, planner="stc", closed_tour=True
    )
    assert planner_used == "stc"
    assert used_closed is True
    for i, p in enumerate(paths_km):
        _assert_valid_walk(odd_room, p, starts_odd[i], closed=True)


def test_stc_and_tmstc_star_on_member1_darp_all_benchmark_maps() -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    maps = load_benchmark_maps(benchmarks_dir)
    assert len(maps) >= 3

    total_bfs_turns = 0
    total_tm_turns = 0
    for _, raw_grid in maps.items():
        grid = seal_unreachable_pockets(raw_grid)
        starts = sample_robot_starts(grid, k=4, seed=42, min_manhattan_separation=2)
        assignment = DARP(obstacle_value=1, seed=42, balance_time_limit=5.0).partition(
            grid, starts
        )
        conn = check_partition_4_connectivity(grid, assignment, starts)
        assert conn.is_connected is True
        assert conn.all_starts_owned is True

        bfs_paths = stc_cover(
            grid, assignment, starts, tree_method="bfs", closed_tour=True, strict_connectivity=True
        )
        bfs_metrics = evaluate_ccpp_solution(
            grid, bfs_paths, starts, assignment=assignment, is_closed_tour=True, include_mip_lb=False
        )
        assert bfs_metrics.coverage_pct == pytest.approx(100.0)
        assert bfs_metrics.remaining_conflicts == 0
        total_bfs_turns += bfs_metrics.total_turns

        for method in ("dfs", "spiral"):
            paths = stc_cover(
                grid,
                assignment,
                starts,
                tree_method=method,
                closed_tour=True,
                strict_connectivity=True,
            )
            metrics = evaluate_ccpp_solution(
                grid, paths, starts, assignment=assignment, is_closed_tour=True, include_mip_lb=False
            )
            assert metrics.coverage_pct == pytest.approx(100.0)
            assert metrics.remaining_conflicts == 0
            for i, p in enumerate(paths):
                _assert_valid_walk(grid, p, starts[i], closed=True)

        tm_paths = tmstc_star_cover(
            grid,
            assignment,
            starts,
            use_local_search=True,
            smooth_paths=True,
            closed_tour=True,
            strict_connectivity=True,
        )
        tm_metrics = evaluate_ccpp_solution(
            grid, tm_paths, starts, assignment=assignment, is_closed_tour=True, include_mip_lb=False
        )
        assert tm_metrics.coverage_pct == pytest.approx(100.0)
        assert tm_metrics.remaining_conflicts == 0
        total_tm_turns += tm_metrics.total_turns
        for i, p in enumerate(tm_paths):
            _assert_valid_walk(grid, p, starts[i], closed=True)
    assert total_tm_turns <= total_bfs_turns


def test_stc_and_tmstc_star_on_member3_disconnected_baselines() -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    maps = load_benchmark_maps(benchmarks_dir, map_names=["maze_24x24"])
    grid = seal_unreachable_pockets(maps["maze_24x24"])
    starts = sample_robot_starts(grid, k=4, seed=42, min_manhattan_separation=2)

    parts = [
        voronoi_partition(grid, starts, metric="euclidean"),
        kmeans_partition(grid, starts),
    ]
    for part in parts:
        conn = check_partition_4_connectivity(grid, part.assignment, starts)
        stc_paths = stc_cover(
            grid,
            part.assignment,
            starts,
            tree_method="dfs",
            closed_tour=True,
            strict_connectivity=False,
        )
        tm_paths = tmstc_star_cover(
            grid,
            part.assignment,
            starts,
            use_local_search=True,
            smooth_paths=True,
            closed_tour=True,
            strict_connectivity=False,
        )
        for paths in (stc_paths, tm_paths):
            metrics = evaluate_ccpp_solution(
                grid, paths, starts, assignment=part.assignment, is_closed_tour=True, include_mip_lb=False
            )
            assert metrics.remaining_conflicts == 0
            for i, p in enumerate(paths):
                _assert_valid_walk(grid, p, starts[i], closed=True)
        if not conn.is_connected:
            with pytest.raises(ValueError, match="4-neighbor connectivity"):
                stc_cover(
                    grid,
                    part.assignment,
                    starts,
                    tree_method="dfs",
                    closed_tour=True,
                    strict_connectivity=True,
                )


@pytest.mark.parametrize("k", [2, 8])
@pytest.mark.parametrize("closed_tour", [True, False])
def test_darp_integration_boundary_k_and_tour_modes(
    k: int,
    closed_tour: bool,
) -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    maps = load_benchmark_maps(benchmarks_dir)
    assert len(maps) >= 3

    for _, raw_grid in maps.items():
        grid = seal_unreachable_pockets(raw_grid)
        starts = sample_robot_starts(grid, k=k, seed=42 + k, min_manhattan_separation=2)
        assignment = DARP(
            obstacle_value=1,
            seed=42 + k,
            balance_time_limit=5.0,
        ).partition(grid, starts)

        conn = check_partition_4_connectivity(grid, assignment, starts)
        assert conn.is_connected is True
        assert conn.all_starts_owned is True

        stc_paths = stc_cover(
            grid,
            assignment,
            starts,
            tree_method="dfs",
            closed_tour=closed_tour,
            strict_connectivity=True,
        )
        tm_paths = tmstc_star_cover(
            grid,
            assignment,
            starts,
            use_local_search=True,
            smooth_paths=True,
            closed_tour=closed_tour,
            strict_connectivity=True,
        )

        for paths in (stc_paths, tm_paths):
            metrics = evaluate_ccpp_solution(
                grid,
                paths,
                starts,
                assignment=assignment,
                is_closed_tour=closed_tour,
                include_mip_lb=False,
            )
            assert metrics.coverage_pct == pytest.approx(100.0)
            assert metrics.remaining_conflicts == 0
            for i, p in enumerate(paths):
                _assert_valid_walk(grid, p, starts[i], closed=closed_tour)
