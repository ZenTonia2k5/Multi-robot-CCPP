"""
Unit tests for Min-Max Tree Cover NP-hardness, 2x tour bounds, and 4-approximation.

Verifies the polynomial PARTITION reduction (rooted and unrooted), double-tree
tour bounds, exact 2x2 STC coarse-to-fine mappings, and Even et al. (2004)
4-approximation guarantees against exact MILP and Member 3's metrics.

Owned by Member 2.
"""

import numpy as np
import pytest

from src.evaluation.metrics import evaluate_ccpp_solution
from src.theory.tree_cover_bounds import (
    WeightedGraph,
    coarse_tree_cover_to_stc_makespan_bound,
    double_tree_walk,
    even_et_al_rooted_tree_cover,
    even_et_al_unrooted_tree_cover,
    extract_partition_from_rooted_trees,
    extract_partition_from_unrooted_trees,
    map_partition_to_rooted_trees,
    map_partition_to_unrooted_trees,
    reduce_partition_to_tree_cover,
    solve_exact_rooted_tree_cover_milp,
    solve_exact_unrooted_tree_cover_milp,
    solve_partition_exact,
    stc_tour_vs_coarse_tree_bound,
    tree_cover_grid_paths,
    verify_even_et_al_4_approx,
    verify_np_hardness_reduction,
)


@pytest.mark.parametrize(
    "weights,expected",
    [
        ([3, 1, 1, 2, 2, 1], True),
        ([4, 5, 6, 7, 8], True),
        ([7, 7], True),
        ([3, 3, 1], False),
        ([10, 2, 2], False),
        ([6, 4, 4, 4], False),
    ],
)
def test_np_hardness_partition_reduction_iff_equivalence(
    weights: list[int],
    expected: bool,
) -> None:
    report = verify_np_hardness_reduction(weights)
    assert report["partition_feasible"] is expected
    assert report["rooted_meets_threshold"] is expected
    assert report["unrooted_meets_threshold"] is expected
    assert report["extracted_partition_valid"] is expected
    assert report["iff_verified"] is True

    if expected:
        inst = reduce_partition_to_tree_cover(weights)
        ok, g0, _ = solve_partition_exact(weights)
        assert ok is True
        fwd = map_partition_to_rooted_trees(inst, g0)
        assert fwd.is_valid_cover is True
        assert fwd.max_tree_weight == pytest.approx(inst.rooted_threshold)
        rev_ok, rg0, rg1 = extract_partition_from_rooted_trees(inst, fwd)
        assert rev_ok is True
        assert sum(weights[i] for i in rg0) == sum(weights[i] for i in rg1)

        fwd_u = map_partition_to_unrooted_trees(inst, g0)
        assert fwd_u.is_valid_cover is True
        assert fwd_u.max_tree_weight == pytest.approx(inst.unrooted_threshold)
        rev_u_ok, ug0, ug1 = extract_partition_from_unrooted_trees(inst, fwd_u)
        assert rev_u_ok is True
        assert sum(weights[i] for i in ug0) == sum(weights[i] for i in ug1)


def test_partition_reduction_rejects_invalid_weights() -> None:
    with pytest.raises(ValueError):
        solve_partition_exact([0, 4])
    with pytest.raises(ValueError):
        solve_partition_exact([-2, 6])
    with pytest.raises(ValueError):
        reduce_partition_to_tree_cover([])


def test_double_tree_walk_exact_2x_bound_and_deepest_leaf_saving() -> None:
    single = double_tree_walk(1, [], root=0)
    assert single.closed_walk_cost == pytest.approx(0.0)
    assert single.open_walk_cost == pytest.approx(0.0)
    assert single.satisfies_2x_bound is True

    tree_edges = [
        (0, 1, 2.5),
        (1, 2, 3.0),
        (1, 3, 1.5),
        (0, 4, 4.0),
        (4, 5, 5.5),
    ]
    total_w = sum(e[2] for e in tree_edges)

    full_graph = WeightedGraph(
        num_vertices=6,
        edges=tree_edges + [(2, 3, 1.0), (3, 5, 2.0)],
    )
    metric = full_graph.all_pairs_shortest_paths()

    res = double_tree_walk(6, tree_edges, root=0, metric_dist=metric)
    assert res.tree_weight == pytest.approx(total_w)
    assert res.max_root_leaf_distance == pytest.approx(9.5)
    assert res.closed_walk_cost == pytest.approx(2.0 * total_w)
    assert res.open_walk_cost == pytest.approx(2.0 * total_w - 9.5)
    assert res.shortcut_metric_cost < 2.0 * total_w
    assert res.satisfies_2x_bound is True
    assert set(res.closed_euler_walk) == set(range(6))
    assert set(res.open_deepest_leaf_walk) == set(range(6))

    for m in (1, 2, 9):
        stc_info = stc_tour_vs_coarse_tree_bound(m)
        assert stc_info["coarse_tree_weight"] == m - 1
        assert stc_info["center_to_center_tree_weight"] == 2 * (m - 1)
        assert stc_info["inter_megacell_steps"] == 2 * (m - 1)
        assert stc_info["intra_megacell_steps"] == 2 * m + 2
        assert (
            stc_info["inter_megacell_steps"] + stc_info["intra_megacell_steps"]
            == stc_info["stc_closed_tour_length"]
            == 4 * m
        )
        assert stc_info["stc_open_walk_length"] == 4 * m - 1
        assert stc_info["ratio_to_subdivided_tree"] == pytest.approx(2.0)

    mk = coarse_tree_cover_to_stc_makespan_bound(5, 20)
    assert mk["opt_stc_closed_makespan"] == 24
    assert mk["approx_stc_closed_makespan"] == 84
    assert mk["within_4x_stc_makespan"] is True
    assert mk["stc_makespan_ratio"] < 4.0

    with pytest.raises(ValueError):
        double_tree_walk(4, [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)], root=0)


def test_even_et_al_unrooted_4_approx_against_exact_milp() -> None:
    grid = np.zeros((3, 4), dtype=np.uint8)
    grid[1, 1] = 1
    g_grid, _, _ = WeightedGraph.from_grid(grid)

    for k in (2, 3, 4):
        ver = verify_even_et_al_4_approx(g_grid, k=k, roots=None)
        assert ver.within_4x_bound is True
        assert 1.0 - 1e-6 <= ver.empirical_ratio <= 4.0 + 1e-6
        assert ver.tour_within_2x_tree_bound is True

    weighted = WeightedGraph(
        num_vertices=8,
        edges=[
            (0, 1, 3.0),
            (1, 2, 2.0),
            (2, 3, 7.0),
            (3, 4, 2.0),
            (4, 5, 3.0),
            (2, 6, 4.0),
            (3, 7, 5.0),
            (6, 7, 1.5),
        ],
    )
    ver_w = verify_even_et_al_4_approx(weighted, k=3, roots=None)
    assert ver_w.within_4x_bound is True
    assert ver_w.empirical_ratio <= 4.0 + 1e-6


def test_even_et_al_rooted_4_approx_against_exact_milp() -> None:
    grid = np.zeros((4, 4), dtype=np.uint8)
    grid[1, 2] = 1
    g_grid, _, cell_to_idx = WeightedGraph.from_grid(grid)

    root_sets = [
        [cell_to_idx[(0, 0)], cell_to_idx[(3, 3)]],
        [cell_to_idx[(0, 0)], cell_to_idx[(0, 1)], cell_to_idx[(0, 2)]],
        [
            cell_to_idx[(0, 0)],
            cell_to_idx[(0, 3)],
            cell_to_idx[(3, 0)],
            cell_to_idx[(3, 3)],
        ],
    ]
    for roots in root_sets:
        ver = verify_even_et_al_4_approx(g_grid, k=len(roots), roots=roots)
        assert ver.within_4x_bound is True
        assert 1.0 - 1e-6 <= ver.empirical_ratio <= 4.0 + 1e-6
        assert ver.tour_within_2x_tree_bound is True
        assert ver.closed_tour_makespan <= 8.0 * ver.opt_max_tree_weight + 1e-6


def test_tree_cover_trivial_and_error_paths_and_grid_coverage() -> None:
    g2 = WeightedGraph(num_vertices=2, edges=[(0, 1, 5.0)])
    r_triv = even_et_al_rooted_tree_cover(g2, [0, 1])
    assert r_triv.max_tree_weight == pytest.approx(0.0)
    assert r_triv.is_valid_cover is True

    u_triv = even_et_al_unrooted_tree_cover(g2, k=2)
    assert u_triv.max_tree_weight == pytest.approx(0.0)
    assert u_triv.is_valid_cover is True

    opt_r = solve_exact_rooted_tree_cover_milp(g2, [0, 1])
    opt_u = solve_exact_unrooted_tree_cover_milp(g2, k=2)
    assert opt_r.max_tree_weight == pytest.approx(0.0)
    assert opt_u.max_tree_weight == pytest.approx(0.0)

    with pytest.raises(ValueError):
        WeightedGraph(num_vertices=2, edges=[(0, 1, -1.0)])
    with pytest.raises(ValueError):
        even_et_al_rooted_tree_cover(g2, [0, 0])
    with pytest.raises(ValueError):
        even_et_al_unrooted_tree_cover(g2, k=0)

    grid = np.zeros((6, 6), dtype=np.uint8)
    grid[2:4, 2:4] = 1
    starts = [(0, 0), (0, 5), (5, 5)]
    paths, cover = tree_cover_grid_paths(grid, starts, closed_tour=True)
    assert cover.is_valid_cover is True
    metrics = evaluate_ccpp_solution(grid, paths, starts, is_closed_tour=True)
    assert metrics.coverage_pct == pytest.approx(100.0)
    for i, p in enumerate(paths):
        assert p[0] == starts[i] and p[-1] == starts[i]
        for (r1, c1), (r2, c2) in zip(p, p[1:]):
            assert abs(r1 - r2) + abs(c1 - c2) == 1
