"""
Coverage path planning package exposing STC and TMSTC* planners.

Provides public entry points for Spanning Tree Coverage, 4-neighbor partition
connectivity verification, and turn-minimizing trajectory generation integrated
with Member 1/3 partitioning and Member 3's evaluation pipeline.

Owned by Member 2.
"""

from src.coverage.stc import (
    STC,
    CoarseGridAnalysis,
    PartitionConnectivityReport,
    STCPlanResult,
    analyze_coarse_grid,
    assert_partition_4_connected,
    build_coarse_spanning_tree,
    build_stc_cycle_from_tree,
    check_partition_4_connectivity,
    fine_to_megacell,
    generate_stc_paths,
    megacell_subcells,
    plan_coverage,
    plan_stc,
    run_stc_planner,
    select_best_alignment,
    stc_cover,
    stc_single_region,
)
from src.coverage.turn_reduction import (
    NODE_TURNS_LUT,
    TurnComparisonRow,
    TurnReductionStats,
    build_greedy_turn_kruskal,
    build_tmstc_spanning_tree,
    compare_turn_reduction,
    compute_tree_turn_cost,
    local_search_tree_turns,
    smooth_coverage_path,
    tmstc_star_cover,
)

__all__ = [
    "STC",
    "CoarseGridAnalysis",
    "PartitionConnectivityReport",
    "STCPlanResult",
    "analyze_coarse_grid",
    "assert_partition_4_connected",
    "build_coarse_spanning_tree",
    "build_stc_cycle_from_tree",
    "check_partition_4_connectivity",
    "fine_to_megacell",
    "generate_stc_paths",
    "megacell_subcells",
    "plan_coverage",
    "plan_stc",
    "run_stc_planner",
    "select_best_alignment",
    "stc_cover",
    "stc_single_region",
    "NODE_TURNS_LUT",
    "TurnComparisonRow",
    "TurnReductionStats",
    "build_greedy_turn_kruskal",
    "build_tmstc_spanning_tree",
    "compare_turn_reduction",
    "compute_tree_turn_cost",
    "local_search_tree_turns",
    "smooth_coverage_path",
    "tmstc_star_cover",
]
