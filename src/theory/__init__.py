"""
Theoretical analysis package for Min-Max Tree Cover complexity and approximation.

Exposes PARTITION NP-hardness reductions, tree-tour 2x bounds, coarse-to-fine STC
makespan mappings, exact MILP formulations, and Even et al. (2004) 4-approximation
solvers evaluated alongside Member 3's grid benchmarks.

Owned by Member 2.
"""

from src.theory.tree_cover_bounds import (
    ApproximationVerificationResult,
    PartitionReductionInstance,
    TreeCoverSolution,
    TreeTourResult,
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
    verify_tree_cover_solution,
)

__all__ = [
    "ApproximationVerificationResult",
    "PartitionReductionInstance",
    "TreeCoverSolution",
    "TreeTourResult",
    "WeightedGraph",
    "coarse_tree_cover_to_stc_makespan_bound",
    "double_tree_walk",
    "even_et_al_rooted_tree_cover",
    "even_et_al_unrooted_tree_cover",
    "extract_partition_from_rooted_trees",
    "extract_partition_from_unrooted_trees",
    "map_partition_to_rooted_trees",
    "map_partition_to_unrooted_trees",
    "reduce_partition_to_tree_cover",
    "solve_exact_rooted_tree_cover_milp",
    "solve_exact_unrooted_tree_cover_milp",
    "solve_partition_exact",
    "stc_tour_vs_coarse_tree_bound",
    "tree_cover_grid_paths",
    "verify_even_et_al_4_approx",
    "verify_np_hardness_reduction",
    "verify_tree_cover_solution",
]
