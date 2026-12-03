"""
Evaluation Module.
Computes standard multi-robot CCPP metrics and statistical hypothesis tests. Owned by Member 3.
"""

from src.evaluation.metrics import (
    CCPPMetrics,
    LowerBoundResult,
    compute_lower_bounds,
    compute_mip_lower_bound,
    count_path_conflicts,
    count_turns,
    evaluate_ccpp_solution,
)
from src.evaluation.statistical_tests import (
    DistributionSummary,
    HypothesisTestResult,
    holm_bonferroni_correction,
    mann_whitney_test,
    summarize_distribution,
    wilcoxon_paired_test,
)

__all__ = [
    "CCPPMetrics",
    "LowerBoundResult",
    "compute_lower_bounds",
    "compute_mip_lower_bound",
    "count_path_conflicts",
    "count_turns",
    "evaluate_ccpp_solution",
    "DistributionSummary",
    "HypothesisTestResult",
    "holm_bonferroni_correction",
    "mann_whitney_test",
    "summarize_distribution",
    "wilcoxon_paired_test",
]

