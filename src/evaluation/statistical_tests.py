"""
Non-parametric statistical tests and summary statistics for Multi-Robot CCPP evaluation.

Implements (per Section 3.3 of the project specification):
- Descriptive statistics: median, IQR (Q25, Q75), mean, std, 95% confidence interval
- Wilcoxon signed-rank test (paired comparison across identical seeds/instances)
- Mann-Whitney U test (unpaired comparison)
- Rank-biserial correlation & Vargha-Delaney A12 effect sizes
- Holm-Bonferroni multiple-comparison p-value adjustment
- Markdown and LaTeX summary table formatters

Owned by Member 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from scipy import stats


@dataclass
class DistributionSummary:
    """Robust and parametric summary statistics for a metric sample."""

    n: int
    mean: float
    std: float
    ci95_low: float
    ci95_high: float
    ci95_half_width: float
    median: float
    q25: float
    q75: float
    iqr: float
    min_val: float
    max_val: float


@dataclass
class HypothesisTestResult:
    """Result of a non-parametric pairwise comparison (Method A vs Method B)."""

    test_name: str
    method_a: str
    method_b: str
    metric: str
    alternative: str
    n_a: int
    n_b: int
    statistic: float
    p_value: float
    p_value_adjusted: float | None
    significant_005: bool
    median_a: float
    median_b: float
    mean_a: float
    mean_b: float
    effect_size_r: float
    vargha_delaney_a12: float


def summarize_distribution(values: Sequence[float]) -> DistributionSummary:
    """Compute median, IQR, mean, std, and t-based 95% CI for `values`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot summarize an empty or non-finite sample")

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        half = t_crit * std / float(np.sqrt(n))
    else:
        half = 0.0

    q25, median, q75 = [float(x) for x in np.percentile(arr, [25.0, 50.0, 75.0])]
    return DistributionSummary(
        n=n,
        mean=mean,
        std=std,
        ci95_low=mean - half,
        ci95_high=mean + half,
        ci95_half_width=half,
        median=median,
        q25=q25,
        q75=q75,
        iqr=q75 - q25,
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
    )


def vargha_delaney_a12(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """
    Compute Vargha-Delaney A12 stochastic dominance probability P(A > B) + 0.5 P(A == B).
    """
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("Samples must be non-empty")
    diff = a[:, None] - b[None, :]
    greater = float(np.count_nonzero(diff > 0))
    ties = float(np.count_nonzero(diff == 0))
    return (greater + 0.5 * ties) / float(a.size * b.size)


def wilcoxon_paired_test(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    method_a: str = "Method A",
    method_b: str = "Method B",
    metric: str = "makespan",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    alpha: float = 0.05,
) -> HypothesisTestResult:
    """
    Run a paired Wilcoxon signed-rank test on `sample_a` vs `sample_b`.

    Handles all-zero paired differences gracefully (returns `p_value = 1.0`).
    """
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Paired samples must be 1D arrays of equal length")
    if a.size == 0:
        raise ValueError("Samples must be non-empty")

    diff = a - b
    non_zero = diff[diff != 0]
    if non_zero.size == 0:
        stat = 0.0
        p_val = 1.0
        r_eff = 0.0
    else:
        res = stats.wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
        stat = float(res.statistic)
        p_val = float(res.pvalue)
        # Rank-biserial correlation from signed ranks
        n_nz = int(non_zero.size)
        total_rank_sum = n_nz * (n_nz + 1) / 2.0
        ranks = stats.rankdata(np.abs(non_zero))
        w_pos = float(np.sum(ranks[non_zero > 0]))
        w_neg = float(np.sum(ranks[non_zero < 0]))
        r_eff = (w_pos - w_neg) / total_rank_sum if total_rank_sum > 0 else 0.0

    return HypothesisTestResult(
        test_name="Wilcoxon signed-rank",
        method_a=method_a,
        method_b=method_b,
        metric=metric,
        alternative=alternative,
        n_a=int(a.size),
        n_b=int(b.size),
        statistic=stat,
        p_value=p_val,
        p_value_adjusted=None,
        significant_005=p_val < alpha,
        median_a=float(np.median(a)),
        median_b=float(np.median(b)),
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        effect_size_r=float(r_eff),
        vargha_delaney_a12=vargha_delaney_a12(a, b),
    )


def mann_whitney_test(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    method_a: str = "Method A",
    method_b: str = "Method B",
    metric: str = "makespan",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    alpha: float = 0.05,
) -> HypothesisTestResult:
    """Run an unpaired Mann-Whitney U test on `sample_a` vs `sample_b`."""
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("Samples must be non-empty")

    if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
        u_stat = float(a.size * b.size) / 2.0
        p_val = 1.0
    else:
        res = stats.mannwhitneyu(a, b, alternative=alternative)
        u_stat = float(res.statistic)
        p_val = float(res.pvalue)

    n1n2 = float(a.size * b.size)
    r_eff = (2.0 * u_stat / n1n2) - 1.0 if n1n2 > 0 else 0.0

    return HypothesisTestResult(
        test_name="Mann-Whitney U",
        method_a=method_a,
        method_b=method_b,
        metric=metric,
        alternative=alternative,
        n_a=int(a.size),
        n_b=int(b.size),
        statistic=u_stat,
        p_value=p_val,
        p_value_adjusted=None,
        significant_005=p_val < alpha,
        median_a=float(np.median(a)),
        median_b=float(np.median(b)),
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        effect_size_r=float(r_eff),
        vargha_delaney_a12=vargha_delaney_a12(a, b),
    )


def holm_bonferroni_correction(
    results: list[HypothesisTestResult], alpha: float = 0.05
) -> list[HypothesisTestResult]:
    """Apply Holm-Bonferroni step-down adjustment in place and return `results`."""
    m = len(results)
    if m == 0:
        return results
    order = sorted(range(m), key=lambda idx: results[idx].p_value)
    prev_adj = 0.0
    for rank, orig_idx in enumerate(order):
        adj = min(1.0, (m - rank) * results[orig_idx].p_value)
        adj = max(prev_adj, adj)
        prev_adj = adj
        results[orig_idx].p_value_adjusted = float(adj)
        results[orig_idx].significant_005 = adj < alpha
    return results


def format_wilcoxon_markdown(results: Sequence[HypothesisTestResult]) -> str:
    """Format pairwise test results as a GitHub-flavored Markdown table."""
    lines = [
        "| Metric | Comparison | Test | Median A | Median B | Statistic | p-value | Adj. p | Sig (0.05) | A12 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for r in results:
        adj_str = f"{r.p_value_adjusted:.4g}" if r.p_value_adjusted is not None else "-"
        sig_str = "Yes" if r.significant_005 else "No"
        lines.append(
            f"| {r.metric} | {r.method_a} vs {r.method_b} | {r.test_name} | "
            f"{r.median_a:.2f} | {r.median_b:.2f} | {r.statistic:.2f} | "
            f"{r.p_value:.4g} | {adj_str} | {sig_str} | {r.vargha_delaney_a12:.3f} |"
        )
    return "\n".join(lines)


def format_wilcoxon_latex(results: Sequence[HypothesisTestResult]) -> str:
    """Format pairwise test results as a publication-ready LaTeX tabular block."""
    rows = [
        r"\begin{tabular}{llrrrrrcr}",
        r"\hline",
        r"Metric & Comparison & Med. A & Med. B & Stat. & $p$-value & Adj. $p$ & Sig. & $\hat{A}_{12}$ \\",
        r"\hline",
    ]
    for r in results:
        adj_str = f"{r.p_value_adjusted:.3e}" if r.p_value_adjusted is not None else "--"
        sig_str = r"\checkmark" if r.significant_005 else "--"
        comp = f"{r.method_a} vs. {r.method_b}".replace("_", r"\_")
        metric_tex = r.metric.replace("_", r"\_")
        rows.append(
            f"{metric_tex} & {comp} & {r.median_a:.2f} & {r.median_b:.2f} & "
            f"{r.statistic:.1f} & {r.p_value:.3e} & {adj_str} & {sig_str} & "
            f"{r.vargha_delaney_a12:.3f} \\\\"
        )
    rows.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(rows)
