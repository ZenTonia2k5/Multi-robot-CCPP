"""Unit tests for non-parametric statistical tests and table formatters."""

import pytest

from src.evaluation.statistical_tests import (
    format_wilcoxon_latex,
    format_wilcoxon_markdown,
    holm_bonferroni_correction,
    mann_whitney_test,
    summarize_distribution,
    vargha_delaney_a12,
    wilcoxon_paired_test,
)


def test_summarize_distribution() -> None:
    vals = [10, 12, 14, 16, 18, 20]
    s = summarize_distribution(vals)
    assert s.n == 6
    assert s.mean == pytest.approx(15.0)
    assert s.median == pytest.approx(15.0)
    assert s.ci95_low < s.mean < s.ci95_high
    assert s.iqr > 0


def test_wilcoxon_significant_and_identical_cases() -> None:
    a = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    b = [20, 22, 21, 24, 23, 25, 27, 26, 29, 30]
    res = wilcoxon_paired_test(a, b, method_a="GeoVoronoi", method_b="KMeans", metric="makespan")
    assert res.significant_005 is True
    assert res.p_value < 0.01
    assert res.vargha_delaney_a12 == pytest.approx(0.0)

    identical = wilcoxon_paired_test(a, a)
    assert identical.p_value == pytest.approx(1.0)
    assert identical.significant_005 is False


def test_mann_whitney_and_holm_bonferroni_and_tables() -> None:
    a = [1, 2, 3, 4, 5, 6]
    b = [10, 11, 12, 13, 14, 15]
    mw = mann_whitney_test(a, b)
    assert mw.p_value < 0.01
    assert vargha_delaney_a12(b, a) == pytest.approx(1.0)

    w1 = wilcoxon_paired_test(a, b, metric="makespan")
    w2 = wilcoxon_paired_test(a, a, metric="coverage")
    adjusted = holm_bonferroni_correction([w1, w2])
    assert adjusted[0].p_value_adjusted is not None
    assert adjusted[1].p_value_adjusted == pytest.approx(1.0)

    md = format_wilcoxon_markdown(adjusted)
    tex = format_wilcoxon_latex(adjusted)
    assert "| makespan |" in md
    assert r"\begin{tabular}" in tex
