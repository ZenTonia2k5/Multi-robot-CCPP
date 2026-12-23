"""
Smoke and schema tests for the Member 2 coverage analysis experiment runner.

Verifies that `experiments/run_coverage_analysis.py` produces all CSV/JSON logs,
Markdown/LaTeX tables, figures, theory checks, and supplementary workload/runtime
breakdowns built on top of Member 3's read-only evaluation modules.

Owned by Member 2.
"""

import csv
from pathlib import Path

import pytest

from experiments.run_coverage_analysis import run_coverage_analysis


def test_run_coverage_analysis_smoke(tmp_path: Path) -> None:
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    out_dir = tmp_path / "coverage_analysis_out"
    payload = run_coverage_analysis(
        benchmarks_dir=benchmarks_dir,
        output_dir=out_dir,
        k_values=[2, 4],
        runs=2,
        base_seed=42,
    )

    assert (out_dir / "stc_runs.csv").exists()
    assert (out_dir / "stc_summary.json").exists()
    assert (out_dir / "tables" / "stc_metrics_summary.md").exists()
    assert (out_dir / "tables" / "stc_workload_runtime_breakdown.md").exists()
    assert (out_dir / "tables" / "stc_wilcoxon_tests.md").exists()
    assert (out_dir / "tables" / "partition_reduction_verification.md").exists()
    assert (out_dir / "tables" / "tree_cover_4approx_vs_milp.md").exists()
    assert (out_dir / "figures" / "turns_vs_k.png").exists()
    assert (out_dir / "figures" / "stc_runtime_scaling_loglog.png").exists()
    assert (out_dir / "figures" / "tree_cover_approx_ratio.png").exists()
    assert (out_dir / "figures" / "stc_metrics_comparison.png").exists()
    assert (out_dir / "figures" / "stc_vs_tmstc_paths_demo.png").exists()
    assert payload["theory_verification"]["all_partition_iff_verified"] is True
    assert payload["theory_verification"]["all_within_4x"] is True
    assert payload["theory_verification"]["all_tours_within_2x_tree"] is True

    with (out_dir / "stc_runs.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) > 0
    required_cols = {
        "partition_4_connected",
        "partition_runtime_sec",
        "stc_runtime_sec",
        "workload_std_dev",
        "workload_max_min_ratio",
        "assigned_cells_std_dev",
        "assigned_cells_max_min_ratio",
        "turns_90_total",
        "turns_180_total",
    }
    assert required_cols.issubset(set(csv_rows[0].keys()))
    for row in csv_rows:
        assert float(row["runtime_sec"]) == pytest.approx(
            float(row["partition_runtime_sec"]) + float(row["stc_runtime_sec"])
        )
