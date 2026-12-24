"""
Smoke and schema tests for the Member 2 coverage analysis experiment runner.

Verifies that `experiments/run_coverage_analysis.py` produces all CSV/JSON logs,
Markdown/LaTeX tables, figures, theory checks, and supplementary workload/runtime
breakdowns built on top of Member 3's read-only evaluation modules.

Owned by Member 2.
"""

import csv
import json
import math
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
    assert (out_dir / "tables" / "stc_partitioner_comparison.md").exists()
    assert (out_dir / "tables" / "stc_partitioner_comparison.tex").exists()
    assert (out_dir / "tables" / "stc_per_map_summary.md").exists()
    assert (out_dir / "tables" / "stc_per_map_summary.tex").exists()
    assert (out_dir / "tables" / "stc_workload_runtime_breakdown.md").exists()
    assert (out_dir / "tables" / "stc_wilcoxon_tests.md").exists()
    assert (out_dir / "tables" / "partition_reduction_verification.md").exists()
    assert (out_dir / "tables" / "tree_cover_4approx_vs_milp.md").exists()
    assert (out_dir / "figures" / "turns_vs_k.png").exists()
    assert (out_dir / "figures" / "stc_runtime_scaling_loglog.png").exists()
    assert (out_dir / "figures" / "tree_cover_approx_ratio.png").exists()
    assert (out_dir / "figures" / "stc_metrics_comparison.png").exists()
    assert (out_dir / "figures" / "stc_vs_tmstc_paths_demo.png").exists()
    assert (out_dir / "figures" / "partitioner_comparison_makespan_vs_k.png").exists()
    assert (out_dir / "figures" / "partitioner_connectivity_coverage_balance.png").exists()
    assert (out_dir / "figures" / "partitioner_4way_paths_demo.png").exists()
    assert payload["theory_verification"]["all_partition_iff_verified"] is True
    assert payload["theory_verification"]["all_within_4x"] is True
    assert payload["theory_verification"]["all_tours_within_2x_tree"] is True
    assert "darp|tmstc_star" in payload["overall_by_partitioner_planner"]
    assert "voronoi_geodesic|tmstc_star" in payload["overall_by_partitioner_planner"]
    assert "kmeans_connected|tmstc_star" in payload["overall_by_partitioner_planner"]

    with (out_dir / "stc_runs.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) > 0
    seen_partitioners = {row["partitioner"] for row in csv_rows}
    assert {
        "darp",
        "voronoi_geodesic",
        "kmeans_connected",
        "voronoi_euclidean",
        "kmeans",
        "rooted_tree_cover",
    }.issubset(seen_partitioners)
    required_cols = {
        "partition_4_connected",
        "all_starts_owned",
        "is_valid_full_coverage",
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
        if row["partitioner"] in ("darp", "voronoi_geodesic", "kmeans_connected"):
            assert row["partition_4_connected"] == "True"
            assert float(row["coverage_pct"]) == pytest.approx(100.0)

    comp_md_smoke = (out_dir / "tables" / "stc_partitioner_comparison.md").read_text(encoding="utf-8")
    assert "Invalid (<100% cov)" in comp_md_smoke
    invalid_metrics = {"makespan", "total_length", "workload_balance_ratio", "total_turns"}
    for w in payload["wilcoxon_tests"]:
        if "voronoi_euclidean" in w["method_b"] or "kmeans+" in w["method_b"]:
            assert w["metric"] not in invalid_metrics


def test_saved_coverage_analysis_results_consistency() -> None:
    results_dir = Path(__file__).resolve().parents[1] / "results" / "coverage_analysis"
    runs_csv = results_dir / "stc_runs.csv"
    summary_json = results_dir / "stc_summary.json"
    if not runs_csv.exists() or not summary_json.exists():
        pytest.skip("Full coverage analysis results not present")

    with runs_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    n_maps = len(summary["maps"])
    n_k = len(summary["environment"]["k_values"])
    n_runs = int(summary["environment"]["runs_per_instance"])
    n_parts = len(summary["partitioners"])
    expected_pairs = n_parts * 5 + 1
    expected_rows = n_maps * n_k * n_runs * expected_pairs

    assert n_maps >= 7
    assert n_parts == 5
    assert "kmeans_connected" in summary["partitioners"]
    assert len(rows) == expected_rows
    pairs = {(row["partitioner"], row["planner"]) for row in rows}
    assert len(pairs) == expected_pairs

    numeric_cols = [
        "makespan",
        "total_length",
        "workload_balance_ratio",
        "workload_std_dev",
        "jains_fairness_index",
        "coverage_pct",
        "overlap_pct",
        "total_turns",
        "turns_90_total",
        "turns_180_total",
        "max_turns_per_robot",
        "remaining_conflicts",
        "partition_runtime_sec",
        "stc_runtime_sec",
        "runtime_sec",
        "peak_memory_mb",
    ]
    optional_numeric_cols = ["workload_max_min_ratio"]
    for row in rows:
        for col in numeric_cols:
            val = float(row[col])
            assert math.isfinite(val)
            assert val >= 0.0
        for col in optional_numeric_cols:
            raw = row[col]
            if raw not in ("", "None"):
                val = float(raw)
                assert math.isfinite(val)
                assert val >= 0.0
        assert float(row["runtime_sec"]) == pytest.approx(
            float(row["partition_runtime_sec"]) + float(row["stc_runtime_sec"]),
            rel=1e-5,
            abs=1e-6,
        )

    invalid_metrics = {"makespan", "total_length", "workload_balance_ratio", "total_turns"}
    for w in summary["wilcoxon_tests"]:
        if "voronoi_euclidean" in w["method_b"] or "kmeans+" in w["method_b"]:
            assert w["metric"] not in invalid_metrics

    scaling = summary["runtime_scaling"]
    assert 0.7 < float(scaling["stc_loglog_slope"]) < 1.35
    assert 0.7 < float(scaling["tmstc_star_loglog_slope"]) < 1.35

    theory = summary["theory_verification"]
    assert theory["all_partition_iff_verified"] is True
    assert theory["all_within_4x"] is True
    assert theory["all_tours_within_2x_tree"] is True

    tables_dir = results_dir / "tables"
    table_stems = [
        "stc_partitioner_comparison",
        "stc_metrics_summary",
        "stc_per_map_summary",
        "stc_workload_runtime_breakdown",
        "stc_wilcoxon_tests",
        "tree_cover_4approx_vs_milp",
    ]
    for stem in table_stems:
        md_path = tables_dir / f"{stem}.md"
        tex_path = tables_dir / f"{stem}.tex"
        assert md_path.exists()
        assert tex_path.exists()
        md_rows = [
            ln
            for ln in md_path.read_text(encoding="utf-8").splitlines()
            if ln.startswith("|") and not ln.startswith("| ---")
        ][1:]
        tex_rows = [
            ln
            for ln in tex_path.read_text(encoding="utf-8").splitlines()
            if "&" in ln and "\\\\" in ln
        ][1:]
        assert len(md_rows) == len(tex_rows)
        if stem == "stc_wilcoxon_tests":
            assert len(md_rows) == len(summary["wilcoxon_tests"])

    overall_pp = summary["overall_by_partitioner_planner"]
    comp_md = (tables_dir / "stc_partitioner_comparison.md").read_text(encoding="utf-8")
    comp_tex = (tables_dir / "stc_partitioner_comparison.tex").read_text(encoding="utf-8")
    assert "Invalid (<100% cov)" in comp_md
    assert "Invalid" in comp_tex
    for key in (
        "darp|tmstc_star",
        "voronoi_geodesic|tmstc_star",
        "kmeans_connected|tmstc_star",
        "rooted_tree_cover|even_tree_cover",
    ):
        st = overall_pp[key]
        ms_str = f"{st['makespan']['median']:.1f} [{st['makespan']['iqr']:.1f}]"
        bal_str = f"{st['workload_balance_ratio']['median']:.3f}"
        cov_str = f"{st['coverage_pct']['mean']:.2f}"
        assert ms_str in comp_md
        assert bal_str in comp_md
        assert cov_str in comp_md
        assert ms_str in comp_tex
        assert bal_str in comp_tex
        assert cov_str in comp_tex
