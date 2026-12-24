"""
Automated Multi-Robot CCPP benchmark runner.

Runs Multi-robot CCPP: partitioning + STC and min-max tree cover experiments across >= 3 maps, k = 2..8 robots, and >= 30 paired
seeded runs per instance. Computes:
- Standard metrics (makespan, total length, workload balance, coverage, turns, conflicts, runtime, memory)
- Analytical and small-instance MILP lower bounds & optimality gaps
- Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction

Valid-coverage policy:
- Aggregate makespan, total length, turns, workload balance, and optimality gap are
  computed ONLY over runs achieving 100% coverage (`coverage_pct >= 99.999`).
- Unrepaired geometric baselines (`voronoi_euclidean`, `kmeans`) that fail 100% coverage
  are evaluated alongside `kmeans_connected` (with geodesic connectivity repair) so
  every method in the main comparison is compared fairly on 100%-coverage schedules.

Usage:
    python experiments/run_benchmarks.py
    python experiments/run_benchmarks.py --quick

Owned by Member 3.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib
import numpy as np
import scipy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import LowerBoundResult, compute_lower_bounds
from src.evaluation.pipeline import is_darp_available, is_stc_available, run_ccpp_pipeline
from src.evaluation.statistical_tests import (
    holm_bonferroni_correction,
    summarize_distribution,
    wilcoxon_paired_test,
)
from src.utils.map_loader import (
    load_benchmark_maps,
    sample_robot_starts,
    seal_unreachable_pockets,
)

FULL_COVERAGE_EPS = 99.999


def _environment_metadata(base_seed: int, runs: int, k_values: list[int]) -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "matplotlib_version": matplotlib.__version__,
        "base_seed": base_seed,
        "runs_per_instance": runs,
        "k_values": k_values,
        "darp_available": is_darp_available(),
        "stc_available": is_stc_available(),
    }


def _build_small_instances() -> dict[str, np.ndarray]:
    """Create small <= 8x8 instances for exact MILP lower bound & optimality gap checks."""
    empty_6x6 = np.zeros((6, 6), dtype=np.uint8)

    obs_6x6 = np.zeros((6, 6), dtype=np.uint8)
    obs_6x6[2:4, 2:4] = 1

    corridor_8x8 = np.zeros((8, 8), dtype=np.uint8)
    corridor_8x8[1:6, 3] = 1
    corridor_8x8[2:7, 5] = 1

    return {
        "small_empty_6x6": empty_6x6,
        "small_pillar_6x6": obs_6x6,
        "small_corridor_8x8": corridor_8x8,
    }


def _is_valid_coverage(row: dict[str, Any]) -> bool:
    return float(row["coverage_pct"]) >= FULL_COVERAGE_EPS


def run_benchmarks(
    benchmarks_dir: Path,
    output_dir: Path,
    k_values: list[int],
    runs: int,
    base_seed: int,
    methods: list[str],
    include_small_mip: bool = True,
) -> dict[str, Any]:
    """Execute full benchmark suite and write CSV + JSON outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    maps = {
        name: seal_unreachable_pockets(grid)
        for name, grid in load_benchmark_maps(benchmarks_dir).items()
    }
    if not maps:
        raise RuntimeError(f"No .map files found in {benchmarks_dir}")

    rows: list[dict[str, Any]] = []
    for map_name, grid in maps.items():
        for k in k_values:
            for run_idx in range(runs):
                seed = base_seed + run_idx + 1000 * k
                starts = sample_robot_starts(grid, k=k, seed=seed, min_manhattan_separation=2)
                for method in methods:
                    res = run_ccpp_pipeline(
                        grid=grid,
                        robot_starts=starts,
                        partitioner=method,
                        planner="auto",
                        closed_tour=None,
                        include_mip_lb=False,
                    )
                    m_dict = res.metrics.to_dict()
                    rows.append(
                        {
                            "map": map_name,
                            "height": int(grid.shape[0]),
                            "width": int(grid.shape[1]),
                            "k": k,
                            "run": run_idx,
                            "seed": seed,
                            "method": method,
                            "planner": res.planner_used,
                            "is_connected": res.partition.is_connected,
                            "all_starts_owned": res.partition.all_starts_owned,
                            "is_valid_full_coverage": res.metrics.coverage_pct >= FULL_COVERAGE_EPS,
                            **m_dict,
                        }
                    )

    runs_csv = output_dir / "benchmark_runs.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with runs_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Small-instance MILP optimality gap benchmark (cache MILP LB per (map, k, seed))
    small_rows: list[dict[str, Any]] = []
    if include_small_mip:
        small_maps = _build_small_instances()
        lb_cache: dict[tuple[str, int, int], LowerBoundResult] = {}
        for map_name, grid in small_maps.items():
            for k in (2, 3, 4):
                for run_idx in range(min(runs, 10)):
                    seed = base_seed + 5000 + run_idx + 100 * k
                    starts = sample_robot_starts(grid, k=k, seed=seed, min_manhattan_separation=1)
                    cache_key = (map_name, k, seed)
                    if cache_key not in lb_cache:
                        lb_cache[cache_key] = compute_lower_bounds(
                            grid, starts, include_mip=True, mip_max_cells=80
                        )
                    cached_lbs = lb_cache[cache_key]

                    for method in methods:
                        res = run_ccpp_pipeline(
                            grid=grid,
                            robot_starts=starts,
                            partitioner=method,
                            planner="auto",
                            closed_tour=None,
                            include_mip_lb=False,
                        )
                        m_dict = res.metrics.to_dict()
                        # Patch cached MILP LB and recompute optimality gap against max(analytical, MILP)
                        m_dict["lb_mip_open"] = cached_lbs.lb_mip_open
                        m_dict["lb_mip_closed"] = cached_lbs.lb_mip_closed
                        is_closed = bool(m_dict["is_closed_tour"])
                        ref_lb = cached_lbs.lb_makespan_closed if is_closed else cached_lbs.lb_makespan_open
                        mip_lb = cached_lbs.lb_mip_closed if is_closed else cached_lbs.lb_mip_open
                        best_lb = max(ref_lb, mip_lb) if mip_lb is not None else ref_lb
                        ms_val = int(m_dict["makespan"])
                        if ms_val > 0 and best_lb > 0:
                            m_dict["optimality_gap_pct"] = 100.0 * (ms_val - best_lb) / ms_val
                            m_dict["optimality_gap_vs_lb_pct"] = 100.0 * (ms_val - best_lb) / best_lb
                            m_dict["approx_ratio_vs_lb"] = ms_val / best_lb

                        small_rows.append(
                            {
                                "map": map_name,
                                "k": k,
                                "run": run_idx,
                                "seed": seed,
                                "method": method,
                                "is_connected": res.partition.is_connected,
                                "is_valid_full_coverage": res.metrics.coverage_pct >= FULL_COVERAGE_EPS,
                                **m_dict,
                            }
                        )
        small_csv = output_dir / "small_instance_mip_gap.csv"
        if small_rows:
            with small_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(small_rows[0].keys()))
                writer.writeheader()
                writer.writerows(small_rows)

    # Aggregate summary: performance metrics computed ONLY over valid 100%-coverage runs
    valid_only_metrics = (
        "makespan",
        "total_length",
        "workload_balance_ratio",
        "jains_fairness_index",
        "total_turns",
        "optimality_gap_pct",
    )
    all_run_metrics = ("coverage_pct", "runtime_sec")

    by_condition: dict[str, dict[str, Any]] = {}
    for map_name in maps:
        for k in k_values:
            for method in methods:
                sub = [
                    r
                    for r in rows
                    if r["map"] == map_name and r["k"] == k and r["method"] == method
                ]
                valid_sub = [r for r in sub if _is_valid_coverage(r)]
                key = f"{map_name}|k={k}|{method}"
                entry: dict[str, Any] = {
                    "map": map_name,
                    "k": k,
                    "method": method,
                    "n": len(sub),
                    "valid_count": len(valid_sub),
                    "valid_rate": float(len(valid_sub) / len(sub)) if sub else 0.0,
                    "connected_rate": float(np.mean([1.0 if r["is_connected"] else 0.0 for r in sub])),
                }
                for mname in all_run_metrics:
                    vals = [float(r[mname]) for r in sub if r[mname] is not None]
                    if vals:
                        entry[mname] = summarize_distribution(vals).__dict__
                for mname in valid_only_metrics:
                    vals = [float(r[mname]) for r in valid_sub if r[mname] is not None]
                    if vals:
                        entry[mname] = summarize_distribution(vals).__dict__
                by_condition[key] = entry

    overall_by_method: dict[str, Any] = {}
    for method in methods:
        sub = [r for r in rows if r["method"] == method]
        valid_sub = [r for r in sub if _is_valid_coverage(r)]
        entry = {
            "n": len(sub),
            "valid_count": len(valid_sub),
            "valid_rate": float(len(valid_sub) / len(sub)) if sub else 0.0,
            "connected_rate": float(np.mean([1.0 if r["is_connected"] else 0.0 for r in sub])),
        }
        for mname in all_run_metrics:
            vals = [float(r[mname]) for r in sub if r[mname] is not None]
            if vals:
                entry[mname] = summarize_distribution(vals).__dict__
        for mname in valid_only_metrics:
            vals = [float(r[mname]) for r in valid_sub if r[mname] is not None]
            if vals:
                entry[mname] = summarize_distribution(vals).__dict__
        overall_by_method[method] = entry

    # Paired subset check: compare DARP vs raw kmeans on the exact runs where kmeans achieved 100% cov
    paired_subset_checks: dict[str, Any] = {}
    if "darp" in methods and "kmeans" in methods:
        km_valid_keys = {
            (r["map"], r["k"], r["run"]): r
            for r in rows
            if r["method"] == "kmeans" and _is_valid_coverage(r)
        }
        darp_lookup = {
            (r["map"], r["k"], r["run"]): r
            for r in rows
            if r["method"] == "darp" and _is_valid_coverage(r)
        }
        common_keys = sorted(set(km_valid_keys) & set(darp_lookup))
        if common_keys:
            km_ms = [float(km_valid_keys[k]["makespan"]) for k in common_keys]
            dp_ms = [float(darp_lookup[k]["makespan"]) for k in common_keys]
            paired_subset_checks["darp_vs_kmeans_on_kmeans_valid_subset"] = {
                "n_valid_paired": len(common_keys),
                "n_total": len([r for r in rows if r["method"] == "kmeans"]),
                "darp_makespan": summarize_distribution(dp_ms).__dict__,
                "kmeans_makespan": summarize_distribution(km_ms).__dict__,
                "wilcoxon": wilcoxon_paired_test(
                    dp_ms, km_ms, method_a="darp", method_b="kmeans_valid_subset", metric="makespan"
                ).__dict__,
            }

    # Paired Wilcoxon tests across fully-valid methods (all 840 paired runs) + coverage vs unrepaired
    wilcoxon_results = []
    if len(methods) >= 2:
        valid_methods = [m for m in methods if overall_by_method[m]["valid_rate"] >= 0.999]
        unrepaired_methods = [m for m in methods if m not in valid_methods]

        # Compare all fully-valid methods pairwise (e.g. darp vs voronoi_geodesic, darp vs kmeans_connected, etc.)
        paired_metrics_valid = (
            "makespan",
            "total_length",
            "workload_balance_ratio",
            "optimality_gap_pct",
        )
        for idx_a in range(len(valid_methods)):
            for idx_b in range(idx_a + 1, len(valid_methods)):
                ref = valid_methods[idx_a]
                other = valid_methods[idx_b]
                lookup_other = {
                    (r["map"], r["k"], r["run"]): r
                    for r in rows
                    if r["method"] == other
                }
                for mname in paired_metrics_valid:
                    a_vals, b_vals = [], []
                    for r in rows:
                        if r["method"] == ref and r[mname] is not None:
                            key = (r["map"], r["k"], r["run"])
                            ro = lookup_other.get(key)
                            if ro is not None and ro[mname] is not None:
                                a_vals.append(float(r[mname]))
                                b_vals.append(float(ro[mname]))
                    if a_vals:
                        wilcoxon_results.append(
                            wilcoxon_paired_test(
                                a_vals, b_vals, method_a=ref, method_b=other, metric=mname
                            )
                        )

        # For unrepaired baselines (<100% valid coverage), compare coverage_pct across all paired runs
        if valid_methods:
            top_ref = valid_methods[0]
            for other in unrepaired_methods:
                lookup_other = {
                    (r["map"], r["k"], r["run"]): r
                    for r in rows
                    if r["method"] == other
                }
                a_cov, b_cov = [], []
                for r in rows:
                    if r["method"] == top_ref:
                        ro = lookup_other.get((r["map"], r["k"], r["run"]))
                        if ro is not None:
                            a_cov.append(float(r["coverage_pct"]))
                            b_cov.append(float(ro["coverage_pct"]))
                if a_cov:
                    wilcoxon_results.append(
                        wilcoxon_paired_test(
                            a_cov, b_cov, method_a=top_ref, method_b=other, metric="coverage_pct"
                        )
                    )

        holm_bonferroni_correction(wilcoxon_results)

    summary_payload = {
        "environment": _environment_metadata(base_seed, runs, k_values),
        "methods": methods,
        "maps": list(maps.keys()),
        "overall_by_method": overall_by_method,
        "by_condition": by_condition,
        "paired_subset_checks": paired_subset_checks,
        "wilcoxon_tests": [w.__dict__ for w in wilcoxon_results],
    }

    summary_json = output_dir / "benchmark_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-Robot CCPP Benchmarks (Member 3)")
    parser.add_argument("--benchmarks-dir", type=Path, default=PROJECT_ROOT / "benchmarks")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--k-values", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Partitioning methods to evaluate",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (k=2,4,6, runs=5)")
    args = parser.parse_args()

    if args.quick:
        args.k_values = [2, 4, 6]
        args.runs = 5

    methods = args.methods
    if methods is None:
        methods = []
        if is_darp_available():
            methods.append("darp")
        methods.extend(
            ["voronoi_geodesic", "kmeans_connected", "voronoi_euclidean", "kmeans"]
        )

    summary = run_benchmarks(
        benchmarks_dir=args.benchmarks_dir,
        output_dir=args.output_dir,
        k_values=args.k_values,
        runs=args.runs,
        base_seed=args.seed,
        methods=methods,
    )
    print(f"Benchmark complete. Saved outputs to {args.output_dir}")
    for method, stats in summary["overall_by_method"].items():
        cov = stats["coverage_pct"]
        valid_pct = 100.0 * stats["valid_rate"]
        ms = stats.get("makespan", {})
        gap = stats.get("optimality_gap_pct", {})
        ms_str = f"{ms['median']:.1f} (IQR={ms['iqr']:.1f})" if ms else "N/A"
        gap_str = f"{gap['median']:.1f}%" if gap else "N/A"
        print(
            f"  - {method:18s}: valid={stats['valid_count']}/{stats['n']} ({valid_pct:.1f}%), "
            f"conn={100*stats['connected_rate']:.1f}%, cov={cov['mean']:.1f}%, "
            f"valid-only makespan={ms_str}, gap={gap_str}"
        )


if __name__ == "__main__":
    main()
