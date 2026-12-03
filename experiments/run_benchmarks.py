"""
Automated Multi-Robot CCPP benchmark runner.

Runs Topic 11 experiments across >= 3 MovingAI maps, k = 2..8 robots, and >= 30
paired seeded runs per instance. Computes:
- Standard metrics (makespan, total length, workload balance, coverage, turns, conflicts, runtime, memory)
- Analytical and small-instance MILP lower bounds & optimality gaps
- Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction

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
                        closed_tour=False,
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

    # Small-instance MILP optimality gap benchmark
    small_rows: list[dict[str, Any]] = []
    if include_small_mip:
        small_maps = _build_small_instances()
        for map_name, grid in small_maps.items():
            for k in (2, 3, 4):
                for run_idx in range(min(runs, 10)):
                    seed = base_seed + 5000 + run_idx + 100 * k
                    starts = sample_robot_starts(grid, k=k, seed=seed, min_manhattan_separation=1)
                    for method in methods:
                        res = run_ccpp_pipeline(
                            grid=grid,
                            robot_starts=starts,
                            partitioner=method,
                            planner="auto",
                            closed_tour=False,
                            include_mip_lb=True,
                        )
                        m_dict = res.metrics.to_dict()
                        small_rows.append(
                            {
                                "map": map_name,
                                "k": k,
                                "run": run_idx,
                                "seed": seed,
                                "method": method,
                                "is_connected": res.partition.is_connected,
                                **m_dict,
                            }
                        )
        small_csv = output_dir / "small_instance_mip_gap.csv"
        if small_rows:
            with small_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(small_rows[0].keys()))
                writer.writeheader()
                writer.writerows(small_rows)

    # Aggregate summary by (map, k, method) and overall by method
    summary_metrics = (
        "makespan",
        "total_length",
        "coverage_pct",
        "workload_balance_ratio",
        "jains_fairness_index",
        "total_turns",
        "optimality_gap_pct",
        "runtime_sec",
    )

    by_condition: dict[str, dict[str, Any]] = {}
    for map_name in maps:
        for k in k_values:
            for method in methods:
                sub = [
                    r
                    for r in rows
                    if r["map"] == map_name and r["k"] == k and r["method"] == method
                ]
                key = f"{map_name}|k={k}|{method}"
                entry: dict[str, Any] = {
                    "map": map_name,
                    "k": k,
                    "method": method,
                    "n": len(sub),
                    "connected_rate": float(np.mean([1.0 if r["is_connected"] else 0.0 for r in sub])),
                }
                for mname in summary_metrics:
                    vals = [float(r[mname]) for r in sub if r[mname] is not None]
                    if vals:
                        dist = summarize_distribution(vals)
                        entry[mname] = dist.__dict__
                by_condition[key] = entry

    overall_by_method: dict[str, Any] = {}
    for method in methods:
        sub = [r for r in rows if r["method"] == method]
        entry = {
            "n": len(sub),
            "connected_rate": float(np.mean([1.0 if r["is_connected"] else 0.0 for r in sub])),
        }
        for mname in summary_metrics:
            vals = [float(r[mname]) for r in sub if r[mname] is not None]
            if vals:
                entry[mname] = summarize_distribution(vals).__dict__
        overall_by_method[method] = entry

    # Paired Wilcoxon tests across all (map, k, run) pairs
    wilcoxon_results = []
    if len(methods) >= 2:
        ref = methods[0]  # e.g., voronoi_geodesic (or darp if prioritized)
        paired_metrics = ("makespan", "total_length", "coverage_pct", "workload_balance_ratio", "optimality_gap_pct")
        for other in methods[1:]:
            for mname in paired_metrics:
                a_vals: list[float] = []
                b_vals: list[float] = []
                lookup_other = {
                    (r["map"], r["k"], r["run"]): r[mname]
                    for r in rows
                    if r["method"] == other and r[mname] is not None
                }
                for r in rows:
                    if r["method"] == ref and r[mname] is not None:
                        key = (r["map"], r["k"], r["run"])
                        if key in lookup_other:
                            a_vals.append(float(r[mname]))
                            b_vals.append(float(lookup_other[key]))
                if a_vals:
                    wilcoxon_results.append(
                        wilcoxon_paired_test(
                            a_vals,
                            b_vals,
                            method_a=ref,
                            method_b=other,
                            metric=mname,
                        )
                    )
        holm_bonferroni_correction(wilcoxon_results)

    summary_payload = {
        "environment": _environment_metadata(base_seed, runs, k_values),
        "methods": methods,
        "maps": list(maps.keys()),
        "overall_by_method": overall_by_method,
        "by_condition": by_condition,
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
        help="Partitioning methods to evaluate (default: voronoi_geodesic voronoi_euclidean kmeans [+ darp if available])",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (k=2,4,6, runs=5)")
    args = parser.parse_args()

    if args.quick:
        args.k_values = [2, 4, 6]
        args.runs = 5

    methods = args.methods
    if methods is None:
        methods = ["voronoi_geodesic", "voronoi_euclidean", "kmeans"]
        if is_darp_available():
            methods.append("darp")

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
        ms = stats["makespan"]
        cov = stats["coverage_pct"]
        gap = stats.get("optimality_gap_pct", {})
        print(
            f"  - {method:18s}: makespan med={ms['median']:.1f} (IQR={ms['iqr']:.1f}), "
            f"cov={cov['mean']:.1f}%, conn={100*stats['connected_rate']:.1f}%, "
            f"gap={gap.get('median', float('nan')):.1f}%"
        )


if __name__ == "__main__":
    main()
