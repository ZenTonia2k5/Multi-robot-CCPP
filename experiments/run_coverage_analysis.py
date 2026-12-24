"""
Automated experiment runner for STC, TMSTC*, and Min-Max Rooted Tree Cover.

Evaluates Member 2's coverage and tree-cover algorithms over seeded benchmark maps
partitioned by Member 1 (DARP) and Member 3 (Voronoi, k-means) methods, reusing
Member 3's read-only evaluation and statistical testing modules while logging
supplementary workload and runtime splits.

Owned by Member 2.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
import time
import tracemalloc
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.coverage.stc import check_partition_4_connectivity, stc_cover
from src.coverage.turn_reduction import tmstc_star_cover
from src.evaluation.metrics import evaluate_ccpp_solution
from src.evaluation.statistical_tests import (
    format_wilcoxon_latex,
    format_wilcoxon_markdown,
    holm_bonferroni_correction,
    summarize_distribution,
    wilcoxon_paired_test,
)
from src.partitioning.baseline_voronoi import kmeans_partition, voronoi_partition
from src.partitioning.darp import DARP
from src.theory.tree_cover_bounds import (
    WeightedGraph,
    tree_cover_grid_paths,
    verify_even_et_al_4_approx,
    verify_np_hardness_reduction,
)
from src.utils.map_loader import (
    load_benchmark_maps,
    sample_robot_starts,
    seal_unreachable_pockets,
)
from src.visualization.visualizer import plot_coverage_paths


FULL_COVERAGE_EPS: float = 99.999

PARTITIONERS: tuple[str, ...] = (
    "darp",
    "voronoi_geodesic",
    "kmeans_connected",
    "voronoi_euclidean",
    "kmeans",
)

STRICT_CONNECTED_PARTITIONERS: frozenset[str] = frozenset(
    {"darp", "voronoi_geodesic", "kmeans_connected"}
)

STC_PLANNERS: tuple[str, ...] = (
    "bfs_stc",
    "dfs_stc",
    "spiral_stc",
    "tmstc_greedy",
    "tmstc_star",
)

PLANNER_METHODS: tuple[str, ...] = STC_PLANNERS + ("even_tree_cover",)

PARTITIONER_LABELS: dict[str, str] = {
    "darp": "DARP (Mem 1)",
    "voronoi_geodesic": "Voronoi Geodesic (Mem 3)",
    "kmeans_connected": "Connected k-means (Mem 3)",
    "voronoi_euclidean": "Voronoi Euclidean (Mem 3)",
    "kmeans": "k-means (Mem 3)",
    "rooted_tree_cover": "Even Tree Cover",
}


def _env_info(
    base_seed: int,
    runs: int,
    k_values: list[int],
    partitioners: Sequence[str],
) -> dict[str, Any]:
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
        "partitioners": list(partitioners),
    }


def _run_partitioner(
    partitioner_name: str,
    grid: np.ndarray,
    starts: list[tuple[int, int]],
    seed: int,
) -> tuple[np.ndarray, float]:
    if partitioner_name == "darp":
        t0 = time.perf_counter()
        solver = DARP(obstacle_value=1, seed=seed, balance_time_limit=5.0)
        assignment = solver.partition(grid, starts)
        elapsed = time.perf_counter() - t0
        return assignment, float(elapsed)
    if partitioner_name == "voronoi_geodesic":
        res = voronoi_partition(grid, starts, metric="geodesic")
        return res.assignment, float(res.runtime_sec)
    if partitioner_name == "voronoi_euclidean":
        res = voronoi_partition(grid, starts, metric="euclidean")
        return res.assignment, float(res.runtime_sec)
    if partitioner_name == "kmeans":
        res = kmeans_partition(grid, starts)
        return res.assignment, float(res.runtime_sec)
    if partitioner_name == "kmeans_connected":
        res = kmeans_partition(grid, starts, repair_connectivity=True)
        return res.assignment, float(res.runtime_sec)
    raise ValueError(f"Unknown partitioner: {partitioner_name!r}")


def _count_heading_changes_90_180(
    path: Sequence[tuple[int, int]],
) -> tuple[int, int]:
    if len(path) < 3:
        return 0, 0
    headings: list[tuple[int, int]] = []
    for idx in range(len(path) - 1):
        dr = path[idx + 1][0] - path[idx][0]
        dc = path[idx + 1][1] - path[idx][1]
        if dr == 0 and dc == 0:
            continue
        headings.append((int(np.sign(dr)), int(np.sign(dc))))
    turns_90 = 0
    turns_180 = 0
    for idx in range(len(headings) - 1):
        h1, h2 = headings[idx], headings[idx + 1]
        if h1 == h2:
            continue
        if h1[0] == -h2[0] and h1[1] == -h2[1]:
            turns_180 += 1
        else:
            turns_90 += 1
    return turns_90, turns_180


def _execute_single_planner(
    planner_name: str,
    grid: np.ndarray,
    assignment: np.ndarray,
    starts: list[tuple[int, int]],
    part_runtime_sec: float,
    strict_connectivity: bool = True,
    measure_memory: bool = False,
) -> tuple[list[list[tuple[int, int]]], Any, dict[str, Any]]:
    if planner_name != "even_tree_cover":
        conn = check_partition_4_connectivity(grid, assignment, starts)
        partition_4_connected = bool(conn.is_connected)
        all_starts_owned = bool(conn.all_starts_owned)
        if strict_connectivity:
            assert conn.is_connected is True
    else:
        partition_4_connected = True
        all_starts_owned = True

    if measure_memory:
        tracemalloc.start()
    t0 = time.perf_counter()

    if planner_name == "bfs_stc":
        paths = stc_cover(
            grid,
            assignment,
            starts,
            tree_method="bfs",
            closed_tour=True,
            strict_connectivity=strict_connectivity,
        )
        used_assign: np.ndarray | None = assignment
        part_rt = float(part_runtime_sec)
        stc_rt = time.perf_counter() - t0
    elif planner_name == "dfs_stc":
        paths = stc_cover(
            grid,
            assignment,
            starts,
            tree_method="dfs",
            closed_tour=True,
            strict_connectivity=strict_connectivity,
        )
        used_assign = assignment
        part_rt = float(part_runtime_sec)
        stc_rt = time.perf_counter() - t0
    elif planner_name == "spiral_stc":
        paths = stc_cover(
            grid,
            assignment,
            starts,
            tree_method="spiral",
            closed_tour=True,
            strict_connectivity=strict_connectivity,
        )
        used_assign = assignment
        part_rt = float(part_runtime_sec)
        stc_rt = time.perf_counter() - t0
    elif planner_name == "tmstc_greedy":
        paths = tmstc_star_cover(
            grid,
            assignment,
            starts,
            use_local_search=False,
            smooth_paths=False,
            closed_tour=True,
            strict_connectivity=strict_connectivity,
        )
        used_assign = assignment
        part_rt = float(part_runtime_sec)
        stc_rt = time.perf_counter() - t0
    elif planner_name == "tmstc_star":
        paths = tmstc_star_cover(
            grid,
            assignment,
            starts,
            use_local_search=True,
            smooth_paths=True,
            closed_tour=True,
            strict_connectivity=strict_connectivity,
        )
        used_assign = assignment
        part_rt = float(part_runtime_sec)
        stc_rt = time.perf_counter() - t0
    elif planner_name == "even_tree_cover":
        paths, _ = tree_cover_grid_paths(grid, starts, closed_tour=True)
        used_assign = None
        part_rt = 0.0
        stc_rt = time.perf_counter() - t0
    else:
        if measure_memory:
            tracemalloc.stop()
        raise ValueError(f"Unknown planner_name: {planner_name!r}")

    total_rt = part_rt + stc_rt

    peak_bytes = 0
    if measure_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    metrics = evaluate_ccpp_solution(
        grid=grid,
        paths=paths,
        robot_starts=starts,
        assignment=used_assign,
        runtime_sec=total_rt,
        peak_memory_mb=peak_bytes / (1024.0 * 1024.0),
        is_closed_tour=True,
        include_mip_lb=False,
    )
    if planner_name == "even_tree_cover" or partition_4_connected:
        assert abs(metrics.coverage_pct - 100.0) < 1e-6

    lengths = metrics.per_robot_lengths
    workload_std_dev = float(np.std(lengths, ddof=0)) if lengths else 0.0
    min_len = min(lengths) if lengths else 0
    max_len = max(lengths) if lengths else 0
    workload_max_min_ratio: float | None = (
        float(max_len / min_len)
        if min_len > 0
        else (1.0 if max_len == 0 else None)
    )

    if used_assign is not None:
        cell_counts = [
            int(np.count_nonzero((used_assign == i) & (grid == 0)))
            for i in range(len(starts))
        ]
        assigned_cells_std_dev: float | None = (
            float(np.std(cell_counts, ddof=0)) if cell_counts else 0.0
        )
        min_c = min(cell_counts) if cell_counts else 0
        max_c = max(cell_counts) if cell_counts else 0
        assigned_cells_max_min_ratio: float | None = (
            float(max_c / min_c)
            if min_c > 0
            else (1.0 if max_c == 0 else None)
        )
    else:
        assigned_cells_std_dev = None
        assigned_cells_max_min_ratio = None

    per_r_90: list[int] = []
    per_r_180: list[int] = []
    for p in paths:
        t90, t180 = _count_heading_changes_90_180(p)
        per_r_90.append(t90)
        per_r_180.append(t180)
    turns_90_total = sum(per_r_90)
    turns_180_total = sum(per_r_180)
    assert turns_90_total + 2 * turns_180_total == metrics.total_turns

    extra_metrics: dict[str, Any] = {
        "partition_4_connected": partition_4_connected,
        "all_starts_owned": all_starts_owned,
        "is_valid_full_coverage": bool(metrics.coverage_pct >= FULL_COVERAGE_EPS),
        "partition_runtime_sec": part_rt,
        "stc_runtime_sec": stc_rt,
        "workload_std_dev": workload_std_dev,
        "workload_max_min_ratio": workload_max_min_ratio,
        "assigned_cells_std_dev": assigned_cells_std_dev,
        "assigned_cells_max_min_ratio": assigned_cells_max_min_ratio,
        "turns_90_total": turns_90_total,
        "turns_180_total": turns_180_total,
        "per_robot_turns_90": ";".join(str(x) for x in per_r_90),
        "per_robot_turns_180": ";".join(str(x) for x in per_r_180),
    }
    return paths, metrics, extra_metrics


def _summarize_rows(
    sub: list[dict[str, Any]],
    tracked_metrics: Sequence[str],
) -> dict[str, Any]:
    valid_sub = [r for r in sub if float(r["coverage_pct"]) >= FULL_COVERAGE_EPS]
    valid_rate = float(len(valid_sub) / len(sub)) if sub else 0.0
    all_run_metrics = {
        "coverage_pct",
        "overlap_pct",
        "remaining_conflicts",
        "partition_runtime_sec",
        "stc_runtime_sec",
        "runtime_sec",
        "peak_memory_mb",
    }
    entry: dict[str, Any] = {
        "n": len(sub),
        "valid_count": len(valid_sub),
        "valid_rate": valid_rate,
        "partition_4_connected_rate": float(
            np.mean([1.0 if r["partition_4_connected"] else 0.0 for r in sub])
        )
        if sub
        else 0.0,
        "all_starts_owned_rate": float(
            np.mean([1.0 if r["all_starts_owned"] else 0.0 for r in sub])
        )
        if sub
        else 0.0,
    }
    for mname in tracked_metrics:
        if mname in all_run_metrics:
            vals = [float(r[mname]) for r in sub if r[mname] is not None]
        elif valid_rate >= 0.999:
            vals = [float(r[mname]) for r in valid_sub if r[mname] is not None]
        else:
            vals = []
        if vals:
            entry[mname] = summarize_distribution(vals).__dict__
    return entry


def run_theory_verifications(tables_dir: Path, figures_dir: Path) -> dict[str, Any]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    partition_cases: list[list[int]] = [
        [3, 1, 1, 2, 2, 1],
        [4, 5, 6, 7, 8],
        [2, 3, 5, 10],
        [1, 5, 11, 5],
        [3, 3, 1],
        [10, 2, 2],
        [6, 4, 4, 4],
        [9, 3, 3, 1],
    ]
    part_rows: list[dict[str, Any]] = []
    for weights in partition_cases:
        rep = verify_np_hardness_reduction(weights)
        part_rows.append(
            {
                "weights": " ".join(str(x) for x in rep["weights"]),
                "sum": rep["total_sum"],
                "partition_yes": rep["partition_feasible"],
                "rooted_B": rep["rooted_threshold"],
                "rooted_opt": rep["rooted_opt_makespan"],
                "unrooted_B": rep["unrooted_threshold"],
                "unrooted_opt": rep["unrooted_opt_makespan"],
                "iff_verified": rep["iff_verified"],
            }
        )

    part_csv = tables_dir / "partition_reduction_verification.csv"
    with part_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(part_rows[0].keys()))
        writer.writeheader()
        writer.writerows(part_rows)

    part_md = [
        "| Weights | Sum S | Partition Feasible | Rooted Threshold S/2 | Rooted OPT | Unrooted Threshold 3S/2 | Unrooted OPT | Equivalence Verified |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in part_rows:
        part_md.append(
            f"| [{r['weights']}] | {r['sum']} | {r['partition_yes']} | "
            f"{r['rooted_B']:.1f} | {r['rooted_opt']:.1f} | "
            f"{r['unrooted_B']:.1f} | {r['unrooted_opt']:.1f} | {r['iff_verified']} |"
        )
    (tables_dir / "partition_reduction_verification.md").write_text(
        "\n".join(part_md) + "\n", encoding="utf-8"
    )

    small_grids: dict[str, np.ndarray] = {
        "grid_3x3_empty": np.zeros((3, 3), dtype=np.uint8),
        "grid_3x4_empty": np.zeros((3, 4), dtype=np.uint8),
    }
    g_obs = np.zeros((3, 4), dtype=np.uint8)
    g_obs[1, 1] = 1
    small_grids["grid_3x4_obstacle"] = g_obs

    g_corr = np.zeros((3, 5), dtype=np.uint8)
    g_corr[1, 1] = 1
    g_corr[1, 3] = 1
    g_corr[0, 2] = 1
    small_grids["grid_3x5_corridor"] = g_corr

    approx_rows: list[dict[str, Any]] = []
    for name, grid in small_grids.items():
        graph, _, cell_to_idx = WeightedGraph.from_grid(grid)
        for k in (2, 3, 4):
            for seed in (11, 29):
                starts = sample_robot_starts(grid, k=k, seed=seed, min_manhattan_separation=1)
                roots = [cell_to_idx[s] for s in starts]
                ver = verify_even_et_al_4_approx(graph, k=k, roots=roots, time_limit_sec=15.0)
                approx_rows.append(
                    {
                        "instance": name,
                        "mode": "rooted",
                        "k": k,
                        "seed": seed,
                        "opt_tree_weight": ver.opt_max_tree_weight,
                        "approx_tree_weight": ver.approx_max_tree_weight,
                        "ratio": ver.empirical_ratio,
                        "within_4x": ver.within_4x_bound,
                        "closed_tour_makespan": ver.closed_tour_makespan,
                        "tour_within_2x_tree": ver.tour_within_2x_tree_bound,
                    }
                )

    approx_csv = tables_dir / "tree_cover_4approx_vs_milp.csv"
    with approx_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(approx_rows[0].keys()))
        writer.writeheader()
        writer.writerows(approx_rows)

    md_lines = [
        "| Instance | k | Seed | MILP Optimal Tree Weight | Even et al. Tree Weight | Approx Ratio | <= 4x Bound | Tour Makespan | Tour <= 2x Tree |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{lrrrrrcrc}",
        r"\hline",
        r"Instance & $k$ & Seed & OPT Tree & Even Tree & Ratio & $\le 4\times$ & Tour & $\le 2 W(T)$ \\",
        r"\hline",
    ]
    for r in approx_rows:
        md_lines.append(
            f"| {r['instance']} | {r['k']} | {r['seed']} | {r['opt_tree_weight']:.1f} | "
            f"{r['approx_tree_weight']:.1f} | {r['ratio']:.3f} | {r['within_4x']} | "
            f"{r['closed_tour_makespan']:.1f} | {r['tour_within_2x_tree']} |"
        )
        inst_tex = str(r["instance"]).replace("_", r"\_")
        tex_lines.append(
            f"{inst_tex} & {r['k']} & {r['seed']} & {r['opt_tree_weight']:.1f} & "
            f"{r['approx_tree_weight']:.1f} & {r['ratio']:.3f} & "
            f"{'Yes' if r['within_4x'] else 'No'} & {r['closed_tour_makespan']:.1f} & "
            f"{'Yes' if r['tour_within_2x_tree'] else 'No'} \\\\"
        )
    tex_lines.extend([r"\hline", r"\end{tabular}"])
    (tables_dir / "tree_cover_4approx_vs_milp.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    (tables_dir / "tree_cover_4approx_vs_milp.tex").write_text(
        "\n".join(tex_lines) + "\n", encoding="utf-8"
    )

    ratios = [float(r["ratio"]) for r in approx_rows]
    labels = [f"{r['instance'].replace('grid_', '')}\nk={r['k']},s={r['seed']}" for r in approx_rows]
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    x = np.arange(len(ratios))
    ax.bar(x, ratios, color="royalblue", width=0.6, label="Empirical Ratio (Even et al. / MILP OPT)")
    ax.axhline(1.0, color="seagreen", linestyle="-", linewidth=1.3, label="Optimal Ratio = 1.0")
    ax.axhline(4.0, color="crimson", linestyle="--", linewidth=1.5, label="Theoretical Guarantee = 4.0")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0.0, 4.4)
    ax.set_ylabel("Approximation Ratio")
    ax.set_title("Min-Max Rooted Tree Cover: Even et al. (2004) vs Exact MILP Optimal")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "tree_cover_approx_ratio.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    return {
        "partition_cases_tested": len(part_rows),
        "all_partition_iff_verified": all(bool(r["iff_verified"]) for r in part_rows),
        "small_mip_instances_tested": len(approx_rows),
        "all_within_4x": all(bool(r["within_4x"]) for r in approx_rows),
        "all_tours_within_2x_tree": all(bool(r["tour_within_2x_tree"]) for r in approx_rows),
        "max_empirical_ratio": float(max(ratios)),
        "median_empirical_ratio": float(np.median(ratios)),
    }


def plot_stc_runtime_scaling(figures_dir: Path) -> dict[str, float]:
    sizes = [12, 16, 24, 32, 48, 64, 96, 128]
    ns: list[int] = []
    stc_times: list[float] = []
    tmstc_times: list[float] = []

    for s in sizes:
        grid = np.zeros((s, s), dtype=np.uint8)
        grid[s // 4 : (3 * s) // 4, s // 2 : s // 2 + 2] = 1
        starts = sample_robot_starts(grid, k=4, seed=42, min_manhattan_separation=2)
        part = voronoi_partition(grid, starts, metric="geodesic")
        ns.append(int(np.count_nonzero(grid == 0)))

        t_stc_samples: list[float] = []
        t_tmstc_samples: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            stc_cover(grid, part.assignment, starts, tree_method="dfs", closed_tour=True)
            t_stc_samples.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            tmstc_star_cover(grid, part.assignment, starts, use_local_search=True, smooth_paths=True)
            t_tmstc_samples.append(time.perf_counter() - t1)

        stc_times.append(float(np.median(t_stc_samples)))
        tmstc_times.append(float(np.median(t_tmstc_samples)))

    slope_stc, _ = np.polyfit(np.log10(ns), np.log10(stc_times), 1)
    slope_tmstc, _ = np.polyfit(np.log10(ns), np.log10(tmstc_times), 1)

    fig, ax = plt.subplots(figsize=(6.4, 4.5), dpi=150)
    ax.loglog(ns, stc_times, "o-", color="royalblue", linewidth=2.0, label=f"STC (DFS) slope={slope_stc:.2f}")
    ax.loglog(ns, tmstc_times, "s-", color="darkorange", linewidth=2.0, label=f"TMSTC* (Kruskal+LS) slope={slope_tmstc:.2f}")
    ref_y = np.asarray(stc_times[0]) * (np.asarray(ns, dtype=np.float64) / float(ns[0]))
    ax.loglog(ns, ref_y, "k--", alpha=0.7, label="Linear O(N) reference slope=1.00")
    ax.set_xlabel("Free grid cells N (log scale)")
    ax.set_ylabel("Coverage planning runtime in seconds (log scale)")
    ax.set_title("STC vs TMSTC* Log-Log Runtime Scaling")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "stc_runtime_scaling_loglog.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    return {
        "stc_loglog_slope": float(slope_stc),
        "tmstc_star_loglog_slope": float(slope_tmstc),
    }


def _fmt_opt_median(st: dict[str, Any], key: str, fmt: str) -> str:
    if key not in st:
        return "-"
    return format(st[key]["median"], fmt)


def generate_coverage_figures_and_tables(
    rows: list[dict[str, Any]],
    selected_partitioners: Sequence[str],
    summary_by_part_planner: dict[str, Any],
    summary_by_map_part_planner: dict[str, Any],
    wilcoxon_results: list[Any],
    benchmarks_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    connected_parts = [
        p for p in ("darp", "voronoi_geodesic", "kmeans_connected") if p in selected_partitioners
    ]
    if not connected_parts:
        connected_parts = [selected_partitioners[0]]

    md_lines = [
        "| Partitioner | Planner | Valid 100% Cov | 4-Conn (%) | Coverage (%) | Overlap (%) | Makespan (Med [IQR]) | Total Length (Med) | Workload Balance | Total Turns (Med [IQR]) | Turn Red. vs BFS (%) | Conflicts | Runtime (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{llrrrrrrrrrrr}",
        r"\hline",
        r"Partitioner & Planner & Valid (\%) & 4-Conn (\%) & Cov. (\%) & Ov. (\%) & Makespan & Total Len & Balance & Turns (Med [IQR]) & Red. (\%) & Conf. & Time (ms) \\",
        r"\hline",
    ]

    primary_bfs_key = f"{connected_parts[0]}|bfs_stc"
    primary_bfs_turns = summary_by_part_planner[primary_bfs_key]["total_turns"]["median"]

    summary_rows_spec: list[tuple[str, str, float]] = []
    for part in connected_parts:
        bfs_turns = summary_by_part_planner[f"{part}|bfs_stc"]["total_turns"]["median"]
        for pl in STC_PLANNERS:
            summary_rows_spec.append((part, pl, bfs_turns))
    if "rooted_tree_cover|even_tree_cover" in summary_by_part_planner:
        summary_rows_spec.append(("rooted_tree_cover", "even_tree_cover", primary_bfs_turns))

    for part, pl, ref_bfs_turns in summary_rows_spec:
        key = f"{part}|{pl}"
        if key not in summary_by_part_planner:
            continue
        st = summary_by_part_planner[key]
        n_tot = int(st["n"])
        n_val = int(st.get("valid_count", n_tot))
        val_rate = float(st.get("valid_rate", 1.0))
        val_str = f"{n_val}/{n_tot} ({100.0 * val_rate:.1f}%)"
        val_tex = f"{100.0 * val_rate:.1f}"
        conn = 100.0 * float(st.get("partition_4_connected_rate", 1.0))
        cov = st["coverage_pct"]["mean"]
        rt_ms = 1000.0 * st["runtime_sec"]["median"]
        p_tex = part.replace("_", r"\_")
        m_tex = pl.replace("_", r"\_")
        if val_rate >= 0.999 and "makespan" in st:
            ov = st["overlap_pct"]["median"]
            ms_med = st["makespan"]["median"]
            ms_iqr = st["makespan"]["iqr"]
            tl_med = st["total_length"]["median"]
            bal_med = st["workload_balance_ratio"]["median"]
            tr_med = st["total_turns"]["median"]
            tr_iqr = st["total_turns"]["iqr"]
            red_bfs = 100.0 * (ref_bfs_turns - tr_med) / max(1.0, ref_bfs_turns)
            conf_mean = st["remaining_conflicts"]["mean"]
            md_lines.append(
                f"| {part} | {pl} | {val_str} | {conn:.1f} | {cov:.2f} | {ov:.2f} | {ms_med:.1f} [{ms_iqr:.1f}] | "
                f"{tl_med:.1f} | {bal_med:.3f} | {tr_med:.1f} [{tr_iqr:.1f}] | "
                f"{red_bfs:.1f} | {conf_mean:.2f} | {rt_ms:.2f} |"
            )
            tex_lines.append(
                f"{p_tex} & {m_tex} & {val_tex} & {conn:.1f} & {cov:.2f} & {ov:.2f} & {ms_med:.1f} [{ms_iqr:.1f}] & "
                f"{tl_med:.1f} & {bal_med:.3f} & {tr_med:.1f} [{tr_iqr:.1f}] & "
                f"{red_bfs:.1f} & {conf_mean:.2f} & {rt_ms:.2f} \\\\"
            )
        else:
            md_lines.append(
                f"| {part} | {pl} | {val_str} | {conn:.1f} | {cov:.2f} | -- | Invalid (<100% cov) | "
                f"-- | -- | -- | -- | -- | {rt_ms:.2f} |"
            )
            tex_lines.append(
                f"{p_tex} & {m_tex} & {val_tex} & {conn:.1f} & {cov:.2f} & -- & "
                f"\\multicolumn{{6}}{{c}}{{Invalid ($<$100\\% cov)}} & {rt_ms:.2f} \\\\"
            )

    tex_lines.extend([r"\hline", r"\end{tabular}"])
    (tables_dir / "stc_metrics_summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    (tables_dir / "stc_metrics_summary.tex").write_text(
        "\n".join(tex_lines) + "\n", encoding="utf-8"
    )

    pc_md = [
        "| Partitioner | Planner | Valid 100% Cov | 4-Conn (%) | Coverage (%) | Makespan (Med [IQR]) | Total Len (Med) | Balance (Med) | Jain (Med) | Turns (Med [IQR]) | Overlap (%) | Conflicts | Part. (ms) | STC (ms) | Total (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pc_tex = [
        r"\begin{tabular}{llrrrrrrrrrrrrr}",
        r"\hline",
        r"Partitioner & Planner & Valid (\%) & 4-Conn (\%) & Cov. (\%) & Makespan & Len & Balance & Jain & Turns & Ov. (\%) & Conf. & Part. & STC & Total \\",
        r"\hline",
    ]
    pc_pairs: list[tuple[str, str]] = []
    for part in selected_partitioners:
        for pl in ("dfs_stc", "tmstc_star"):
            pc_pairs.append((part, pl))
    pc_pairs.append(("rooted_tree_cover", "even_tree_cover"))

    for part, pl in pc_pairs:
        key = f"{part}|{pl}"
        if key not in summary_by_part_planner:
            continue
        st = summary_by_part_planner[key]
        n_tot = int(st["n"])
        n_val = int(st.get("valid_count", n_tot))
        val_rate = float(st.get("valid_rate", 1.0))
        val_str = f"{n_val}/{n_tot} ({100.0 * val_rate:.1f}%)"
        val_tex = f"{100.0 * val_rate:.1f}"
        conn = 100.0 * float(st.get("partition_4_connected_rate", 1.0))
        cov = st["coverage_pct"]["mean"]
        p_ms = 1000.0 * st["partition_runtime_sec"]["median"]
        s_ms = 1000.0 * st["stc_runtime_sec"]["median"]
        tot_ms = 1000.0 * st["runtime_sec"]["median"]
        p_tex = part.replace("_", r"\_")
        m_tex = pl.replace("_", r"\_")

        if val_rate >= 0.999 and "makespan" in st:
            ov = st["overlap_pct"]["median"]
            ms_med = st["makespan"]["median"]
            ms_iqr = st["makespan"]["iqr"]
            tl_med = st["total_length"]["median"]
            bal_med = st["workload_balance_ratio"]["median"]
            jain_med = st["jains_fairness_index"]["median"]
            tr_med = st["total_turns"]["median"]
            tr_iqr = st["total_turns"]["iqr"]
            conf_mean = st["remaining_conflicts"]["mean"]
            pc_md.append(
                f"| {part} | {pl} | {val_str} | {conn:.1f} | {cov:.2f} | {ms_med:.1f} [{ms_iqr:.1f}] | "
                f"{tl_med:.1f} | {bal_med:.3f} | {jain_med:.3f} | {tr_med:.1f} [{tr_iqr:.1f}] | "
                f"{ov:.2f} | {conf_mean:.2f} | {p_ms:.2f} | {s_ms:.2f} | {tot_ms:.2f} |"
            )
            pc_tex.append(
                f"{p_tex} & {m_tex} & {val_tex} & {conn:.1f} & {cov:.2f} & {ms_med:.1f} [{ms_iqr:.1f}] & "
                f"{tl_med:.1f} & {bal_med:.3f} & {jain_med:.3f} & {tr_med:.1f} [{tr_iqr:.1f}] & "
                f"{ov:.2f} & {conf_mean:.2f} & {p_ms:.2f} & {s_ms:.2f} & {tot_ms:.2f} \\\\"
            )
        else:
            pc_md.append(
                f"| {part} | {pl} | {val_str} | {conn:.1f} | {cov:.2f} | Invalid (<100% cov) | "
                f"-- | -- | -- | -- | -- | -- | {p_ms:.2f} | {s_ms:.2f} | {tot_ms:.2f} |"
            )
            pc_tex.append(
                f"{p_tex} & {m_tex} & {val_tex} & {conn:.1f} & {cov:.2f} & "
                f"\\multicolumn{{7}}{{c}}{{Invalid ($<$100\\% cov)}} & {p_ms:.2f} & {s_ms:.2f} & {tot_ms:.2f} \\\\"
            )
    pc_tex.extend([r"\hline", r"\end{tabular}"])
    (tables_dir / "stc_partitioner_comparison.md").write_text(
        "\n".join(pc_md) + "\n", encoding="utf-8"
    )
    (tables_dir / "stc_partitioner_comparison.tex").write_text(
        "\n".join(pc_tex) + "\n", encoding="utf-8"
    )

    maps = sorted({str(r["map"]) for r in rows})
    pm_md = [
        "| Map | Partitioner | Valid 100% Cov | 4-Conn (%) | Coverage (%) | Makespan (Med [IQR]) | Balance (Med) | Total Turns (Med) | Total Time (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pm_tex = [
        r"\begin{tabular}{llrrrrrrr}",
        r"\hline",
        r"Map & Partitioner & Valid (\%) & 4-Conn (\%) & Cov. (\%) & Makespan (Med [IQR]) & Balance & Turns & Time (ms) \\",
        r"\hline",
    ]
    for mname in maps:
        for part, pl in [(p, "tmstc_star") for p in selected_partitioners] + [
            ("rooted_tree_cover", "even_tree_cover")
        ]:
            key = f"{mname}|{part}|{pl}"
            if key not in summary_by_map_part_planner:
                continue
            st = summary_by_map_part_planner[key]
            ov_st = summary_by_part_planner.get(f"{part}|{pl}", {})
            n_tot = int(st["n"])
            n_val = int(st.get("valid_count", n_tot))
            val_rate = float(st.get("valid_rate", 1.0))
            ov_rate = float(ov_st.get("valid_rate", 1.0))
            val_str = f"{n_val}/{n_tot} ({100.0 * val_rate:.1f}%)"
            val_tex = f"{100.0 * val_rate:.1f}"
            conn = 100.0 * float(st.get("partition_4_connected_rate", 1.0))
            cov = st["coverage_pct"]["mean"]
            tot_ms = 1000.0 * st["runtime_sec"]["median"]
            m_tex = mname.replace("_", r"\_")
            p_tex = part.replace("_", r"\_")
            if val_rate >= 0.999 and ov_rate >= 0.999 and "makespan" in st:
                ms_med = st["makespan"]["median"]
                ms_iqr = st["makespan"]["iqr"]
                bal_med = st["workload_balance_ratio"]["median"]
                tr_med = st["total_turns"]["median"]
                pm_md.append(
                    f"| {mname} | {part} | {val_str} | {conn:.1f} | {cov:.2f} | {ms_med:.1f} [{ms_iqr:.1f}] | "
                    f"{bal_med:.3f} | {tr_med:.1f} | {tot_ms:.2f} |"
                )
                pm_tex.append(
                    f"{m_tex} & {p_tex} & {val_tex} & {conn:.1f} & "
                    f"{cov:.2f} & {ms_med:.1f} [{ms_iqr:.1f}] & {bal_med:.3f} & {tr_med:.1f} & {tot_ms:.2f} \\\\"
                )
            else:
                pm_md.append(
                    f"| {mname} | {part} | {val_str} | {conn:.1f} | {cov:.2f} | Invalid (<100% cov) | "
                    f"-- | -- | {tot_ms:.2f} |"
                )
                pm_tex.append(
                    f"{m_tex} & {p_tex} & {val_tex} & {conn:.1f} & {cov:.2f} & "
                    f"\\multicolumn{{3}}{{c}}{{Invalid ($<$100\\% cov)}} & {tot_ms:.2f} \\\\"
                )
    pm_tex.extend([r"\hline", r"\end{tabular}"])
    (tables_dir / "stc_per_map_summary.md").write_text(
        "\n".join(pm_md) + "\n", encoding="utf-8"
    )
    (tables_dir / "stc_per_map_summary.tex").write_text(
        "\n".join(pm_tex) + "\n", encoding="utf-8"
    )

    sup_md = [
        "| Partitioner | Planner | Valid 100% Cov | 4-Conn (%) | Len Std (Med) | Len Max/Min (Med) | Area Std (Med) | Area Max/Min (Med) | 90-deg Turns (Med) | 180-deg Turns (Med) | Part. Time (ms) | STC/Route Time (ms) | Total Time (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    sup_tex = [
        r"\begin{tabular}{llrrrrrrrrrrr}",
        r"\hline",
        r"Partitioner & Planner & Valid (\%) & 4-Conn (\%) & Len Std & Len Max/Min & Area Std & Area Max/Min & 90-deg & 180-deg & Part. (ms) & STC (ms) & Total (ms) \\",
        r"\hline",
    ]
    sup_pairs: list[tuple[str, str]] = []
    for part in selected_partitioners:
        pl_list = STC_PLANNERS if part in STRICT_CONNECTED_PARTITIONERS else ("dfs_stc", "tmstc_star")
        for pl in pl_list:
            sup_pairs.append((part, pl))
    sup_pairs.append(("rooted_tree_cover", "even_tree_cover"))

    for part, pl in sup_pairs:
        key = f"{part}|{pl}"
        if key not in summary_by_part_planner:
            continue
        st = summary_by_part_planner[key]
        n_tot = int(st["n"])
        n_val = int(st.get("valid_count", n_tot))
        val_rate = float(st.get("valid_rate", 1.0))
        val_str = f"{n_val}/{n_tot} ({100.0 * val_rate:.1f}%)"
        val_tex = f"{100.0 * val_rate:.1f}"
        conn_pct = 100.0 * float(st.get("partition_4_connected_rate", 1.0))
        p_ms = 1000.0 * st["partition_runtime_sec"]["median"]
        s_ms = 1000.0 * st["stc_runtime_sec"]["median"]
        tot_ms = 1000.0 * st["runtime_sec"]["median"]
        p_tex = part.replace("_", r"\_")
        m_tex = pl.replace("_", r"\_")
        if val_rate >= 0.999 and "workload_std_dev" in st:
            l_std = _fmt_opt_median(st, "workload_std_dev", ".2f")
            l_mm = _fmt_opt_median(st, "workload_max_min_ratio", ".3f")
            a_std_str = _fmt_opt_median(st, "assigned_cells_std_dev", ".2f")
            a_mm_str = _fmt_opt_median(st, "assigned_cells_max_min_ratio", ".3f")
            if a_std_str == "-":
                a_std_str = "--"
            if a_mm_str == "-":
                a_mm_str = "--"
            t90_med = st["turns_90_total"]["median"]
            t180_med = st["turns_180_total"]["median"]
            sup_md.append(
                f"| {part} | {pl} | {val_str} | {conn_pct:.1f} | {l_std} | {l_mm} | "
                f"{a_std_str} | {a_mm_str} | {t90_med:.1f} | {t180_med:.1f} | "
                f"{p_ms:.2f} | {s_ms:.2f} | {tot_ms:.2f} |"
            )
            sup_tex.append(
                f"{p_tex} & {m_tex} & {val_tex} & {conn_pct:.1f} & {l_std} & {l_mm} & "
                f"{a_std_str} & {a_mm_str} & {t90_med:.1f} & {t180_med:.1f} & "
                f"{p_ms:.2f} & {s_ms:.2f} & {tot_ms:.2f} \\\\"
            )
        else:
            sup_md.append(
                f"| {part} | {pl} | {val_str} | {conn_pct:.1f} | Invalid (<100% cov) | "
                f"-- | -- | -- | -- | -- | {p_ms:.2f} | {s_ms:.2f} | {tot_ms:.2f} |"
            )
            sup_tex.append(
                f"{p_tex} & {m_tex} & {val_tex} & {conn_pct:.1f} & "
                f"\\multicolumn{{6}}{{c}}{{Invalid ($<$100\\% cov)}} & {p_ms:.2f} & {s_ms:.2f} & {tot_ms:.2f} \\\\"
            )
    sup_tex.extend([r"\hline", r"\end{tabular}"])
    (tables_dir / "stc_workload_runtime_breakdown.md").write_text(
        "\n".join(sup_md) + "\n", encoding="utf-8"
    )
    (tables_dir / "stc_workload_runtime_breakdown.tex").write_text(
        "\n".join(sup_tex) + "\n", encoding="utf-8"
    )

    if wilcoxon_results:
        (tables_dir / "stc_wilcoxon_tests.md").write_text(
            format_wilcoxon_markdown(wilcoxon_results) + "\n", encoding="utf-8"
        )
        (tables_dir / "stc_wilcoxon_tests.tex").write_text(
            format_wilcoxon_latex(wilcoxon_results) + "\n", encoding="utf-8"
        )

    k_vals = sorted({int(r["k"]) for r in rows})
    colors = ["crimson", "royalblue", "mediumpurple", "goldenrod", "seagreen"]

    n_rows_turns = len(connected_parts)
    fig, axes = plt.subplots(
        n_rows_turns,
        len(maps),
        figsize=(4.4 * len(maps), 3.7 * n_rows_turns),
        dpi=150,
        squeeze=False,
    )
    for row_i, part in enumerate(connected_parts):
        for col_j, mname in enumerate(maps):
            ax = axes[row_i, col_j]
            for pl, col in zip(STC_PLANNERS, colors):
                meds, q25s, q75s = [], [], []
                for k in k_vals:
                    vals = [
                        float(r["total_turns"])
                        for r in rows
                        if r["map"] == mname
                        and int(r["k"]) == k
                        and r["partitioner"] == part
                        and r["planner"] == pl
                    ]
                    q25, med, q75 = np.percentile(vals, [25, 50, 75])
                    meds.append(med)
                    q25s.append(q25)
                    q75s.append(q75)
                ax.plot(k_vals, meds, marker="o", color=col, linewidth=1.8, label=pl)
                ax.fill_between(k_vals, q25s, q75s, color=col, alpha=0.12)
            ax.set_title(f"{mname} ({PARTITIONER_LABELS.get(part, part)})", fontsize=9.5, fontweight="bold")
            ax.set_xlabel("Number of robots (k)")
            ax.set_ylabel("Total turns")
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(fontsize=7.2)
    fig.suptitle(
        "Turn Reduction Ablation Across Maps (Member 1 DARP vs Member 3 Geodesic Voronoi)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "turns_vs_k.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=150)
    x_pl = np.arange(len(STC_PLANNERS) + 1)
    x_labels = list(STC_PLANNERS) + ["even_tree_cover"]
    width = 0.36
    if "darp" in connected_parts and "voronoi_geodesic" in connected_parts:
        darp_ms = [summary_by_part_planner[f"darp|{pl}"]["makespan"]["median"] for pl in STC_PLANNERS] + [0.0]
        vor_ms = [summary_by_part_planner[f"voronoi_geodesic|{pl}"]["makespan"]["median"] for pl in STC_PLANNERS] + [0.0]
        etc_ms = summary_by_part_planner["rooted_tree_cover|even_tree_cover"]["makespan"]["median"]

        darp_tr = [summary_by_part_planner[f"darp|{pl}"]["total_turns"]["median"] for pl in STC_PLANNERS] + [0.0]
        vor_tr = [summary_by_part_planner[f"voronoi_geodesic|{pl}"]["total_turns"]["median"] for pl in STC_PLANNERS] + [0.0]
        etc_tr = summary_by_part_planner["rooted_tree_cover|even_tree_cover"]["total_turns"]["median"]

        ax1.bar(x_pl[:-1] - width / 2, darp_ms[:-1], width=width, color="#2563eb", label="DARP (Mem 1)")
        ax1.bar(x_pl[:-1] + width / 2, vor_ms[:-1], width=width, color="#f59e0b", label="Voronoi Geodesic (Mem 3)")
        ax1.bar(x_pl[-1], etc_ms, width=width, color="#64748b", label="Even Tree Cover")

        ax2.bar(x_pl[:-1] - width / 2, darp_tr[:-1], width=width, color="#10b981", label="DARP (Mem 1)")
        ax2.bar(x_pl[:-1] + width / 2, vor_tr[:-1], width=width, color="#f97316", label="Voronoi Geodesic (Mem 3)")
        ax2.bar(x_pl[-1], etc_tr, width=width, color="#64748b", label="Even Tree Cover")
    else:
        p0 = connected_parts[0]
        ms_vals = [summary_by_part_planner[f"{p0}|{pl}"]["makespan"]["median"] for pl in STC_PLANNERS] + [
            summary_by_part_planner["rooted_tree_cover|even_tree_cover"]["makespan"]["median"]
        ]
        tr_vals = [summary_by_part_planner[f"{p0}|{pl}"]["total_turns"]["median"] for pl in STC_PLANNERS] + [
            summary_by_part_planner["rooted_tree_cover|even_tree_cover"]["total_turns"]["median"]
        ]
        ax1.bar(x_pl, ms_vals, width=0.55, color="#2563eb", label=p0)
        ax2.bar(x_pl, tr_vals, width=0.55, color="#10b981", label=p0)

    ax1.set_xticks(x_pl)
    ax1.set_xticklabels(x_labels, rotation=20, ha="right")
    ax1.set_ylabel("Median Makespan (steps)")
    ax1.set_title("Makespan: DARP vs Geodesic Voronoi Across STC Planners")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.2)

    ax2.set_xticks(x_pl)
    ax2.set_xticklabels(x_labels, rotation=20, ha="right")
    ax2.set_ylabel("Median Total Turns")
    ax2.set_title("Total Turns: DARP vs Geodesic Voronoi Across STC Planners")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.2)

    fig2.tight_layout()
    fig2.savefig(figures_dir / "stc_metrics_comparison.png", bbox_inches="tight", dpi=150)
    plt.close(fig2)

    ncols_mk = min(4, len(maps))
    nrows_mk = (len(maps) + ncols_mk - 1) // ncols_mk
    fig_mk, axes_mk_grid = plt.subplots(
        nrows_mk, ncols_mk, figsize=(4.4 * ncols_mk, 3.9 * nrows_mk), dpi=150, squeeze=False
    )
    axes_mk = list(axes_mk_grid.ravel())
    part_styles: dict[str, tuple[str, str, str]] = {
        "darp": ("#2563eb", "o", "DARP + TMSTC*"),
        "voronoi_geodesic": ("#10b981", "s", "Voronoi Geodesic + TMSTC*"),
        "kmeans_connected": ("#06b6d4", "v", "Connected k-means + TMSTC*"),
        "rooted_tree_cover": ("#7c3aed", "x", "Even Tree Cover"),
    }
    valid_mk_pairs = [
        (p, "tmstc_star")
        for p in selected_partitioners
        if summary_by_part_planner.get(f"{p}|tmstc_star", {}).get("valid_rate", 0.0) >= 0.999
    ] + [("rooted_tree_cover", "even_tree_cover")]
    for ax, mname in zip(axes_mk, maps):
        for part, pl in valid_mk_pairs:
            col, mk, lbl = part_styles.get(part, ("black", "o", part))
            meds, q25s, q75s = [], [], []
            for k in k_vals:
                vals = [
                    float(r["makespan"])
                    for r in rows
                    if r["map"] == mname
                    and int(r["k"]) == k
                    and r["partitioner"] == part
                    and r["planner"] == pl
                    and float(r["coverage_pct"]) >= FULL_COVERAGE_EPS
                ]
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                meds.append(med)
                q25s.append(q25)
                q75s.append(q75)
            ax.plot(k_vals, meds, marker=mk, color=col, linewidth=1.8, label=lbl)
            ax.fill_between(k_vals, q25s, q75s, color=col, alpha=0.11)
        lb_meds = [
            float(
                np.median(
                    [
                        float(r["lb_makespan_closed"])
                        for r in rows
                        if r["map"] == mname
                        and int(r["k"]) == k
                        and r["partitioner"] == connected_parts[0]
                        and r["planner"] == "tmstc_star"
                    ]
                )
            )
            for k in k_vals
        ]
        ax.plot(k_vals, lb_meds, "k--", linewidth=1.4, label="Closed-Tour Lower Bound")
        ax.set_title(mname, fontsize=10, fontweight="bold")
        ax.set_xlabel("Number of robots (k)")
        ax.set_ylabel("Makespan (steps)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=7.0)
    for ax in axes_mk[len(maps):]:
        ax.set_visible(False)
    fig_mk.suptitle(
        "Makespan vs k: 100%-Valid Partitioners with TMSTC* vs Tree Cover",
        fontsize=12,
        fontweight="bold",
    )
    fig_mk.tight_layout()
    fig_mk.savefig(figures_dir / "partitioner_comparison_makespan_vs_k.png", bbox_inches="tight", dpi=150)
    plt.close(fig_mk)

    bar_entries: list[tuple[str, str, str]] = [
        (p, "tmstc_star", p) for p in selected_partitioners
    ] + [("rooted_tree_cover", "even_tree_cover", "even_tree_cover")]
    bar_labels = [lbl for _, _, lbl in bar_entries]
    valid_vals = [
        100.0 * float(summary_by_part_planner[f"{p}|{pl}"]["valid_rate"])
        for p, pl, _ in bar_entries
    ]
    cov_vals = [
        float(summary_by_part_planner[f"{p}|{pl}"]["coverage_pct"]["mean"])
        for p, pl, _ in bar_entries
    ]
    valid_bal_entries = [
        (p, pl, lbl)
        for p, pl, lbl in bar_entries
        if summary_by_part_planner[f"{p}|{pl}"]["valid_rate"] >= 0.999
        and "workload_balance_ratio" in summary_by_part_planner[f"{p}|{pl}"]
    ]
    bal_labels = [lbl for _, _, lbl in valid_bal_entries]
    bal_vals = [
        float(summary_by_part_planner[f"{p}|{pl}"]["workload_balance_ratio"]["median"])
        for p, pl, _ in valid_bal_entries
    ]
    part_ms_vals = [
        1000.0 * float(summary_by_part_planner[f"{p}|{pl}"]["partition_runtime_sec"]["median"])
        for p, pl, _ in bar_entries
    ]
    stc_ms_vals = [
        1000.0 * float(summary_by_part_planner[f"{p}|{pl}"]["stc_runtime_sec"]["median"])
        for p, pl, _ in bar_entries
    ]

    fig_cb, (ax_c1, ax_c2, ax_c3) = plt.subplots(1, 3, figsize=(16.0, 4.5), dpi=150)
    xb = np.arange(len(bar_labels))
    w_bar = 0.36
    ax_c1.bar(xb - w_bar / 2, valid_vals, w_bar, color="#2563eb", label="100%-Valid Runs (%)")
    ax_c1.bar(xb + w_bar / 2, cov_vals, w_bar, color="#10b981", label="Mean Coverage (%)")
    ax_c1.set_xticks(xb)
    ax_c1.set_xticklabels(bar_labels, rotation=20, ha="right", fontsize=8.5)
    ax_c1.set_ylim(0, 112)
    ax_c1.set_ylabel("Percentage (%)")
    ax_c1.set_title("Full-Coverage Validity & Area Coverage (TMSTC*)")
    ax_c1.grid(axis="y", linestyle=":", alpha=0.6)
    ax_c1.legend(fontsize=8)

    xb_bal = np.arange(len(bal_labels))
    bars_bal = ax_c2.bar(xb_bal, bal_vals, width=0.52, color="#f59e0b")
    ax_c2.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Ideal Balance = 1.0")
    for b, val in zip(bars_bal, bal_vals):
        ax_c2.text(b.get_x() + b.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax_c2.set_xticks(xb_bal)
    ax_c2.set_xticklabels(bal_labels, rotation=20, ha="right", fontsize=8.5)
    ax_c2.set_ylabel("Makespan / Mean Length (Lower = Better)")
    ax_c2.set_title("Workload Balance (100%-Valid Methods Only)")
    ax_c2.grid(axis="y", linestyle=":", alpha=0.6)
    ax_c2.legend(fontsize=8)

    ax_c3.bar(xb, part_ms_vals, width=0.52, color="#6366f1", label="Partition Time (ms)")
    ax_c3.bar(xb, stc_ms_vals, width=0.52, bottom=part_ms_vals, color="#0ea5e9", label="TMSTC* / Route Time (ms)")
    ax_c3.set_xticks(xb)
    ax_c3.set_xticklabels(bar_labels, rotation=20, ha="right", fontsize=8.5)
    ax_c3.set_ylabel("Median Runtime (ms)")
    ax_c3.set_title("Runtime Breakdown (Partition vs Routing)")
    ax_c3.grid(axis="y", linestyle=":", alpha=0.6)
    ax_c3.legend(fontsize=8)

    fig_cb.suptitle(
        "Cross-Partitioner Quality & Runtime Summary Under TMSTC*",
        fontsize=12.5,
        fontweight="bold",
    )
    fig_cb.tight_layout()
    fig_cb.savefig(figures_dir / "partitioner_connectivity_coverage_balance.png", bbox_inches="tight", dpi=150)
    plt.close(fig_cb)

    loaded_maps = load_benchmark_maps(benchmarks_dir)
    demo_map_name = "warehouse_24x24" if "warehouse_24x24" in loaded_maps else sorted(loaded_maps)[0]
    demo_grid = seal_unreachable_pockets(loaded_maps[demo_map_name])
    demo_starts = sample_robot_starts(demo_grid, k=4, seed=42, min_manhattan_separation=4)

    demo_planners = ["bfs_stc", "dfs_stc", "tmstc_star"]
    fig3, axes3 = plt.subplots(
        len(connected_parts),
        len(demo_planners),
        figsize=(15, 5.0 * len(connected_parts)),
        dpi=150,
        squeeze=False,
    )
    for r_idx, part in enumerate(connected_parts):
        d_assign, d_rt = _run_partitioner(part, demo_grid, demo_starts, seed=42)
        for c_idx, pl in enumerate(demo_planners):
            p_paths, p_metrics, _ = _execute_single_planner(
                pl, demo_grid, d_assign, demo_starts, d_rt, strict_connectivity=True
            )
            plot_coverage_paths(
                demo_grid,
                p_paths,
                demo_starts,
                assignment=d_assign,
                title=(
                    f"{PARTITIONER_LABELS.get(part, part)} + {pl}\n"
                    f"M={p_metrics.makespan}, L={p_metrics.total_length}, "
                    f"Bal={p_metrics.workload_balance_ratio:.2f}, Turns={p_metrics.total_turns}"
                ),
                ax=axes3[r_idx, c_idx],
            )
    fig3.suptitle(
        f"Coverage Trajectories on {demo_map_name} (k=4): DARP vs Geodesic Voronoi",
        fontsize=12.5,
        fontweight="bold",
    )
    fig3.tight_layout()
    fig3.savefig(figures_dir / "stc_vs_tmstc_paths_demo.png", bbox_inches="tight", dpi=150)
    plt.close(fig3)

    maze_name = "maze_24x24" if "maze_24x24" in loaded_maps else sorted(loaded_maps)[0]
    maze_grid = seal_unreachable_pockets(loaded_maps[maze_name])
    maze_starts = sample_robot_starts(maze_grid, k=4, seed=42, min_manhattan_separation=4)
    fig4, axes4 = plt.subplots(
        1, len(selected_partitioners), figsize=(4.8 * len(selected_partitioners), 5.0), dpi=150
    )
    if len(selected_partitioners) == 1:
        axes4 = [axes4]
    for ax, part in zip(axes4, selected_partitioners):
        m_assign, m_rt = _run_partitioner(part, maze_grid, maze_starts, seed=42)
        strict = part in STRICT_CONNECTED_PARTITIONERS
        m_paths, m_metrics, m_extra = _execute_single_planner(
            "tmstc_star", maze_grid, m_assign, maze_starts, m_rt, strict_connectivity=strict
        )
        panel_title = (
            f"{PARTITIONER_LABELS.get(part, part)}\n"
            f"conn={m_extra['partition_4_connected']}, cov={m_metrics.coverage_pct:.1f}%, "
            f"M={m_metrics.makespan}, Bal={m_metrics.workload_balance_ratio:.2f}, T={m_metrics.total_turns}"
            if m_metrics.coverage_pct >= FULL_COVERAGE_EPS
            else f"{PARTITIONER_LABELS.get(part, part)}\n"
            f"conn={m_extra['partition_4_connected']}, cov={m_metrics.coverage_pct:.1f}%, INVALID (<100% cov)"
        )
        plot_coverage_paths(
            maze_grid,
            m_paths,
            maze_starts,
            assignment=m_assign,
            title=panel_title,
            ax=ax,
        )
    fig4.suptitle(
        f"Partitioner Comparison Under TMSTC* on {maze_name} (k=4)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig4.tight_layout()
    fig4.savefig(figures_dir / "partitioner_4way_paths_demo.png", bbox_inches="tight", dpi=150)
    plt.close(fig4)


def run_coverage_analysis(
    benchmarks_dir: Path,
    output_dir: Path,
    k_values: list[int],
    runs: int,
    base_seed: int,
    partitioners: Sequence[str] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"

    selected_partitioners = (
        list(partitioners) if partitioners is not None else list(PARTITIONERS)
    )
    if not selected_partitioners:
        raise ValueError("partitioners must be non-empty")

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

                for part_name in selected_partitioners:
                    assignment, part_rt = _run_partitioner(part_name, grid, starts, seed=seed)
                    strict = part_name in STRICT_CONNECTED_PARTITIONERS
                    for planner_name in STC_PLANNERS:
                        _, metrics, extra_metrics = _execute_single_planner(
                            planner_name,
                            grid,
                            assignment,
                            starts,
                            part_rt,
                            strict_connectivity=strict,
                            measure_memory=(run_idx == 0),
                        )
                        m_dict = metrics.to_dict()
                        rows.append(
                            {
                                "map": map_name,
                                "height": int(grid.shape[0]),
                                "width": int(grid.shape[1]),
                                "k": k,
                                "run": run_idx,
                                "seed": seed,
                                "partitioner": part_name,
                                "planner": planner_name,
                                **m_dict,
                                **extra_metrics,
                            }
                        )

                _, etc_metrics, etc_extra = _execute_single_planner(
                    "even_tree_cover",
                    grid,
                    np.full(grid.shape, -1, dtype=np.int32),
                    starts,
                    0.0,
                    strict_connectivity=False,
                    measure_memory=(run_idx == 0),
                )
                rows.append(
                    {
                        "map": map_name,
                        "height": int(grid.shape[0]),
                        "width": int(grid.shape[1]),
                        "k": k,
                        "run": run_idx,
                        "seed": seed,
                        "partitioner": "rooted_tree_cover",
                        "planner": "even_tree_cover",
                        **etc_metrics.to_dict(),
                        **etc_extra,
                    }
                )

    runs_csv = output_dir / "stc_runs.csv"
    with runs_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    tracked_metrics = (
        "makespan",
        "total_length",
        "workload_balance_ratio",
        "workload_std_dev",
        "workload_max_min_ratio",
        "assigned_cells_std_dev",
        "assigned_cells_max_min_ratio",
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
    )

    summary_by_part_planner: dict[str, Any] = {}
    for part in selected_partitioners:
        for pl in STC_PLANNERS:
            sub = [r for r in rows if r["partitioner"] == part and r["planner"] == pl]
            if sub:
                summary_by_part_planner[f"{part}|{pl}"] = _summarize_rows(sub, tracked_metrics)
    etc_sub = [r for r in rows if r["partitioner"] == "rooted_tree_cover" and r["planner"] == "even_tree_cover"]
    if etc_sub:
        summary_by_part_planner["rooted_tree_cover|even_tree_cover"] = _summarize_rows(etc_sub, tracked_metrics)

    summary_by_map_part_planner: dict[str, Any] = {}
    for mname in maps:
        for part in selected_partitioners:
            for pl in ("dfs_stc", "tmstc_star"):
                sub = [
                    r
                    for r in rows
                    if r["map"] == mname and r["partitioner"] == part and r["planner"] == pl
                ]
                if sub:
                    summary_by_map_part_planner[f"{mname}|{part}|{pl}"] = _summarize_rows(
                        sub, tracked_metrics
                    )
        sub_etc = [
            r
            for r in rows
            if r["map"] == mname
            and r["partitioner"] == "rooted_tree_cover"
            and r["planner"] == "even_tree_cover"
        ]
        if sub_etc:
            summary_by_map_part_planner[f"{mname}|rooted_tree_cover|even_tree_cover"] = (
                _summarize_rows(sub_etc, tracked_metrics)
            )

    primary_partitioner = (
        "darp" if "darp" in selected_partitioners else selected_partitioners[0]
    )
    summary_by_planner: dict[str, Any] = {}
    for pl in STC_PLANNERS:
        k_pp = f"{primary_partitioner}|{pl}"
        if k_pp in summary_by_part_planner:
            summary_by_planner[pl] = summary_by_part_planner[k_pp]
    if "rooted_tree_cover|even_tree_cover" in summary_by_part_planner:
        summary_by_planner["even_tree_cover"] = summary_by_part_planner[
            "rooted_tree_cover|even_tree_cover"
        ]

    candidate_comparisons: list[tuple[tuple[str, str], tuple[str, str], str]] = [
        (("darp", "tmstc_star"), ("darp", "bfs_stc"), "total_turns"),
        (("darp", "tmstc_star"), ("darp", "dfs_stc"), "total_turns"),
        (("darp", "tmstc_star"), ("darp", "spiral_stc"), "total_turns"),
        (("darp", "tmstc_star"), ("darp", "tmstc_greedy"), "total_turns"),
        (("darp", "tmstc_star"), ("darp", "dfs_stc"), "makespan"),
        (("darp", "tmstc_star"), ("darp", "dfs_stc"), "total_length"),
        (("voronoi_geodesic", "tmstc_star"), ("voronoi_geodesic", "bfs_stc"), "total_turns"),
        (("voronoi_geodesic", "tmstc_star"), ("voronoi_geodesic", "dfs_stc"), "total_turns"),
        (("voronoi_geodesic", "tmstc_star"), ("voronoi_geodesic", "spiral_stc"), "total_turns"),
        (("voronoi_geodesic", "tmstc_star"), ("voronoi_geodesic", "tmstc_greedy"), "total_turns"),
        (("kmeans_connected", "tmstc_star"), ("kmeans_connected", "bfs_stc"), "total_turns"),
        (("kmeans_connected", "tmstc_star"), ("kmeans_connected", "dfs_stc"), "total_turns"),
        (("kmeans_connected", "tmstc_star"), ("kmeans_connected", "spiral_stc"), "total_turns"),
        (("kmeans_connected", "tmstc_star"), ("kmeans_connected", "tmstc_greedy"), "total_turns"),
        (("darp", "tmstc_star"), ("voronoi_geodesic", "tmstc_star"), "makespan"),
        (("darp", "tmstc_star"), ("voronoi_geodesic", "tmstc_star"), "total_length"),
        (("darp", "tmstc_star"), ("voronoi_geodesic", "tmstc_star"), "workload_balance_ratio"),
        (("darp", "tmstc_star"), ("voronoi_geodesic", "tmstc_star"), "total_turns"),
        (("darp", "tmstc_star"), ("voronoi_geodesic", "tmstc_star"), "runtime_sec"),
        (("darp", "tmstc_star"), ("kmeans_connected", "tmstc_star"), "makespan"),
        (("darp", "tmstc_star"), ("kmeans_connected", "tmstc_star"), "total_length"),
        (("darp", "tmstc_star"), ("kmeans_connected", "tmstc_star"), "workload_balance_ratio"),
        (("darp", "tmstc_star"), ("kmeans_connected", "tmstc_star"), "total_turns"),
        (("darp", "tmstc_star"), ("kmeans_connected", "tmstc_star"), "runtime_sec"),
        (("voronoi_geodesic", "tmstc_star"), ("kmeans_connected", "tmstc_star"), "makespan"),
        (("voronoi_geodesic", "tmstc_star"), ("kmeans_connected", "tmstc_star"), "workload_balance_ratio"),
        (("voronoi_geodesic", "tmstc_star"), ("kmeans_connected", "tmstc_star"), "total_turns"),
        (("darp", "dfs_stc"), ("voronoi_geodesic", "dfs_stc"), "makespan"),
        (("darp", "dfs_stc"), ("voronoi_geodesic", "dfs_stc"), "workload_balance_ratio"),
        (("darp", "dfs_stc"), ("kmeans_connected", "dfs_stc"), "makespan"),
        (("darp", "dfs_stc"), ("kmeans_connected", "dfs_stc"), "workload_balance_ratio"),
        (("darp", "tmstc_star"), ("voronoi_euclidean", "tmstc_star"), "coverage_pct"),
        (("darp", "tmstc_star"), ("kmeans", "tmstc_star"), "coverage_pct"),
        (("darp", "tmstc_star"), ("rooted_tree_cover", "even_tree_cover"), "makespan"),
        (("darp", "tmstc_star"), ("rooted_tree_cover", "even_tree_cover"), "total_length"),
        (("darp", "tmstc_star"), ("rooted_tree_cover", "even_tree_cover"), "total_turns"),
        (("darp", "tmstc_star"), ("rooted_tree_cover", "even_tree_cover"), "overlap_pct"),
    ]

    valid_only_test_metrics = {
        "makespan",
        "total_length",
        "workload_balance_ratio",
        "total_turns",
        "overlap_pct",
    }
    valid_parts = set(selected_partitioners) | {"rooted_tree_cover"}
    wilcoxon_results = []
    for (part_a, plan_a), (part_b, plan_b), metric_name in candidate_comparisons:
        if part_a not in valid_parts or part_b not in valid_parts:
            continue
        st_a = summary_by_part_planner.get(f"{part_a}|{plan_a}", {})
        st_b = summary_by_part_planner.get(f"{part_b}|{plan_b}", {})
        if metric_name in valid_only_test_metrics and (
            st_a.get("valid_rate", 0.0) < 0.999 or st_b.get("valid_rate", 0.0) < 0.999
        ):
            continue
        lookup_b = {
            (r["map"], r["k"], r["run"]): float(r[metric_name])
            for r in rows
            if r["partitioner"] == part_b
            and r["planner"] == plan_b
            and r[metric_name] is not None
        }
        vals_a: list[float] = []
        vals_b: list[float] = []
        for r in rows:
            if (
                r["partitioner"] == part_a
                and r["planner"] == plan_a
                and r[metric_name] is not None
            ):
                key = (r["map"], r["k"], r["run"])
                if key in lookup_b:
                    vals_a.append(float(r[metric_name]))
                    vals_b.append(lookup_b[key])
        if vals_a:
            lbl_a = plan_a if part_a == "rooted_tree_cover" else f"{part_a}+{plan_a}"
            lbl_b = plan_b if part_b == "rooted_tree_cover" else f"{part_b}+{plan_b}"
            wilcoxon_results.append(
                wilcoxon_paired_test(
                    vals_a, vals_b, method_a=lbl_a, method_b=lbl_b, metric=metric_name
                )
            )
    holm_bonferroni_correction(wilcoxon_results)

    theory_summary = run_theory_verifications(tables_dir, figures_dir)
    scaling_summary = plot_stc_runtime_scaling(figures_dir)
    generate_coverage_figures_and_tables(
        rows,
        selected_partitioners,
        summary_by_part_planner,
        summary_by_map_part_planner,
        wilcoxon_results,
        benchmarks_dir,
        tables_dir,
        figures_dir,
    )

    payload = {
        "environment": _env_info(base_seed, runs, k_values, selected_partitioners),
        "maps": list(maps.keys()),
        "partitioners": selected_partitioners,
        "primary_partitioner": primary_partitioner,
        "planners": list(PLANNER_METHODS),
        "overall_by_planner": summary_by_planner,
        "overall_by_partitioner_planner": summary_by_part_planner,
        "overall_by_map_partitioner_planner": summary_by_map_part_planner,
        "wilcoxon_tests": [w.__dict__ for w in wilcoxon_results],
        "theory_verification": theory_summary,
        "runtime_scaling": scaling_summary,
    }
    (output_dir / "stc_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run STC, TMSTC*, and Min-Max Tree Cover Experiments Across Partitioners"
    )
    parser.add_argument("--benchmarks-dir", type=Path, default=PROJECT_ROOT / "benchmarks")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "results" / "coverage_analysis"
    )
    parser.add_argument("--k-values", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partitioners", nargs="+", default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.k_values = [2, 4, 8]
        args.runs = 5

    summary = run_coverage_analysis(
        benchmarks_dir=args.benchmarks_dir,
        output_dir=args.output_dir,
        k_values=args.k_values,
        runs=args.runs,
        base_seed=args.seed,
        partitioners=args.partitioners,
    )

    print(f"Coverage analysis complete. Results written to {args.output_dir}")
    pp = summary["overall_by_partitioner_planner"]
    for part in summary["partitioners"]:
        for pl in ("dfs_stc", "tmstc_star"):
            key = f"{part}|{pl}"
            if key not in pp:
                continue
            st = pp[key]
            if st.get("valid_rate", 0.0) >= 0.999 and "makespan" in st:
                print(
                    f"  - {part:18s} + {pl:12s}: makespan={st['makespan']['median']:.1f}, "
                    f"len={st['total_length']['median']:.1f}, "
                    f"turns={st['total_turns']['median']:.1f}, "
                    f"balance={st['workload_balance_ratio']['median']:.3f}, "
                    f"cov={st['coverage_pct']['mean']:.2f}%, "
                    f"conn={100.0 * st['partition_4_connected_rate']:.1f}%, "
                    f"time={1000.0 * st['runtime_sec']['median']:.2f}ms"
                )
            else:
                print(
                    f"  - {part:18s} + {pl:12s}: valid={st['valid_count']}/{st['n']} "
                    f"({100.0 * st['valid_rate']:.1f}%), Invalid (<100% cov), "
                    f"cov={st['coverage_pct']['mean']:.2f}%, "
                    f"conn={100.0 * st['partition_4_connected_rate']:.1f}%, "
                    f"time={1000.0 * st['runtime_sec']['median']:.2f}ms"
                )
    if "rooted_tree_cover|even_tree_cover" in pp:
        st = pp["rooted_tree_cover|even_tree_cover"]
        print(
            f"  - {'rooted_tree_cover':18s} + {'even_tree_cover':12s}: makespan={st['makespan']['median']:.1f}, "
            f"len={st['total_length']['median']:.1f}, "
            f"turns={st['total_turns']['median']:.1f}, "
            f"balance={st['workload_balance_ratio']['median']:.3f}, "
            f"cov={st['coverage_pct']['mean']:.2f}%, "
            f"time={1000.0 * st['runtime_sec']['median']:.2f}ms"
        )


if __name__ == "__main__":
    main()
