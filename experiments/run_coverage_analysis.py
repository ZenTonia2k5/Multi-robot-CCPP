"""
Automated experiment runner for STC, TMSTC*, and Min-Max Rooted Tree Cover.

Evaluates Member 2's coverage and tree-cover algorithms over seeded benchmark maps
partitioned by Member 1/3 methods, reusing Member 3's read-only evaluation and
statistical testing modules while logging supplementary workload and runtime splits.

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
from src.partitioning.baseline_voronoi import voronoi_partition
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


PLANNER_METHODS: tuple[str, ...] = (
    "bfs_stc",
    "dfs_stc",
    "spiral_stc",
    "tmstc_greedy",
    "tmstc_star",
    "even_tree_cover",
)


def _env_info(base_seed: int, runs: int, k_values: list[int]) -> dict[str, Any]:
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
    }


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
    measure_memory: bool = False,
) -> tuple[list[list[tuple[int, int]]], Any, dict[str, Any]]:
    if planner_name != "even_tree_cover":
        conn = check_partition_4_connectivity(grid, assignment, starts)
        assert conn.is_connected is True
        partition_4_connected = True
    else:
        partition_4_connected = True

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
            strict_connectivity=True,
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
            strict_connectivity=True,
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
            strict_connectivity=True,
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
            strict_connectivity=True,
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
            strict_connectivity=True,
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


def generate_coverage_figures_and_tables(
    rows: list[dict[str, Any]],
    summary_by_method: dict[str, Any],
    wilcoxon_results: list[Any],
    benchmarks_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    bfs_med_turns = summary_by_method["bfs_stc"]["total_turns"]["median"]
    dfs_med_turns = summary_by_method["dfs_stc"]["total_turns"]["median"]

    md_lines = [
        "| Planner | Coverage (%) | Overlap (%) | Makespan (Med [IQR]) | Total Length (Med) | Workload Balance | Total Turns (Med [IQR]) | Turn Red. vs BFS (%) | Conflicts | Runtime (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\hline",
        r"Planner & Cov. (\%) & Ov. (\%) & Makespan & Total Len & Balance & Turns (Med [IQR]) & Red. (\%) & Conf. & Time (ms) \\",
        r"\hline",
    ]

    for m in PLANNER_METHODS:
        if m not in summary_by_method:
            continue
        st = summary_by_method[m]
        cov = st["coverage_pct"]["mean"]
        ov = st["overlap_pct"]["median"]
        ms_med = st["makespan"]["median"]
        ms_iqr = st["makespan"]["iqr"]
        tl_med = st["total_length"]["median"]
        bal_med = st["workload_balance_ratio"]["median"]
        tr_med = st["total_turns"]["median"]
        tr_iqr = st["total_turns"]["iqr"]
        red_bfs = 100.0 * (bfs_med_turns - tr_med) / max(1.0, bfs_med_turns)
        conf_mean = st["remaining_conflicts"]["mean"]
        rt_ms = 1000.0 * st["runtime_sec"]["median"]
        red_dfs = 100.0 * (dfs_med_turns - tr_med) / max(1.0, dfs_med_turns)
        _ = red_dfs

        md_lines.append(
            f"| {m} | {cov:.2f} | {ov:.2f} | {ms_med:.1f} [{ms_iqr:.1f}] | "
            f"{tl_med:.1f} | {bal_med:.3f} | {tr_med:.1f} [{tr_iqr:.1f}] | "
            f"{red_bfs:.1f} | {conf_mean:.2f} | {rt_ms:.2f} |"
        )
        m_tex = m.replace("_", r"\_")
        tex_lines.append(
            f"{m_tex} & {cov:.2f} & {ov:.2f} & {ms_med:.1f} [{ms_iqr:.1f}] & "
            f"{tl_med:.1f} & {bal_med:.3f} & {tr_med:.1f} [{tr_iqr:.1f}] & "
            f"{red_bfs:.1f} & {conf_mean:.2f} & {rt_ms:.2f} \\\\"
        )

    tex_lines.extend([r"\hline", r"\end{tabular}"])
    (tables_dir / "stc_metrics_summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    (tables_dir / "stc_metrics_summary.tex").write_text(
        "\n".join(tex_lines) + "\n", encoding="utf-8"
    )

    sup_md = [
        "| Planner | 4-Conn (%) | Len Std (Med) | Len Max/Min (Med) | Area Std (Med) | Area Max/Min (Med) | 90-deg Turns (Med) | 180-deg Turns (Med) | Part. Time (ms) | STC/Route Time (ms) | Total Time (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    sup_tex = [
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\hline",
        r"Planner & 4-Conn (\%) & Len Std & Len Max/Min & Area Std & Area Max/Min & 90-deg & 180-deg & Part. (ms) & STC (ms) & Total (ms) \\",
        r"\hline",
    ]
    for m in PLANNER_METHODS:
        if m not in summary_by_method:
            continue
        st = summary_by_method[m]
        conn_pct = 100.0 * float(st.get("partition_4_connected_rate", 1.0))
        l_std = st["workload_std_dev"]["median"]
        l_mm = st["workload_max_min_ratio"]["median"]
        a_std_str = (
            f"{st['assigned_cells_std_dev']['median']:.2f}"
            if "assigned_cells_std_dev" in st
            else "-"
        )
        a_mm_str = (
            f"{st['assigned_cells_max_min_ratio']['median']:.3f}"
            if "assigned_cells_max_min_ratio" in st
            else "-"
        )
        t90_med = st["turns_90_total"]["median"]
        t180_med = st["turns_180_total"]["median"]
        p_ms = 1000.0 * st["partition_runtime_sec"]["median"]
        s_ms = 1000.0 * st["stc_runtime_sec"]["median"]
        tot_ms = 1000.0 * st["runtime_sec"]["median"]
        sup_md.append(
            f"| {m} | {conn_pct:.1f} | {l_std:.2f} | {l_mm:.3f} | "
            f"{a_std_str} | {a_mm_str} | {t90_med:.1f} | {t180_med:.1f} | "
            f"{p_ms:.2f} | {s_ms:.2f} | {tot_ms:.2f} |"
        )
        m_tex = m.replace("_", r"\_")
        sup_tex.append(
            f"{m_tex} & {conn_pct:.1f} & {l_std:.2f} & {l_mm:.3f} & "
            f"{a_std_str} & {a_mm_str} & {t90_med:.1f} & {t180_med:.1f} & "
            f"{p_ms:.2f} & {s_ms:.2f} & {tot_ms:.2f} \\\\"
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

    maps = sorted({str(r["map"]) for r in rows})
    k_vals = sorted({int(r["k"]) for r in rows})
    stc_planners = ["bfs_stc", "dfs_stc", "spiral_stc", "tmstc_greedy", "tmstc_star"]
    colors = ["crimson", "royalblue", "mediumpurple", "goldenrod", "seagreen"]

    fig, axes = plt.subplots(1, len(maps), figsize=(4.4 * len(maps), 4.0), dpi=150, sharey=False)
    if len(maps) == 1:
        axes = [axes]
    for ax, mname in zip(axes, maps):
        for pl, col in zip(stc_planners, colors):
            meds, q25s, q75s = [], [], []
            for k in k_vals:
                vals = [
                    float(r["total_turns"])
                    for r in rows
                    if r["map"] == mname and int(r["k"]) == k and r["planner"] == pl
                ]
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                meds.append(med)
                q25s.append(q25)
                q75s.append(q75)
            ax.plot(k_vals, meds, marker="o", color=col, linewidth=1.8, label=pl)
            ax.fill_between(k_vals, q25s, q75s, color=col, alpha=0.12)
        ax.set_title(mname, fontsize=10, fontweight="bold")
        ax.set_xlabel("Number of robots (k)")
        ax.set_ylabel("Total turns")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=7.5)
    fig.suptitle("Turn Reduction Ablation Across Maps (STC Variants vs TMSTC*)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "turns_vs_k.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    present_methods = [m for m in PLANNER_METHODS if m in summary_by_method]
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=150)
    x = np.arange(len(present_methods))
    ms_vals = [summary_by_method[m]["makespan"]["median"] for m in present_methods]
    tr_vals = [summary_by_method[m]["total_turns"]["median"] for m in present_methods]

    ax1.bar(x, ms_vals, width=0.55, color="royalblue")
    ax1.set_xticks(x)
    ax1.set_xticklabels(present_methods, rotation=20, ha="right")
    ax1.set_ylabel("Median Makespan (steps)")
    ax1.set_title("Makespan Comparison (Partition+STC vs Tree Cover)")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    ax2.bar(x, tr_vals, width=0.55, color="seagreen")
    ax2.set_xticks(x)
    ax2.set_xticklabels(present_methods, rotation=20, ha="right")
    ax2.set_ylabel("Median Total Turns")
    ax2.set_title("Total Turns Comparison Across Planners")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    fig2.tight_layout()
    fig2.savefig(figures_dir / "stc_metrics_comparison.png", bbox_inches="tight", dpi=150)
    plt.close(fig2)

    loaded_maps = load_benchmark_maps(benchmarks_dir)
    demo_map_name = "warehouse_24x24" if "warehouse_24x24" in loaded_maps else sorted(loaded_maps)[0]
    demo_grid = seal_unreachable_pockets(loaded_maps[demo_map_name])
    demo_starts = sample_robot_starts(demo_grid, k=4, seed=42, min_manhattan_separation=4)
    demo_part = voronoi_partition(demo_grid, demo_starts, metric="geodesic")

    demo_planners = ["bfs_stc", "dfs_stc", "tmstc_star"]
    fig3, axes3 = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    for ax, pl in zip(axes3, demo_planners):
        p_paths, p_metrics, _ = _execute_single_planner(
            pl, demo_grid, demo_part.assignment, demo_starts, demo_part.runtime_sec
        )
        plot_coverage_paths(
            demo_grid,
            p_paths,
            demo_starts,
            assignment=demo_part.assignment,
            title=f"{pl}\nM={p_metrics.makespan}, L={p_metrics.total_length}, Turns={p_metrics.total_turns}",
            ax=ax,
        )
    fig3.suptitle(f"Coverage Trajectories on {demo_map_name} (k=4)", fontsize=12, fontweight="bold")
    fig3.tight_layout()
    fig3.savefig(figures_dir / "stc_vs_tmstc_paths_demo.png", bbox_inches="tight", dpi=150)
    plt.close(fig3)


def run_coverage_analysis(
    benchmarks_dir: Path,
    output_dir: Path,
    k_values: list[int],
    runs: int,
    base_seed: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"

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
                part = voronoi_partition(grid, starts, metric="geodesic")

                for planner_name in PLANNER_METHODS:
                    _, metrics, extra_metrics = _execute_single_planner(
                        planner_name,
                        grid,
                        part.assignment,
                        starts,
                        part.runtime_sec,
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
                            "partitioner": "voronoi_geodesic" if planner_name != "even_tree_cover" else "rooted_tree_cover",
                            "planner": planner_name,
                            **m_dict,
                            **extra_metrics,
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

    summary_by_method: dict[str, Any] = {}
    for pl in PLANNER_METHODS:
        sub = [r for r in rows if r["planner"] == pl]
        entry: dict[str, Any] = {
            "n": len(sub),
            "partition_4_connected_rate": float(
                np.mean([1.0 if r["partition_4_connected"] else 0.0 for r in sub])
            ),
        }
        for mname in tracked_metrics:
            vals = [float(r[mname]) for r in sub if r[mname] is not None]
            if vals:
                entry[mname] = summarize_distribution(vals).__dict__
        summary_by_method[pl] = entry

    comparisons = [
        ("tmstc_star", "bfs_stc", "total_turns"),
        ("tmstc_star", "dfs_stc", "total_turns"),
        ("tmstc_star", "spiral_stc", "total_turns"),
        ("tmstc_star", "tmstc_greedy", "total_turns"),
        ("tmstc_star", "dfs_stc", "makespan"),
        ("tmstc_star", "dfs_stc", "total_length"),
        ("tmstc_star", "even_tree_cover", "makespan"),
        ("tmstc_star", "even_tree_cover", "total_length"),
        ("tmstc_star", "even_tree_cover", "total_turns"),
        ("tmstc_star", "even_tree_cover", "workload_balance_ratio"),
    ]

    wilcoxon_results = []
    for m_a, m_b, metric_name in comparisons:
        lookup_b = {
            (r["map"], r["k"], r["run"]): float(r[metric_name])
            for r in rows
            if r["planner"] == m_b and r[metric_name] is not None
        }
        vals_a: list[float] = []
        vals_b: list[float] = []
        for r in rows:
            if r["planner"] == m_a and r[metric_name] is not None:
                key = (r["map"], r["k"], r["run"])
                if key in lookup_b:
                    vals_a.append(float(r[metric_name]))
                    vals_b.append(lookup_b[key])
        if vals_a:
            wilcoxon_results.append(
                wilcoxon_paired_test(
                    vals_a, vals_b, method_a=m_a, method_b=m_b, metric=metric_name
                )
            )
    holm_bonferroni_correction(wilcoxon_results)

    theory_summary = run_theory_verifications(tables_dir, figures_dir)
    scaling_summary = plot_stc_runtime_scaling(figures_dir)
    generate_coverage_figures_and_tables(
        rows,
        summary_by_method,
        wilcoxon_results,
        benchmarks_dir,
        tables_dir,
        figures_dir,
    )

    payload = {
        "environment": _env_info(base_seed, runs, k_values),
        "maps": list(maps.keys()),
        "planners": list(PLANNER_METHODS),
        "overall_by_planner": summary_by_method,
        "wilcoxon_tests": [w.__dict__ for w in wilcoxon_results],
        "theory_verification": theory_summary,
        "runtime_scaling": scaling_summary,
    }
    (output_dir / "stc_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STC, TMSTC*, and Min-Max Tree Cover Experiments")
    parser.add_argument("--benchmarks-dir", type=Path, default=PROJECT_ROOT / "benchmarks")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "coverage_analysis")
    parser.add_argument("--k-values", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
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
    )

    print(f"Coverage analysis complete. Results written to {args.output_dir}")
    for pl, st in summary["overall_by_planner"].items():
        print(
            f"  - {pl:16s}: makespan={st['makespan']['median']:.1f}, "
            f"len={st['total_length']['median']:.1f}, "
            f"turns={st['total_turns']['median']:.1f}, "
            f"balance={st['workload_balance_ratio']['median']:.3f}, "
            f"cov={st['coverage_pct']['mean']:.2f}%, "
            f"time={1000.0 * st['runtime_sec']['median']:.2f}ms"
        )


if __name__ == "__main__":
    main()
