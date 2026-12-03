"""
Generate summary tables (Markdown & LaTeX) and figures from benchmark results.

Reads outputs created by `experiments/run_benchmarks.py` and writes:
- `results/tables/summary_table.md` & `.tex`
- `results/tables/wilcoxon_table.md` & `.tex`
- `results/tables/small_mip_gap_table.md` & `.tex`
- `results/figures/makespan_vs_k.png`
- `results/figures/optimality_gap_vs_k.png`
- `results/figures/coverage_and_balance.png`
- `results/figures/partition_comparison_demo.png`
- `results/figures/runtime_scaling_loglog.png`

Usage:
    python experiments/plot_results.py

Owned by Member 3.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.pipeline import run_ccpp_pipeline
from src.evaluation.statistical_tests import (
    HypothesisTestResult,
    format_wilcoxon_latex,
    format_wilcoxon_markdown,
)
from src.utils.map_loader import load_benchmark_maps, sample_robot_starts, seal_unreachable_pockets
from src.visualization.visualizer import plot_coverage_paths, plot_partition


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def generate_summary_tables(summary: dict[str, Any], tables_dir: Path) -> None:
    """Write overall and per-map Markdown and LaTeX summary tables."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    overall = summary["overall_by_method"]

    md_lines = [
        "| Method | Conn. (%) | Coverage (%) | Makespan (Med [IQR]) | Total Len (Med) | Turns (Med) | Balance Ratio | Opt. Gap (%) | Runtime (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\hline",
        r"Method & Conn. (\%) & Cov. (\%) & Makespan (Med [IQR]) & Total Len & Turns & Balance & Gap (\%) & Time (ms) \\",
        r"\hline",
    ]

    for method, st in overall.items():
        conn = 100.0 * st["connected_rate"]
        cov = st["coverage_pct"]["mean"]
        ms_med = st["makespan"]["median"]
        ms_iqr = st["makespan"]["iqr"]
        tl_med = st["total_length"]["median"]
        turns_med = st["total_turns"]["median"]
        bal_med = st["workload_balance_ratio"]["median"]
        gap_med = st.get("optimality_gap_pct", {}).get("median", float("nan"))
        rt_ms = 1000.0 * st["runtime_sec"]["median"]

        md_lines.append(
            f"| {method} | {conn:.1f} | {cov:.2f} | {ms_med:.1f} [{ms_iqr:.1f}] | "
            f"{tl_med:.1f} | {turns_med:.1f} | {bal_med:.3f} | {gap_med:.2f} | {rt_ms:.2f} |"
        )
        m_tex = method.replace("_", r"\_")
        tex_lines.append(
            f"{m_tex} & {conn:.1f} & {cov:.2f} & {ms_med:.1f} [{ms_iqr:.1f}] & "
            f"{tl_med:.1f} & {turns_med:.1f} & {bal_med:.3f} & {gap_med:.2f} & {rt_ms:.2f} \\\\"
        )

    tex_lines.extend([r"\hline", r"\end{tabular}"])
    (tables_dir / "summary_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (tables_dir / "summary_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # Wilcoxon table
    wilcoxon_objs = [HypothesisTestResult(**w) for w in summary.get("wilcoxon_tests", [])]
    if wilcoxon_objs:
        (tables_dir / "wilcoxon_table.md").write_text(
            format_wilcoxon_markdown(wilcoxon_objs) + "\n", encoding="utf-8"
        )
        (tables_dir / "wilcoxon_table.tex").write_text(
            format_wilcoxon_latex(wilcoxon_objs) + "\n", encoding="utf-8"
        )


def generate_small_mip_table(small_csv: Path, tables_dir: Path) -> None:
    """Summarize small-instance MILP lower bound & optimality gap into Markdown and LaTeX."""
    if not small_csv.exists():
        return
    rows = _load_csv_rows(small_csv)
    if not rows:
        return

    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in rows:
        grouped.setdefault((r["map"], r["method"]), []).append(r)

    md_lines = [
        "| Map | Method | Mean Makespan | Mean Analytical LB | Mean MILP LB | Mean Gap vs Best LB (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        r"Map & Method & Makespan & Analytical LB & MILP LB & Gap (\%) \\",
        r"\hline",
    ]
    for (mname, method), grp in sorted(grouped.items()):
        ms = float(np.mean([float(x["makespan"]) for x in grp]))
        lb_a = float(np.mean([float(x["lb_makespan_open"]) for x in grp]))
        mip_vals = [float(x["lb_mip_open"]) for x in grp if x["lb_mip_open"] not in ("", "None")]
        lb_m = float(np.mean(mip_vals)) if mip_vals else float("nan")
        gaps = [float(x["optimality_gap_pct"]) for x in grp if x["optimality_gap_pct"] not in ("", "None")]
        gap_mean = float(np.mean(gaps)) if gaps else float("nan")
        md_lines.append(
            f"| {mname} | {method} | {ms:.2f} | {lb_a:.2f} | {lb_m:.2f} | {gap_mean:.2f} |"
        )
        tex_lines.append(
            f"{mname.replace('_', r'\_')} & {method.replace('_', r'\_')} & "
            f"{ms:.2f} & {lb_a:.2f} & {lb_m:.2f} & {gap_mean:.2f} \\\\"
        )
    tex_lines.extend([r"\hline", r"\end{tabular}"])
    (tables_dir / "small_mip_gap_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (tables_dir / "small_mip_gap_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def plot_makespan_and_gap(runs_csv: Path, figures_dir: Path) -> None:
    """Plot makespan vs k (with lower bound) and optimality gap vs k across maps."""
    rows = _load_csv_rows(runs_csv)
    if not rows:
        return
    maps = sorted({r["map"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    k_vals = sorted({int(r["k"]) for r in rows})

    n_maps = len(maps)
    fig, axes = plt.subplots(1, n_maps, figsize=(4.5 * n_maps, 4.0), dpi=150, sharey=False)
    if n_maps == 1:
        axes = [axes]

    for ax, mname in zip(axes, maps):
        for method in methods:
            meds, q25s, q75s = [], [], []
            for k in k_vals:
                vals = [
                    float(r["makespan"])
                    for r in rows
                    if r["map"] == mname and int(r["k"]) == k and r["method"] == method
                ]
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                meds.append(med)
                q25s.append(q25)
                q75s.append(q75)
            line, = ax.plot(k_vals, meds, marker="o", linewidth=1.8, label=method)
            ax.fill_between(k_vals, q25s, q75s, color=line.get_color(), alpha=0.15)

        lb_meds = [
            float(
                np.median(
                    [
                        float(r["lb_makespan_open"])
                        for r in rows
                        if r["map"] == mname and int(r["k"]) == k
                    ]
                )
            )
            for k in k_vals
        ]
        ax.plot(k_vals, lb_meds, "k--", linewidth=1.4, label="Lower Bound")
        ax.set_title(mname, fontsize=10, fontweight="bold")
        ax.set_xlabel("Number of robots (k)")
        ax.set_ylabel("Makespan (steps)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=7.5)

    fig.suptitle("Multi-Robot CCPP Makespan vs. Lower Bound", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "makespan_vs_k.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    # Optimality gap figure
    fig2, axes2 = plt.subplots(1, n_maps, figsize=(4.5 * n_maps, 4.0), dpi=150, sharey=True)
    if n_maps == 1:
        axes2 = [axes2]

    for ax, mname in zip(axes2, maps):
        for method in methods:
            meds, q25s, q75s = [], [], []
            for k in k_vals:
                vals = [
                    float(r["optimality_gap_pct"])
                    for r in rows
                    if r["map"] == mname
                    and int(r["k"]) == k
                    and r["method"] == method
                    and r["optimality_gap_pct"] not in ("", "None")
                ]
                if vals:
                    q25, med, q75 = np.percentile(vals, [25, 50, 75])
                else:
                    q25 = med = q75 = np.nan
                meds.append(med)
                q25s.append(q25)
                q75s.append(q75)
            line, = ax.plot(k_vals, meds, marker="s", linewidth=1.8, label=method)
            ax.fill_between(k_vals, q25s, q75s, color=line.get_color(), alpha=0.15)
        ax.set_title(mname, fontsize=10, fontweight="bold")
        ax.set_xlabel("Number of robots (k)")
        ax.set_ylabel("Optimality Gap (%)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=7.5)

    fig2.suptitle("Optimality Gap vs. Analytical Lower Bound", fontsize=12, fontweight="bold")
    fig2.tight_layout()
    fig2.savefig(figures_dir / "optimality_gap_vs_k.png", bbox_inches="tight", dpi=150)
    plt.close(fig2)


def plot_coverage_and_balance(summary: dict[str, Any], figures_dir: Path) -> None:
    """Bar chart comparing connectivity rate, coverage %, and workload balance."""
    overall = summary["overall_by_method"]
    methods = list(overall.keys())
    conn = [100.0 * overall[m]["connected_rate"] for m in methods]
    cov = [overall[m]["coverage_pct"]["mean"] for m in methods]
    bal = [overall[m]["workload_balance_ratio"]["median"] for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    x = np.arange(len(methods))
    width = 0.35

    ax1.bar(x - width / 2, conn, width, label="Connected Partition (%)", color="#2563eb")
    ax1.bar(x + width / 2, cov, width, label="Coverage (%)", color="#10b981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=15, ha="right")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Partition Connectivity & Area Coverage")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    ax2.bar(x, bal, width=0.5, color="#f59e0b")
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Ideal Balance (1.0)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=15, ha="right")
    ax2.set_ylabel("Makespan / Mean Length")
    ax2.set_title("Workload Balance Ratio (Lower = More Balanced)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(figures_dir / "coverage_and_balance.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_partition_demo(benchmarks_dir: Path, figures_dir: Path) -> None:
    """Create a side-by-side qualitative demo comparing Voronoi variants & k-means."""
    maps = load_benchmark_maps(benchmarks_dir)
    demo_name = "maze_24x24" if "maze_24x24" in maps else sorted(maps.keys())[0]
    grid = seal_unreachable_pockets(maps[demo_name])
    starts = sample_robot_starts(grid, k=4, seed=42, min_manhattan_separation=4)

    methods = ["voronoi_geodesic", "voronoi_euclidean", "kmeans"]
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 5), dpi=150)
    for ax, method in zip(axes, methods):
        res = run_ccpp_pipeline(grid, starts, partitioner=method, include_mip_lb=False)
        title = (
            f"{method}\n"
            f"conn={res.partition.is_connected}, cov={res.metrics.coverage_pct:.1f}%, "
            f"M={res.metrics.makespan}"
        )
        plot_coverage_paths(
            grid,
            res.paths,
            starts,
            assignment=res.partition.assignment,
            title=title,
            ax=ax,
        )
    fig.suptitle(f"Partition & Coverage Demo on {demo_name} (k=4)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "partition_comparison_demo.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_runtime_scaling_loglog(figures_dir: Path) -> None:
    """Generate a log-log runtime vs. free-cell count N plot to validate O(N) Voronoi scaling."""
    sizes = [12, 16, 24, 32, 48, 64, 96]
    ns: list[int] = []
    vor_times: list[float] = []
    km_times: list[float] = []

    for s in sizes:
        grid = np.zeros((s, s), dtype=np.uint8)
        grid[s // 3 : (2 * s) // 3, s // 2] = 1
        starts = sample_robot_starts(grid, k=4, seed=42, min_manhattan_separation=2)
        n_free = int(np.count_nonzero(grid == 0))
        ns.append(n_free)

        vt, kt = [], []
        for _ in range(5):
            r1 = run_ccpp_pipeline(grid, starts, partitioner="voronoi_geodesic", include_mip_lb=False)
            r2 = run_ccpp_pipeline(grid, starts, partitioner="kmeans", include_mip_lb=False)
            vt.append(r1.partition.runtime_sec)
            kt.append(r2.partition.runtime_sec)
        vor_times.append(float(np.median(vt)))
        km_times.append(float(np.median(kt)))

    fig, ax = plt.subplots(figsize=(6.2, 4.5), dpi=150)
    ax.loglog(ns, vor_times, "o-", linewidth=2, label="Geodesic Voronoi (BFS)")
    ax.loglog(ns, km_times, "s-", linewidth=2, label="k-means (Lloyd)")

    # Fit log-log slopes
    slope_v, _ = np.polyfit(np.log10(ns), np.log10(vor_times), 1)
    slope_k, _ = np.polyfit(np.log10(ns), np.log10(km_times), 1)
    ref_y = np.asarray(vor_times[0]) * (np.asarray(ns) / ns[0]) ** 1.0
    ax.loglog(ns, ref_y, "k--", alpha=0.7, label="O(N) reference slope = 1.0")

    ax.set_title(
        f"Log-Log Runtime Scaling (slopes: Voronoi={slope_v:.2f}, k-means={slope_k:.2f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel("Free cells N (log scale)")
    ax.set_ylabel("Partitioning runtime in seconds (log scale)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "runtime_scaling_loglog.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate tables & figures from CCPP benchmarks")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--benchmarks-dir", type=Path, default=PROJECT_ROOT / "benchmarks")
    args = parser.parse_args()

    summary_path = args.results_dir / "benchmark_summary.json"
    runs_csv = args.results_dir / "benchmark_runs.csv"
    small_csv = args.results_dir / "small_instance_mip_gap.csv"

    if not summary_path.exists() or not runs_csv.exists():
        raise FileNotFoundError(
            f"Missing benchmark outputs in {args.results_dir}. Run experiments/run_benchmarks.py first."
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tables_dir = args.results_dir / "tables"
    figures_dir = args.results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    generate_summary_tables(summary, tables_dir)
    generate_small_mip_table(small_csv, tables_dir)
    plot_makespan_and_gap(runs_csv, figures_dir)
    plot_coverage_and_balance(summary, figures_dir)
    plot_partition_demo(args.benchmarks_dir, figures_dir)
    plot_runtime_scaling_loglog(figures_dir)
    print(f"Tables saved to {tables_dir} and figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
