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

Note on incomplete runs:
- Methods with `< 100%` valid full-coverage rate have makespan/length/gap marked as
  `Invalid (<100% cov)` in main comparison tables and excluded from makespan/gap plots
  so incomplete coverage never artificially lowers makespan or optimality gap.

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

from src.evaluation.pipeline import is_darp_available, run_ccpp_pipeline
from src.evaluation.statistical_tests import (
    HypothesisTestResult,
    format_wilcoxon_latex,
    format_wilcoxon_markdown,
)
from src.utils.map_loader import load_benchmark_maps, sample_robot_starts, seal_unreachable_pockets
from src.visualization.visualizer import plot_coverage_paths

FULL_COVERAGE_EPS = 99.999


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _is_valid_row(row: dict[str, str]) -> bool:
    if "is_valid_full_coverage" in row:
        return row["is_valid_full_coverage"] == "True"
    return float(row["coverage_pct"]) >= FULL_COVERAGE_EPS


def generate_summary_tables(
    summary: dict[str, Any],
    tables_dir: Path,
    runs_csv: Path | None = None,
) -> None:
    """Write overall and per-map Markdown and LaTeX summary tables."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    overall = summary["overall_by_method"]

    md_lines = [
        "| Method | Valid 100% Cov | Conn. (%) | Cov. (%) | Makespan (Med [IQR]) | Total Len (Med) | Turns (Med) | Balance Ratio | Opt. Gap (%) | Runtime (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\hline",
        r"Method & Valid (\%) & Conn. (\%) & Cov. (\%) & Makespan (Med [IQR]) & Total Len & Turns & Balance & Gap (\%) & Time (ms) \\",
        r"\hline",
    ]

    for method, st in overall.items():
        n_tot = st["n"]
        n_val = st.get("valid_count", n_tot)
        val_rate = st.get("valid_rate", 1.0)
        val_str = f"{n_val}/{n_tot} ({100.0 * val_rate:.1f}%)"
        val_tex = f"{100.0 * val_rate:.1f}"
        conn = 100.0 * st["connected_rate"]
        cov = st["coverage_pct"]["mean"]
        rt_ms = 1000.0 * st["runtime_sec"]["median"]
        m_tex = method.replace("_", r"\_")

        if val_rate >= 0.999 and "makespan" in st:
            ms_med = st["makespan"]["median"]
            ms_iqr = st["makespan"]["iqr"]
            tl_med = st["total_length"]["median"]
            turns_med = st["total_turns"]["median"]
            bal_med = st["workload_balance_ratio"]["median"]
            gap_med = st.get("optimality_gap_pct", {}).get("median", float("nan"))

            md_lines.append(
                f"| {method} | {val_str} | {conn:.1f} | {cov:.2f} | {ms_med:.1f} [{ms_iqr:.1f}] | "
                f"{tl_med:.1f} | {turns_med:.1f} | {bal_med:.3f} | {gap_med:.2f} | {rt_ms:.2f} |"
            )
            tex_lines.append(
                f"{m_tex} & {val_tex} & {conn:.1f} & {cov:.2f} & {ms_med:.1f} [{ms_iqr:.1f}] & "
                f"{tl_med:.1f} & {turns_med:.1f} & {bal_med:.3f} & {gap_med:.2f} & {rt_ms:.2f} \\\\"
            )
        else:
            md_lines.append(
                f"| {method} | {val_str} | {conn:.1f} | {cov:.2f} | Invalid (<100% cov) | "
                f"-- | -- | -- | -- | {rt_ms:.2f} |"
            )
            tex_lines.append(
                f"{m_tex} & {val_tex} & {conn:.1f} & {cov:.2f} & \\multicolumn{{5}}{{c}}{{Invalid ($<$100\\% cov)}} & {rt_ms:.2f} \\\\"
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

    if runs_csv is not None and runs_csv.exists():
        rows = _load_csv_rows(runs_csv)
        if rows:
            maps = sorted({r["map"] for r in rows})
            methods = list(overall.keys())
            pm_md = [
                "| Map | Method | Valid 100% Cov | Conn. (%) | Cov. (%) | Makespan (Med [IQR]) | Balance Ratio | Opt. Gap (%) | Runtime (ms) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            pm_tex = [
                r"\begin{tabular}{llrrrrrrr}",
                r"\hline",
                r"Map & Method & Valid (\%) & Conn. (\%) & Cov. (\%) & Makespan (Med [IQR]) & Balance & Gap (\%) & Time (ms) \\",
                r"\hline",
            ]
            for mname in maps:
                for method in methods:
                    sub = [r for r in rows if r["map"] == mname and r["method"] == method]
                    if not sub:
                        continue
                    valid_sub = [r for r in sub if _is_valid_row(r)]
                    n_tot = len(sub)
                    n_val = len(valid_sub)
                    val_rate = n_val / n_tot
                    ov_rate = overall[method].get("valid_rate", 1.0)
                    val_str = f"{n_val}/{n_tot} ({100.0 * val_rate:.1f}%)"
                    val_tex = f"{100.0 * val_rate:.1f}"
                    conn = 100.0 * float(np.mean([1.0 if r["is_connected"] == "True" else 0.0 for r in sub]))
                    cov = float(np.mean([float(r["coverage_pct"]) for r in sub]))
                    rt_ms = 1000.0 * float(np.median([float(r["runtime_sec"]) for r in sub]))
                    m_tex = mname.replace("_", r"\_")
                    meth_tex = method.replace("_", r"\_")
                    if val_rate >= 0.999 and ov_rate >= 0.999:
                        ms_vals = [float(r["makespan"]) for r in valid_sub]
                        q25, ms_med, q75 = np.percentile(ms_vals, [25, 50, 75])
                        ms_iqr = q75 - q25
                        bal_med = float(np.median([float(r["workload_balance_ratio"]) for r in valid_sub]))
                        gap_vals = [
                            float(r["optimality_gap_pct"])
                            for r in valid_sub
                            if r["optimality_gap_pct"] not in ("", "None")
                        ]
                        gap_med = float(np.median(gap_vals)) if gap_vals else float("nan")
                        pm_md.append(
                            f"| {mname} | {method} | {val_str} | {conn:.1f} | {cov:.2f} | "
                            f"{ms_med:.1f} [{ms_iqr:.1f}] | {bal_med:.3f} | {gap_med:.2f} | {rt_ms:.2f} |"
                        )
                        pm_tex.append(
                            f"{m_tex} & {meth_tex} & {val_tex} & {conn:.1f} & {cov:.2f} & "
                            f"{ms_med:.1f} [{ms_iqr:.1f}] & {bal_med:.3f} & {gap_med:.2f} & {rt_ms:.2f} \\\\"
                        )
                    else:
                        pm_md.append(
                            f"| {mname} | {method} | {val_str} | {conn:.1f} | {cov:.2f} | "
                            f"Invalid (<100% cov) | -- | -- | {rt_ms:.2f} |"
                        )
                        pm_tex.append(
                            f"{m_tex} & {meth_tex} & {val_tex} & {conn:.1f} & {cov:.2f} & "
                            f"\\multicolumn{{3}}{{c}}{{Invalid ($<$100\\% cov)}} & {rt_ms:.2f} \\\\"
                        )
            pm_tex.extend([r"\hline", r"\end{tabular}"])
            (tables_dir / "per_map_summary_table.md").write_text(
                "\n".join(pm_md) + "\n", encoding="utf-8"
            )
            (tables_dir / "per_map_summary_table.tex").write_text(
                "\n".join(pm_tex) + "\n", encoding="utf-8"
            )


def generate_small_mip_table(small_csv: Path, tables_dir: Path) -> None:
    """Summarize small-instance MILP lower bound & optimality gap over valid 100%-cov runs."""
    if not small_csv.exists():
        return
    rows = _load_csv_rows(small_csv)
    if not rows:
        return

    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in rows:
        grouped.setdefault((r["map"], r["method"]), []).append(r)

    md_lines = [
        "| Map | Method | Valid Runs | Mean Cov. (%) | Mean Makespan | Mean Analytical LB | Mean MILP LB | Mean Gap vs Best LB (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\hline",
        r"Map & Method & Valid & Cov. (\%) & Makespan & Analyt. LB & MILP LB & Gap (\%) \\",
        r"\hline",
    ]

    is_closed = any(x.get("is_closed_tour") == "True" for x in rows)
    ana_col = "lb_makespan_closed" if is_closed else "lb_makespan_open"
    mip_col = "lb_mip_closed" if is_closed else "lb_mip_open"

    for (mname, method), grp in sorted(grouped.items()):
        valid_grp = [x for x in grp if _is_valid_row(x)]
        n_tot = len(grp)
        n_val = len(valid_grp)
        cov_mean = float(np.mean([float(x["coverage_pct"]) for x in grp]))
        lb_a = float(np.mean([float(x[ana_col]) for x in grp]))
        mip_vals = [float(x[mip_col]) for x in grp if x[mip_col] not in ("", "None")]
        lb_m = float(np.mean(mip_vals)) if mip_vals else float("nan")

        if n_val == n_tot and n_val > 0:
            ms = float(np.mean([float(x["makespan"]) for x in valid_grp]))
            gaps = [
                float(x["optimality_gap_pct"])
                for x in valid_grp
                if x["optimality_gap_pct"] not in ("", "None")
            ]
            gap_mean = float(np.mean(gaps)) if gaps else float("nan")
            md_lines.append(
                f"| {mname} | {method} | {n_val}/{n_tot} | {cov_mean:.1f} | {ms:.2f} | {lb_a:.2f} | {lb_m:.2f} | {gap_mean:.2f} |"
            )
            tex_lines.append(
                f"{mname.replace('_', r'\_')} & {method.replace('_', r'\_')} & "
                f"{n_val}/{n_tot} & {cov_mean:.1f} & {ms:.2f} & {lb_a:.2f} & {lb_m:.2f} & {gap_mean:.2f} \\\\"
            )
        else:
            md_lines.append(
                f"| {mname} | {method} | {n_val}/{n_tot} | {cov_mean:.1f} | Invalid (<100% cov) | {lb_a:.2f} | {lb_m:.2f} | -- |"
            )
            tex_lines.append(
                f"{mname.replace('_', r'\_')} & {method.replace('_', r'\_')} & "
                f"{n_val}/{n_tot} & {cov_mean:.1f} & Invalid & {lb_a:.2f} & {lb_m:.2f} & -- \\\\"
            )

    tex_lines.extend([r"\hline", r"\end{tabular}"])
    (tables_dir / "small_mip_gap_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (tables_dir / "small_mip_gap_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def plot_makespan_and_gap(runs_csv: Path, summary: dict[str, Any], figures_dir: Path) -> None:
    """Plot makespan vs k and optimality gap vs k for 100%-valid methods."""
    rows = _load_csv_rows(runs_csv)
    if not rows:
        return
    overall = summary["overall_by_method"]
    valid_methods = [m for m, st in overall.items() if st.get("valid_rate", 1.0) >= 0.999]
    if not valid_methods:
        valid_methods = sorted({r["method"] for r in rows})

    maps = sorted({r["map"] for r in rows})
    k_vals = sorted({int(r["k"]) for r in rows})
    is_closed = any(r.get("is_closed_tour") == "True" for r in rows)
    lb_col = "lb_makespan_closed" if is_closed else "lb_makespan_open"

    n_maps = len(maps)
    ncols = min(4, n_maps)
    nrows = (n_maps + ncols - 1) // ncols
    fig, axes_grid = plt.subplots(
        nrows, ncols, figsize=(4.4 * ncols, 3.9 * nrows), dpi=150, sharey=False, squeeze=False
    )
    axes_flat = list(axes_grid.ravel())

    for ax, mname in zip(axes_flat, maps):
        for method in valid_methods:
            meds, q25s, q75s = [], [], []
            for k in k_vals:
                vals = [
                    float(r["makespan"])
                    for r in rows
                    if r["map"] == mname and int(r["k"]) == k and r["method"] == method and _is_valid_row(r)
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
                        float(r[lb_col])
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

    for ax in axes_flat[n_maps:]:
        ax.set_visible(False)

    fig.suptitle("Multi-Robot CCPP Makespan vs. Lower Bound (100%-Valid Methods)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "makespan_vs_k.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    fig2, axes2_grid = plt.subplots(
        nrows, ncols, figsize=(4.4 * ncols, 3.9 * nrows), dpi=150, sharey=True, squeeze=False
    )
    axes2_flat = list(axes2_grid.ravel())

    for ax, mname in zip(axes2_flat, maps):
        for method in valid_methods:
            meds, q25s, q75s = [], [], []
            for k in k_vals:
                vals = [
                    float(r["optimality_gap_pct"])
                    for r in rows
                    if r["map"] == mname
                    and int(r["k"]) == k
                    and r["method"] == method
                    and _is_valid_row(r)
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

    for ax in axes2_flat[n_maps:]:
        ax.set_visible(False)

    fig2.suptitle("Optimality Gap vs. Analytical Lower Bound (100%-Valid Methods)", fontsize=12, fontweight="bold")
    fig2.tight_layout()
    fig2.savefig(figures_dir / "optimality_gap_vs_k.png", bbox_inches="tight", dpi=150)
    plt.close(fig2)


def plot_coverage_and_balance(summary: dict[str, Any], figures_dir: Path) -> None:
    """Bar chart comparing valid/connected rate, coverage %, and valid-method workload balance."""
    overall = summary["overall_by_method"]
    methods = list(overall.keys())
    valid_pct = [100.0 * overall[m].get("valid_rate", overall[m]["connected_rate"]) for m in methods]
    cov = [overall[m]["coverage_pct"]["mean"] for m in methods]

    valid_methods = [m for m in methods if overall[m].get("valid_rate", 1.0) >= 0.999 and "workload_balance_ratio" in overall[m]]
    bal = [overall[m]["workload_balance_ratio"]["median"] for m in valid_methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=150)
    x = np.arange(len(methods))
    width = 0.35

    ax1.bar(x - width / 2, valid_pct, width, label="100%-Valid Runs (%)", color="#2563eb")
    ax1.bar(x + width / 2, cov, width, label="Mean Coverage (%)", color="#10b981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=15, ha="right")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Full-Coverage Validity & Area Coverage")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    x2 = np.arange(len(valid_methods))
    ax2.bar(x2, bal, width=0.45, color="#f59e0b")
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Ideal Balance (1.0)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(valid_methods, rotation=15, ha="right")
    ax2.set_ylabel("Makespan / Mean Length")
    ax2.set_title("Workload Balance (100%-Valid Methods Only)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(figures_dir / "coverage_and_balance.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_partition_demo(benchmarks_dir: Path, figures_dir: Path) -> None:
    """Create a side-by-side qualitative demo comparing DARP, Geodesic Voronoi, Connected k-means & raw k-means."""
    maps = load_benchmark_maps(benchmarks_dir)
    demo_name = "maze_24x24" if "maze_24x24" in maps else sorted(maps.keys())[0]
    grid = seal_unreachable_pockets(maps[demo_name])
    starts = sample_robot_starts(grid, k=4, seed=42, min_manhattan_separation=4)

    methods = []
    if is_darp_available():
        methods.append("darp")
    methods.extend(["voronoi_geodesic", "kmeans_connected", "kmeans"])

    fig, axes = plt.subplots(1, len(methods), figsize=(4.8 * len(methods), 4.8), dpi=150)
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
            r2 = run_ccpp_pipeline(grid, starts, partitioner="kmeans_connected", include_mip_lb=False)
            vt.append(r1.partition.runtime_sec)
            kt.append(r2.partition.runtime_sec)
        vor_times.append(float(np.median(vt)))
        km_times.append(float(np.median(kt)))

    fig, ax = plt.subplots(figsize=(6.2, 4.5), dpi=150)
    ax.loglog(ns, vor_times, "o-", linewidth=2, label="Geodesic Voronoi (BFS)")
    ax.loglog(ns, km_times, "s-", linewidth=2, label="Connected k-means")

    slope_v, _ = np.polyfit(np.log10(ns), np.log10(vor_times), 1)
    slope_k, _ = np.polyfit(np.log10(ns), np.log10(km_times), 1)
    ref_y = np.asarray(vor_times[0]) * (np.asarray(ns) / ns[0]) ** 1.0
    ax.loglog(ns, ref_y, "k--", alpha=0.7, label="O(N) reference slope = 1.0")

    ax.set_title(
        f"Log-Log Runtime Scaling (slopes: Voronoi={slope_v:.2f}, Connected k-means={slope_k:.2f})",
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

    generate_summary_tables(summary, tables_dir, runs_csv=runs_csv)
    generate_small_mip_table(small_csv, tables_dir)
    plot_makespan_and_gap(runs_csv, summary, figures_dir)
    plot_coverage_and_balance(summary, figures_dir)
    plot_partition_demo(args.benchmarks_dir, figures_dir)
    plot_runtime_scaling_loglog(figures_dir)
    print(f"Tables saved to {tables_dir} and figures saved to {figures_dir}")


if __name__ == "__main__":
    main()
