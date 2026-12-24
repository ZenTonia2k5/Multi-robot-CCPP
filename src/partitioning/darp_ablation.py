"""DARP ablation experiments and log-log runtime scaling (Member 1).

Outputs (under --out, default: results/darp_ablation):
  - ablation1_lr.csv           : Fixed vs decaying learning rate (multiplicative mode)
  - ablation2_metric.csv       : Euclidean vs geodesic distance on non-convex maps
  - scaling_loglog.csv         : Runtime vs |V| in {16^2, 32^2, 64^2, 128^2}
  - ablation_lr_curves.png     : Convergence curves (max |diff| vs iteration)
  - ablation_metric_bars.png   : Comparison of iterations, balance, and runtime
  - scaling_loglog.png         : Log-log runtime vs |V| with fitted slope & O(|V|) line
(Owned by Member 1)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partitioning.darp import DARP, largest_free_component

Coord = Tuple[int, int]


def make_nonconvex_u_map(h: int = 48, w: int = 48, obstacle_value: int = -1) -> np.ndarray:
    """Create a grid with a large U-shaped obstacle separating start regions."""
    g = np.zeros((h, w), dtype=np.int32)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = obstacle_value

    # U-shaped wall centered in the map
    r_top, r_bot = h // 4, (3 * h) // 4
    c_left, c_right = w // 3, (2 * w) // 3
    thick = max(2, min(h, w) // 24)
    g[r_top:r_bot, c_left : c_left + thick] = obstacle_value
    g[r_top:r_bot, c_right - thick : c_right] = obstacle_value
    g[r_bot - thick : r_bot, c_left:c_right] = obstacle_value

    g[~largest_free_component(g, obstacle_value)] = obstacle_value
    return g


def make_scaling_map(side: int, obstacle_density: float = 0.08, seed: int = 7) -> np.ndarray:
    """Generate a square grid of size side x side with deterministic scattered obstacles."""
    rng = np.random.default_rng(seed)
    g = np.zeros((side, side), dtype=np.int32)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = -1
    n_blocks = max(2, int((side * side) * obstacle_density / 16))
    for _ in range(n_blocks):
        bh = int(rng.integers(1, max(2, side // 10)))
        bw = int(rng.integers(1, max(2, side // 10)))
        r = int(rng.integers(1, max(2, side - bh - 1)))
        c = int(rng.integers(1, max(2, side - bw - 1)))
        g[r : r + bh, c : c + bw] = -1
    g[~largest_free_component(g, -1)] = -1
    return g


def sample_starts(grid: np.ndarray, k: int, seed: int = 0) -> List[Coord]:
    """Deterministic farthest-point sampling inside the largest free component."""
    rng = np.random.default_rng(seed)
    free = np.argwhere(largest_free_component(grid, -1))
    if len(free) < k:
        raise ValueError(f"Not enough free cells ({len(free)}) for k={k} robots.")
    chosen = [int(rng.integers(len(free)))]
    dmin = np.hypot(*(free - free[chosen[0]]).T)
    for _ in range(k - 1):
        j = int(np.argmax(dmin))
        chosen.append(j)
        dmin = np.minimum(dmin, np.hypot(*(free - free[j]).T))
    return [tuple(map(int, free[j])) for j in chosen]


def _write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_ablation_lr(
    out_dir: Path,
    grid: np.ndarray,
    starts: Sequence[Coord],
    max_iter: int = 200,
    repeats: int = 30,
) -> List[Dict]:
    configs = [
        ("fixed_0.02", 0.02, 1.0),
        ("fixed_0.05", 0.05, 1.0),
        ("fixed_0.10", 0.10, 1.0),
        ("fixed_0.20", 0.20, 1.0),
        ("decay_0.10_a0.95", 0.10, 0.95),
        ("decay_0.20_a0.95", 0.20, 0.95),
    ]

    rows: List[Dict] = []
    plt.figure(figsize=(8.2, 4.8))
    for label, lr, decay in configs:
        iters_list, darp_md_list, final_md_list, spread_list, osc_list, rt_list = [], [], [], [], [], []
        all_conn = True
        rep0_hist: List[float] = []
        for rep in range(repeats):
            solver = DARP(
                weighting="multiplicative",
                metric="geodesic",
                lr=lr,
                lr_decay=decay,
                max_iter=max_iter,
                seed=42 + rep,
            )
            t0 = time.perf_counter()
            solver.partition(grid, starts)
            rt_list.append((time.perf_counter() - t0) * 1000.0)
            info = solver.info
            hist = solver.history["max_diff"]
            if rep == 0:
                rep0_hist = list(hist)
            osc = sum(1 for i in range(1, len(hist)) if hist[i] > hist[i - 1])
            iters_list.append(info["iterations"])
            darp_md_list.append(int(hist[-1]) if hist else -1)
            final_md_list.append(info["max_diff_final"])
            spread_list.append(info["spread_final"])
            osc_list.append(osc)
            all_conn = all_conn and bool(info["connected"])

        med_it = int(round(float(np.median(iters_list))))
        med_osc = int(round(float(np.median(osc_list))))
        rows.append(
            {
                "config": label,
                "lr_init": lr,
                "lr_decay": decay,
                "iterations": med_it,
                "max_diff_darp": int(round(float(np.median(darp_md_list)))),
                "max_diff_final": int(round(float(np.median(final_md_list)))),
                "spread_final": int(round(float(np.median(spread_list)))),
                "oscillations": med_osc,
                "connected": all_conn,
                "runtime_ms": round(float(np.median(rt_list)), 2),
                "runtime_ms_iqr": round(
                    float(np.percentile(rt_list, 75) - np.percentile(rt_list, 25)), 2
                ),
            }
        )
        plt.plot(rep0_hist, label=f"{label} (it={med_it}, osc={med_osc})", linewidth=1.8)

    plt.xlabel("DARP iteration")
    plt.ylabel("max |count - target| (cells)")
    plt.title("Ablation 1: Fixed vs Decaying Learning Rate (multiplicative mode)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=8.5, ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "ablation_lr_curves.png", dpi=180)
    plt.close()

    _write_csv(out_dir / "ablation1_lr.csv", rows)
    return rows


def run_ablation_metric(
    out_dir: Path,
    grid: np.ndarray,
    starts: Sequence[Coord],
    repeats: int = 5,
    max_iter: int = 200,
) -> List[Dict]:
    """Ablation 2: Euclidean vs Geodesic (BFS) distance on a non-convex obstacle map."""
    rows: List[Dict] = []
    for weighting in ("multiplicative", "additive"):
        for metric in ("euclidean", "geodesic"):
            iters_list, darp_md_list, final_md_list, disc_list, rt_list = [], [], [], [], []
            for rep in range(repeats):
                solver = DARP(
                    weighting=weighting,
                    metric=metric,
                    max_iter=max_iter,
                    seed=100 + rep,
                )
                t0 = time.perf_counter()
                solver.partition(grid, starts)
                rt_list.append((time.perf_counter() - t0) * 1000.0)
                info = solver.info
                iters_list.append(info["iterations"])
                darp_md_list.append(float(solver.history["max_diff"][-1]))
                final_md_list.append(info["max_diff_final"])
                disc_list.append(float(np.max(solver.history["disconnected_cells"])))

            rows.append(
                {
                    "weighting": weighting,
                    "metric": metric,
                    "iterations_median": float(np.median(iters_list)),
                    "darp_max_diff_median": float(np.median(darp_md_list)),
                    "final_max_diff_median": float(np.median(final_md_list)),
                    "peak_disconnected_median": float(np.median(disc_list)),
                    "runtime_ms_median": round(float(np.median(rt_list)), 2),
                    "runtime_ms_iqr": round(
                        float(np.percentile(rt_list, 75) - np.percentile(rt_list, 25)), 2
                    ),
                }
            )

    _write_csv(out_dir / "ablation2_metric.csv", rows)

    # Bar chart comparing Euclidean vs Geodesic on iterations and peak disconnected cells
    labels = [f"{r['weighting']}\n({r['metric']})" for r in rows]
    x = np.arange(len(rows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))

    ax1.bar(x, [r["iterations_median"] for r in rows], color=["#F59E0B", "#10B981", "#F59E0B", "#10B981"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Median DARP iterations")
    ax1.set_title("Iterations until stop")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    ax2.bar(x, [r["peak_disconnected_median"] for r in rows], color=["#EF4444", "#3B82F6", "#EF4444", "#3B82F6"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Median peak disconnected cells")
    ax2.set_title("Fragmentation during DARP loop")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Ablation 2: Euclidean vs Geodesic on Non-Convex U-Shaped Map", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "ablation_metric_bars.png", dpi=180)
    plt.close()
    return rows


def run_loglog_scaling(
    out_dir: Path,
    sides: Sequence[int] = (16, 32, 64, 128),
    k: int = 4,
    repeats: int = 7,
    weighting: str = "additive",
) -> List[Dict]:
    """Measure runtime vs |V| on log-log axes to verify O(k * |V|) scaling."""
    rows: List[Dict] = []
    for side in sides:
        grid = make_scaling_map(side, obstacle_density=0.08, seed=7)
        starts = sample_starts(grid, k=k, seed=42)
        n_free = int(np.sum(largest_free_component(grid, -1)))

        # Warm-up run
        DARP(weighting=weighting, metric="geodesic", seed=42).partition(grid, starts)

        times_ms = []
        iters = []
        for rep in range(repeats):
            solver = DARP(weighting=weighting, metric="geodesic", seed=42 + rep)
            t0 = time.perf_counter()
            solver.partition(grid, starts)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            iters.append(solver.info["iterations"])

        rt = np.asarray(times_ms, dtype=np.float64)
        rows.append(
            {
                "side": side,
                "grid_cells": side * side,
                "n_free": n_free,
                "k": k,
                "weighting": weighting,
                "iterations_median": float(np.median(iters)),
                "runtime_ms_median": round(float(np.median(rt)), 3),
                "runtime_ms_iqr": round(float(np.percentile(rt, 75) - np.percentile(rt, 25)), 3),
            }
        )

    _write_csv(out_dir / "scaling_loglog.csv", rows)

    v = np.array([r["n_free"] for r in rows], dtype=np.float64)
    t_med = np.array([r["runtime_ms_median"] for r in rows], dtype=np.float64)
    slope, intercept = np.polyfit(np.log10(v), np.log10(t_med), 1)
    ref_line = t_med[0] * (v / v[0])

    plt.figure(figsize=(6.8, 4.6))
    plt.loglog(v, t_med, "o-", linewidth=2.0, markersize=7, label=f"DARP {weighting} (slope = {slope:.2f})")
    plt.loglog(v, ref_line, "--", linewidth=1.6, label="Theoretical O(|V|) (slope = 1.00)")
    plt.xlabel("|V| (number of active free cells)")
    plt.ylabel("Median runtime (ms)")
    plt.title(f"Log-Log Runtime Scaling (k={k}, sides={list(sides)})")
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "scaling_loglog.png", dpi=180)
    plt.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/darp_ablation"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    u_grid = make_nonconvex_u_map(48, 48)
    u_starts = sample_starts(u_grid, k=args.k, seed=42)

    print("Running Ablation 1: Learning rate schedule (multiplicative mode)...")
    lr_rows = run_ablation_lr(args.out, u_grid, u_starts, repeats=args.repeats)
    for r in lr_rows:
        print(f"  {r['config']:18s} | it={r['iterations']:3d} | osc={r['oscillations']:3d} | darp_md={r['max_diff_darp']:3d} | final_md={r['max_diff_final']} | {r['runtime_ms']} ms")

    print("\nRunning Ablation 2: Euclidean vs Geodesic (non-convex U-shaped map)...")
    m_rows = run_ablation_metric(args.out, u_grid, u_starts, repeats=args.repeats)
    for r in m_rows:
        print(f"  {r['weighting']:14s} | {r['metric']:9s} | it={r['iterations_median']:5.1f} | peak_disc={r['peak_disconnected_median']:6.1f} | {r['runtime_ms_median']} ms")

    print("\nRunning Log-Log Scaling (sides = 16, 32, 64, 128)...")
    s_rows = run_loglog_scaling(args.out, sides=(16, 32, 64, 128), k=args.k, repeats=args.repeats)
    for r in s_rows:
        print(f"  {r['side']:3d}x{r['side']:<3d} | |V|={r['n_free']:5d} | it={r['iterations_median']:4.1f} | {r['runtime_ms_median']:7.3f} ms (IQR={r['runtime_ms_iqr']})")

    (args.out / "env.json").write_text(
        json.dumps(
            {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "matplotlib_version": matplotlib.__version__,
                "k": args.k,
                "repeats": args.repeats,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved all CSVs and plots to {args.out}")


if __name__ == "__main__":
    main()