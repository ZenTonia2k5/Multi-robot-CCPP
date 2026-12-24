from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import urllib.request
import zipfile
from typing import Any

import matplotlib
import numpy as np
import scipy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.coverage.stc import check_partition_4_connectivity, stc_cover
from src.coverage.turn_reduction import build_tmstc_spanning_tree, compute_tree_turn_cost
from src.evaluation.metrics import evaluate_ccpp_solution
from src.partitioning.baseline_voronoi import kmeans_partition, voronoi_partition
from src.partitioning.darp import DARP
from src.utils.map_loader import (
    downsample_grid,
    load_movingai_map,
    sample_robot_starts,
    save_movingai_map,
    seal_unreachable_pockets,
)

MOVINGAI_ZIP_URL = "https://movingai.com/benchmarks/mapf/mapf-map.zip"
TARGET_SHAPE: tuple[int, int] = (48, 48)
CANDIDATE_THRESHOLDS: tuple[float, ...] = (0.25, 0.35, 0.50)
CHOSEN_THRESHOLD: float = 0.25

REPORTING_SPECS: list[dict[str, str]] = [
    {
        "raw_name": "Berlin_1_256.map",
        "output_name": "movingai_berlin_48x48.map",
        "family": "city_street",
        "description": "Real-world urban street map (Berlin) from Moving AI Lab MAPF benchmark",
    },
    {
        "raw_name": "den312d.map",
        "output_name": "movingai_den312d_48x48.map",
        "family": "game_dungeon",
        "description": "Dragon Age: Origins indoor dungeon map (BioWare research permission)",
    },
    {
        "raw_name": "warehouse-10-20-10-2-1.map",
        "output_name": "movingai_warehouse_48x48.map",
        "family": "warehouse",
        "description": "Structured warehouse aisles map from Moving AI Lab MAPF benchmark",
    },
]

TUNING_SPECS: list[dict[str, str]] = [
    {
        "raw_name": "lak303d.map",
        "output_name": "tuning_lak303d_48x48.map",
        "family": "game_outdoor",
        "description": "Dragon Age: Origins outdoor terrain map (tuning set only)",
    },
    {
        "raw_name": "ht_chantry.map",
        "output_name": "tuning_ht_chantry_48x48.map",
        "family": "game_indoor",
        "description": "Dragon Age II indoor hall map (tuning set only)",
    },
    {
        "raw_name": "room-64-64-16.map",
        "output_name": "tuning_room64_48x48.map",
        "family": "multi_room",
        "description": "Multi-room 64x64 grid from Moving AI Lab MAPF benchmark (tuning set only)",
    },
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_raw_maps(raw_dir: Path, refresh: bool = False) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    needed = [spec["raw_name"] for spec in REPORTING_SPECS + TUNING_SPECS]
    missing = [name for name in needed if refresh or not (raw_dir / name).exists()]
    if missing:
        req = urllib.request.Request(
            MOVINGAI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            for name in missing:
                (raw_dir / name).write_bytes(zf.read(name))
    return {name: raw_dir / name for name in needed}


def _env_metadata() -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "matplotlib_version": matplotlib.__version__,
    }


def run_tuning_audit(
    raw_paths: dict[str, Path],
    tuning_dir: Path,
    results_dir: Path,
) -> dict[str, Any]:
    tuning_k_values = [2, 4, 8]
    tuning_runs = 5
    tuning_base_seed = 7

    threshold_rows: list[dict[str, Any]] = []
    for thr in CANDIDATE_THRESHOLDS:
        free_ratios: list[float] = []
        raw_ratios: list[float] = []
        pocket_losses: list[float] = []
        darp_conn = 0
        kmc_conn = 0
        total_trials = 0
        for spec in TUNING_SPECS:
            raw_grid = load_movingai_map(raw_paths[spec["raw_name"]])
            raw_free_ratio = float(np.mean(raw_grid == 0))
            ds = downsample_grid(
                raw_grid, target_shape=TARGET_SHAPE, obstacle_threshold=thr
            )
            ds_free = int(np.count_nonzero(ds == 0))
            sealed = seal_unreachable_pockets(ds)
            sealed_free = int(np.count_nonzero(sealed == 0))
            loss_pct = (
                100.0 * (ds_free - sealed_free) / max(1, ds_free)
            )
            raw_ratios.append(raw_free_ratio)
            free_ratios.append(float(sealed_free / sealed.size))
            pocket_losses.append(loss_pct)

            for k in tuning_k_values:
                for run_idx in range(tuning_runs):
                    seed = tuning_base_seed + run_idx + 100 * k
                    starts = sample_robot_starts(
                        sealed, k=k, seed=seed, min_manhattan_separation=2
                    )
                    asg_d = DARP(
                        obstacle_value=1, seed=seed, balance_time_limit=5.0
                    ).partition(sealed, starts)
                    darp_conn += int(
                        check_partition_4_connectivity(sealed, asg_d, starts).is_connected
                    )
                    asg_k = kmeans_partition(
                        sealed, starts, repair_connectivity=True
                    ).assignment
                    kmc_conn += int(
                        check_partition_4_connectivity(sealed, asg_k, starts).is_connected
                    )
                    total_trials += 1

        threshold_rows.append(
            {
                "obstacle_threshold": thr,
                "target_shape": list(TARGET_SHAPE),
                "mean_raw_free_pct": round(100.0 * float(np.mean(raw_ratios)), 2),
                "mean_sealed_free_pct": round(100.0 * float(np.mean(free_ratios)), 2),
                "mean_pocket_loss_pct": round(float(np.mean(pocket_losses)), 2),
                "darp_connected_rate": float(darp_conn / max(1, total_trials)),
                "kmeans_connected_rate": float(kmc_conn / max(1, total_trials)),
                "chosen": abs(thr - CHOSEN_THRESHOLD) < 1e-9,
            }
        )

    tuning_grids: dict[str, np.ndarray] = {}
    for spec in TUNING_SPECS:
        raw_grid = load_movingai_map(raw_paths[spec["raw_name"]])
        sealed = seal_unreachable_pockets(
            downsample_grid(
                raw_grid, target_shape=TARGET_SHAPE, obstacle_threshold=CHOSEN_THRESHOLD
            )
        )
        out_path = tuning_dir / spec["output_name"]
        save_movingai_map(sealed, out_path)
        tuning_grids[Path(spec["output_name"]).stem] = sealed

    darp_grid_rows: list[dict[str, Any]] = []
    for weighting in ("additive", "multiplicative"):
        for metric in ("geodesic", "euclidean"):
            makespans: list[float] = []
            runtimes_ms: list[float] = []
            conn_ok = 0
            tot = 0
            for _, grid in tuning_grids.items():
                for k in tuning_k_values:
                    for run_idx in range(tuning_runs):
                        seed = tuning_base_seed + run_idx + 100 * k
                        starts = sample_robot_starts(
                            grid, k=k, seed=seed, min_manhattan_separation=2
                        )
                        t0 = time.perf_counter()
                        asg = DARP(
                            obstacle_value=1,
                            weighting=weighting,
                            metric=metric,
                            seed=seed,
                            balance_time_limit=5.0,
                        ).partition(grid, starts)
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        conn = check_partition_4_connectivity(grid, asg, starts)
                        conn_ok += int(conn.is_connected)
                        paths = stc_cover(grid, asg, starts, tree_method="dfs", closed_tour=True)
                        m = evaluate_ccpp_solution(
                            grid, paths, starts, assignment=asg, is_closed_tour=True, include_mip_lb=False
                        )
                        makespans.append(float(m.makespan))
                        runtimes_ms.append(dt_ms)
                        tot += 1
            darp_grid_rows.append(
                {
                    "algorithm": "darp",
                    "parameter": f"weighting={weighting}, metric={metric}",
                    "connected_rate": float(conn_ok / max(1, tot)),
                    "median_makespan": float(np.median(makespans)),
                    "median_runtime_ms": round(float(np.median(runtimes_ms)), 2),
                    "is_default": weighting == "additive" and metric == "geodesic",
                }
            )

    kmc_rows: list[dict[str, Any]] = []
    for max_iters in (50, 100, 200):
        makespans = []
        runtimes_ms = []
        conn_ok = 0
        tot = 0
        for _, grid in tuning_grids.items():
            for k in tuning_k_values:
                for run_idx in range(tuning_runs):
                    seed = tuning_base_seed + run_idx + 100 * k
                    starts = sample_robot_starts(
                        grid, k=k, seed=seed, min_manhattan_separation=2
                    )
                    res = kmeans_partition(
                        grid, starts, max_iters=max_iters, repair_connectivity=True
                    )
                    conn_ok += int(res.is_connected)
                    paths = stc_cover(grid, res.assignment, starts, tree_method="dfs", closed_tour=True)
                    m = evaluate_ccpp_solution(
                        grid, paths, starts, assignment=res.assignment, is_closed_tour=True, include_mip_lb=False
                    )
                    makespans.append(float(m.makespan))
                    runtimes_ms.append(1000.0 * res.runtime_sec)
                    tot += 1
        kmc_rows.append(
            {
                "algorithm": "kmeans_connected",
                "parameter": f"max_iters={max_iters}",
                "connected_rate": float(conn_ok / max(1, tot)),
                "median_makespan": float(np.median(makespans)),
                "median_runtime_ms": round(float(np.median(runtimes_ms)), 2),
                "is_default": max_iters == 100,
            }
        )

    tmstc_rows: list[dict[str, Any]] = []
    from src.coverage.stc import analyze_coarse_grid

    for max_swaps in (50, 100, 250):
        tree_turns: list[float] = []
        runtimes_ms = []
        for _, grid in tuning_grids.items():
            for k in tuning_k_values:
                for run_idx in range(tuning_runs):
                    seed = tuning_base_seed + run_idx + 100 * k
                    starts = sample_robot_starts(
                        grid, k=k, seed=seed, min_manhattan_separation=2
                    )
                    part = voronoi_partition(grid, starts, metric="geodesic")
                    t0 = time.perf_counter()
                    tot_turns = 0
                    for r_idx, st in enumerate(starts):
                        analysis = analyze_coarse_grid(
                            grid, (part.assignment == r_idx) & (grid == 0), start=st
                        )
                        for comp in analysis.coarse_components:
                            edges, _ = build_tmstc_spanning_tree(
                                comp, orientation="auto", use_local_search=True, max_swaps=max_swaps
                            )
                            tot_turns += compute_tree_turn_cost(comp, edges)
                    runtimes_ms.append((time.perf_counter() - t0) * 1000.0)
                    tree_turns.append(float(tot_turns))
        tmstc_rows.append(
            {
                "algorithm": "tmstc_star",
                "parameter": f"max_swaps={max_swaps}",
                "connected_rate": 1.0,
                "median_coarse_tree_turns": float(np.median(tree_turns)),
                "median_runtime_ms": round(float(np.median(runtimes_ms)), 2),
                "is_default": max_swaps == 250,
            }
        )

    tuning_payload: dict[str, Any] = {
        "environment": _env_metadata(),
        "split": {
            "tuning_maps_dir": "benchmarks/tuning",
            "tuning_maps": [Path(s["output_name"]).stem for s in TUNING_SPECS],
            "tuning_seeds": "7 + run_idx + 100 * k (k in {2,4,8}, run_idx in 0..4; all seeds < 900)",
            "reporting_maps_dir": "benchmarks",
            "reporting_maps": [
                "maze_24x24",
                "open_obstacles_24x24",
                "room_24x24",
                "warehouse_24x24",
                *[Path(s["output_name"]).stem for s in REPORTING_SPECS],
            ],
            "reporting_seeds": "42 + run_idx + 1000 * k (k in 2..8, run_idx in 0..29; all seeds >= 2042)",
            "extensions_split": "Procedural 40x60 maps; tuning seeds < 100 vs reporting seeds 1000..1029",
            "ablation_map": "Synthetic 48x48 non-convex U-shaped obstacle map in src/partitioning/darp_ablation.py",
        },
        "historical_note": (
            "Pre-existing algorithm defaults (DARPConfig weighting='additive', metric='geodesic', "
            "lr=0.02, lr_decay=0.99, max_iter=300, balance_rel_tol=0.01; darp_refine alpha=0.25, "
            "tol=0.05, budget=600; kmeans max_iters=100, tol=1e-4; TMSTC* max_swaps=250) were set "
            "in code prior to establishing this formal tuning/reporting split, and their original "
            "selection history was not recorded. Only the MovingAI downsampling configuration "
            "(target_shape=48x48, obstacle_threshold=0.25) was newly selected on benchmarks/tuning/, "
            "while pre-existing algorithm defaults were post-hoc audited on benchmarks/tuning/ "
            "without altering algorithm behaviour."
        ),
        "chosen_downsampling": {
            "target_shape": list(TARGET_SHAPE),
            "obstacle_threshold": CHOSEN_THRESHOLD,
            "seal_unreachable_pockets": True,
        },
        "downsampling_threshold_sweep": threshold_rows,
        "posthoc_darp_audit": darp_grid_rows,
        "posthoc_kmeans_connected_audit": kmc_rows,
        "posthoc_tmstc_audit": tmstc_rows,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "tuning_summary.json").write_text(
        json.dumps(tuning_payload, indent=2), encoding="utf-8"
    )

    md_lines = [
        "### Downsampling Threshold Selection on Disjoint Tuning Set (`benchmarks/tuning/`)",
        "",
        "| Obstacle Threshold | Target Shape | Mean Raw Free (%) | Mean Sealed Free (%) | Mean Pocket Loss (%) | DARP 4-Conn (%) | Connected k-means 4-Conn (%) | Selected |",
        "| ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in threshold_rows:
        md_lines.append(
            f"| {r['obstacle_threshold']:.2f} | 48x48 | {r['mean_raw_free_pct']:.2f} | "
            f"{r['mean_sealed_free_pct']:.2f} | {r['mean_pocket_loss_pct']:.2f} | "
            f"{100.0 * r['darp_connected_rate']:.1f} | {100.0 * r['kmeans_connected_rate']:.1f} | "
            f"{'Yes' if r['chosen'] else 'No'} |"
        )
    md_lines.extend(
        [
            "",
            "### Post-Hoc Parameter Sensitivity Audit on Disjoint Tuning Set (`benchmarks/tuning/`)",
            "",
            "| Algorithm | Parameter Setting | 4-Conn (%) | Median Makespan / Coarse Turns | Median Runtime (ms) | Pre-Existing Default |",
            "| --- | --- | ---: | ---: | ---: | :---: |",
        ]
    )
    for r in darp_grid_rows:
        md_lines.append(
            f"| {r['algorithm']} | {r['parameter']} | {100.0 * r['connected_rate']:.1f} | "
            f"{r['median_makespan']:.1f} (makespan) | {r['median_runtime_ms']:.2f} | "
            f"{'Yes' if r['is_default'] else 'No'} |"
        )
    for r in kmc_rows:
        md_lines.append(
            f"| {r['algorithm']} | {r['parameter']} | {100.0 * r['connected_rate']:.1f} | "
            f"{r['median_makespan']:.1f} (makespan) | {r['median_runtime_ms']:.2f} | "
            f"{'Yes' if r['is_default'] else 'No'} |"
        )
    for r in tmstc_rows:
        md_lines.append(
            f"| {r['algorithm']} | {r['parameter']} | {100.0 * r['connected_rate']:.1f} | "
            f"{r['median_coarse_tree_turns']:.1f} (coarse turns) | {r['median_runtime_ms']:.2f} | "
            f"{'Yes' if r['is_default'] else 'No'} |"
        )
    (tables_dir / "tuning_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return tuning_payload


def build_maps_and_manifest(
    raw_paths: dict[str, Path],
    benchmarks_dir: Path,
    tuning_dir: Path,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for role, specs, out_dir in (
        ("reporting", REPORTING_SPECS, benchmarks_dir),
        ("tuning", TUNING_SPECS, tuning_dir),
    ):
        out_dir.mkdir(parents=True, exist_ok=True)
        for spec in specs:
            raw_path = raw_paths[spec["raw_name"]]
            raw_bytes = raw_path.read_bytes()
            raw_grid = load_movingai_map(raw_path)
            ds = downsample_grid(
                raw_grid,
                target_shape=TARGET_SHAPE,
                obstacle_threshold=CHOSEN_THRESHOLD,
            )
            sealed = seal_unreachable_pockets(ds)
            out_path = out_dir / spec["output_name"]
            save_movingai_map(sealed, out_path)
            entries.append(
                {
                    "role": role,
                    "family": spec["family"],
                    "description": spec["description"],
                    "raw_filename": spec["raw_name"],
                    "raw_sha256": _sha256_bytes(raw_bytes),
                    "raw_shape": [int(raw_grid.shape[0]), int(raw_grid.shape[1])],
                    "raw_free_cells": int(np.count_nonzero(raw_grid == 0)),
                    "downsampled_shape": [int(sealed.shape[0]), int(sealed.shape[1])],
                    "downsampled_free_before_seal": int(np.count_nonzero(ds == 0)),
                    "downsampled_free_after_seal": int(np.count_nonzero(sealed == 0)),
                    "output_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                }
            )

    manifest: dict[str, Any] = {
        "source_name": "Nathan Sturtevant Moving AI Lab 2D Grid / MAPF Benchmarks",
        "source_pages": [
            "https://movingai.com/benchmarks/grids.html",
            "https://movingai.com/benchmarks/mapf.html",
        ],
        "source_url": MOVINGAI_ZIP_URL,
        "license": (
            "Open Data Commons Attribution License v1.0 (ODC-By 1.0), "
            "https://opendatacommons.org/licenses/by/1-0/; "
            "Dragon Age: Origins and Dragon Age II game maps distributed by Moving AI Lab "
            "with BioWare permission for research and testing purposes."
        ),
        "citations": [
            "N. R. Sturtevant, Benchmarks for Grid-Based Pathfinding, IEEE TCIAIG, 4(2):144-148, 2012.",
            "R. Stern et al., Multi-Agent Pathfinding: Definitions, Variants, and Benchmarks, SoCS, pp. 151-158, 2019.",
        ],
        "downsampling_parameters": {
            "loader": "src/utils/map_loader.py:load_movingai_map",
            "downsampler": "src/utils/map_loader.py:downsample_grid",
            "pocket_sealer": "src/utils/map_loader.py:seal_unreachable_pockets",
            "writer": "src/utils/map_loader.py:save_movingai_map",
            "target_shape": list(TARGET_SHAPE),
            "obstacle_threshold": CHOSEN_THRESHOLD,
            "seal_unreachable_pockets": True,
        },
        "maps": entries,
    }
    (benchmarks_dir / "movingai_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and downsample real MovingAI maps and run disjoint tuning audit"
    )
    parser.add_argument("--benchmarks-dir", type=Path, default=PROJECT_ROOT / "benchmarks")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--skip-tuning", action="store_true")
    args = parser.parse_args()

    raw_dir = args.benchmarks_dir / "raw_movingai"
    tuning_dir = args.benchmarks_dir / "tuning"
    raw_paths = ensure_raw_maps(raw_dir, refresh=args.refresh)
    if not args.skip_tuning:
        run_tuning_audit(raw_paths, tuning_dir, args.results_dir)
    manifest = build_maps_and_manifest(raw_paths, args.benchmarks_dir, tuning_dir)
    print(f"Prepared {len(manifest['maps'])} downsampled MovingAI maps and manifest.")
    for entry in manifest["maps"]:
        print(
            f"  - [{entry['role']:9s}] {entry['output_path']} "
            f"(from {entry['raw_filename']} {entry['raw_shape'][0]}x{entry['raw_shape'][1]}, "
            f"free={entry['downsampled_free_after_seal']})"
        )


if __name__ == "__main__":
    main()
