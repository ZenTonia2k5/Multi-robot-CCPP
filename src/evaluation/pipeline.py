"""
End-to-end Multi-Robot CCPP evaluation pipeline & algorithm adapters.

Connects area partitioning (Member 3 Voronoi/k-means baselines, or Member 1 DARP
once implemented) with per-robot coverage path planning (Member 2 STC once
implemented, or a built-in turn-aware spanning-tree DFS fallback for standalone
benchmarking) and computes all standard metrics and lower bounds.

Owned by Member 3.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import importlib
import time
import tracemalloc
from typing import Any

import numpy as np

from src.evaluation.metrics import CCPPMetrics, Cell, evaluate_ccpp_solution
from src.partitioning.baseline_voronoi import (
    PartitionResult,
    kmeans_partition,
    voronoi_partition,
)
from src.utils.map_loader import NEIGHBORS_4


@dataclass
class PipelineRunResult:
    """Full output of a single (map, k, seed, partitioner, planner) run."""

    partition: PartitionResult
    paths: list[list[Cell]]
    metrics: CCPPMetrics
    planner_used: str


def is_darp_available() -> bool:
    """Return True if Member 1 has implemented a usable DARP entry point."""
    try:
        mod = importlib.import_module("src.partitioning.darp")
    except Exception:
        return False
    return any(
        hasattr(mod, attr) for attr in ("darp_partition", "solve_darp", "run_darp", "DARP")
    )


def is_stc_available() -> bool:
    """Return True if Member 2 has implemented a usable STC entry point."""
    try:
        mod = importlib.import_module("src.coverage.stc")
    except Exception:
        return False
    return any(
        hasattr(mod, attr)
        for attr in ("stc_cover", "plan_stc", "plan_coverage", "generate_stc_paths", "STC")
    )


def run_partitioner(
    method: str,
    grid: np.ndarray,
    robot_starts: list[Cell],
    **kwargs: Any,
) -> PartitionResult:
    """Dispatch to a registered partitioning method."""
    if method == "voronoi_geodesic":
        return voronoi_partition(grid, robot_starts, metric="geodesic")
    if method == "voronoi_euclidean":
        return voronoi_partition(grid, robot_starts, metric="euclidean")
    if method == "voronoi_manhattan":
        return voronoi_partition(grid, robot_starts, metric="manhattan")
    if method == "kmeans":
        return kmeans_partition(grid, robot_starts, **kwargs)
    if method == "kmeans_connected":
        return kmeans_partition(grid, robot_starts, repair_connectivity=True, **kwargs)
    if method == "darp":
        mod = importlib.import_module("src.partitioning.darp")
        for fn_name in ("darp_partition", "solve_darp", "run_darp"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                res = fn(grid, robot_starts, **kwargs)
                if isinstance(res, PartitionResult):
                    return res
                assignment = np.asarray(res, dtype=np.int32)
                from src.partitioning.baseline_voronoi import verify_partition

                stats = verify_partition(grid, assignment, robot_starts)
                return PartitionResult(
                    assignment=assignment,
                    robot_starts=list(robot_starts),
                    method="darp",
                    runtime_sec=0.0,
                    is_connected=stats["is_connected"],
                    all_starts_owned=stats["all_starts_owned"],
                    cell_counts=stats["cell_counts"],
                    disconnected_robots=stats["disconnected_robots"],
                    metadata=stats,
                )
        raise NotImplementedError(
            "Member 1's DARP is not implemented yet in src/partitioning/darp.py"
        )
    raise ValueError(f"Unknown partitioning method: {method!r}")


def _turn_aware_dfs_coverage(
    grid: np.ndarray,
    allowed_mask: np.ndarray,
    start: Cell,
    closed_tour: bool = False,
) -> list[Cell]:
    """
    Generate a valid 4-connected grid coverage path inside `allowed_mask` from `start`.

    Uses iterative DFS with heading-persistence neighbor ordering (straight ahead first)
    to reduce unnecessary turns. If `closed_tour=False`, trims the trailing return-to-root
    backtracking tail after the last newly discovered cell (open-walk coverage).
    """
    h, w = grid.shape
    if not allowed_mask[start[0], start[1]]:
        return [start]

    visited = np.zeros((h, w), dtype=bool)
    visited[start[0], start[1]] = True
    path: list[Cell] = [start]
    last_new_idx = 0

    def ordered_neighbors(cur: Cell, heading: tuple[int, int] | None) -> list[Cell]:
        cands: list[Cell] = []
        for dr, dc in NEIGHBORS_4:
            nr, nc = cur[0] + dr, cur[1] + dc
            if (
                0 <= nr < h
                and 0 <= nc < w
                and grid[nr, nc] == 0
                and allowed_mask[nr, nc]
                and not visited[nr, nc]
            ):
                cands.append((nr, nc))
        if heading is not None and len(cands) > 1:
            cands.sort(
                key=lambda nxt: (
                    0 if (nxt[0] - cur[0], nxt[1] - cur[1]) == heading else 1
                )
            )
        return cands

    # Stack frames: (cell, parent_cell_or_None)
    stack: list[tuple[Cell, Cell | None]] = [(start, None)]
    heading: tuple[int, int] | None = None

    while stack:
        cur, parent = stack[-1]
        nbrs = ordered_neighbors(cur, heading)
        if nbrs:
            nxt = nbrs[0]
            visited[nxt[0], nxt[1]] = True
            heading = (nxt[0] - cur[0], nxt[1] - cur[1])
            path.append(nxt)
            last_new_idx = len(path) - 1
            stack.append((nxt, cur))
        else:
            stack.pop()
            if parent is not None:
                heading = (parent[0] - cur[0], parent[1] - cur[1])
                path.append(parent)

    if not closed_tour:
        return path[: last_new_idx + 1]
    return path


def _try_member2_stc(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: list[Cell],
    closed_tour: bool = True,
) -> list[list[Cell]] | None:
    """Invoke Member 2's STC planner if implemented in `src/coverage/stc.py`."""
    if not is_stc_available():
        return None
    import inspect

    mod = importlib.import_module("src.coverage.stc")
    for fn_name in ("stc_cover", "plan_stc", "plan_coverage", "generate_stc_paths"):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            if "closed_tour" in sig.parameters:
                return [list(p) for p in fn(grid, assignment, robot_starts, closed_tour=closed_tour)]
            return [list(p) for p in fn(grid, assignment, robot_starts)]
    return None


def plan_coverage_paths(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: list[Cell],
    planner: str = "auto",
    closed_tour: bool | None = None,
) -> tuple[list[list[Cell]], str, bool]:
    """
    Plan coverage paths for all robots given a grid partition.

    When `closed_tour is None`, defaults to `True` for STC (closed tour) and `False`
    for the DFS spanning-tree fallback.
    Returns `(paths, planner_used, used_closed_tour)`.
    """
    if planner in ("auto", "stc"):
        stc_closed = True if closed_tour is None else closed_tour
        stc_paths = _try_member2_stc(grid, assignment, robot_starts, closed_tour=stc_closed)
        if stc_paths is not None:
            return stc_paths, "stc", stc_closed
        if planner == "stc":
            raise NotImplementedError(
                "Member 2's STC is not implemented yet in src/coverage/stc.py"
            )

    dfs_closed = False if closed_tour is None else closed_tour
    paths: list[list[Cell]] = []
    for i, start in enumerate(robot_starts):
        mask = assignment == i
        paths.append(
            _turn_aware_dfs_coverage(grid, mask, start, closed_tour=dfs_closed)
        )
    return paths, "dfs_spanning_tree", dfs_closed


def run_ccpp_pipeline(
    grid: np.ndarray,
    robot_starts: list[Cell],
    partitioner: str = "voronoi_geodesic",
    planner: str = "auto",
    closed_tour: bool | None = None,
    include_mip_lb: bool = True,
) -> PipelineRunResult:
    """
    Execute partitioning + coverage path planning + full metric & lower-bound evaluation,
    measuring wall-clock runtime and peak Python memory allocation.
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    partition = run_partitioner(partitioner, grid, robot_starts)
    paths, planner_used, used_closed = plan_coverage_paths(
        grid,
        partition.assignment,
        robot_starts,
        planner=planner,
        closed_tour=closed_tour,
    )

    total_runtime = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics = evaluate_ccpp_solution(
        grid=grid,
        paths=paths,
        robot_starts=robot_starts,
        assignment=partition.assignment,
        runtime_sec=total_runtime,
        peak_memory_mb=peak_bytes / (1024.0 * 1024.0),
        is_closed_tour=used_closed,
        include_mip_lb=include_mip_lb,
    )
    return PipelineRunResult(
        partition=partition,
        paths=paths,
        metrics=metrics,
        planner_used=planner_used,
    )
