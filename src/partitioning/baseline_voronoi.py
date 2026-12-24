"""
Voronoi and k-means area partitioning baselines for Multi-Robot CCPP.

Implements:
- Geodesic (BFS shortest-path) Voronoi partitioning (provably 4-connected).
- Euclidean and Manhattan Voronoi partitioning (standard geometric baselines).
- Lloyd k-means partitioning with Hungarian cluster-to-robot assignment.
- Partition connectivity & validity verification helpers.

Owned by Member 3.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import time
from typing import Any, Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.utils.map_loader import NEIGHBORS_4


@dataclass
class PartitionResult:
    """Standard container returned by area partitioning algorithms."""

    assignment: np.ndarray
    robot_starts: list[tuple[int, int]]
    method: str
    runtime_sec: float
    is_connected: bool
    all_starts_owned: bool
    cell_counts: list[int]
    disconnected_robots: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_inputs(
    grid: np.ndarray, robot_starts: list[tuple[int, int]]
) -> tuple[np.ndarray, int]:
    arr = np.asarray(grid)
    if arr.ndim != 2:
        raise ValueError("grid must be a 2D array")
    if not robot_starts:
        raise ValueError("robot_starts must be non-empty")

    h, w = arr.shape
    seen: set[tuple[int, int]] = set()
    for idx, (r, c) in enumerate(robot_starts):
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"Robot {idx} start {(r, c)} out of bounds {(h, w)}")
        if arr[r, c] != 0:
            raise ValueError(f"Robot {idx} start {(r, c)} is on an obstacle")
        if (r, c) in seen:
            raise ValueError(f"Duplicate robot start position {(r, c)}")
        seen.add((r, c))
    return arr, len(robot_starts)


def _is_robot_region_connected(
    assignment: np.ndarray, robot_id: int, start: tuple[int, int]
) -> tuple[bool, int]:
    """Return (is_single_connected_component_containing_start, total_cells_for_robot)."""
    mask = assignment == robot_id
    total = int(np.count_nonzero(mask))
    if total == 0:
        return False, 0
    if assignment[start[0], start[1]] != robot_id:
        return False, total

    h, w = assignment.shape
    visited = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque([start])
    visited[start[0], start[1]] = True
    reached = 0

    while queue:
        r, c = queue.popleft()
        reached += 1
        for dr, dc in NEIGHBORS_4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and mask[nr, nc]:
                visited[nr, nc] = True
                queue.append((nr, nc))

    return reached == total, total


def verify_partition(
    grid: np.ndarray, assignment: np.ndarray, robot_starts: list[tuple[int, int]]
) -> dict[str, Any]:
    """Verify partition coverage, start-cell ownership, and 4-connectivity per robot."""
    arr = np.asarray(grid)
    k = len(robot_starts)

    obstacles_clean = bool(np.all(assignment[arr != 0] == -1))
    free_mask = arr == 0
    assigned_free = int(np.count_nonzero((assignment >= 0) & free_mask))
    total_free = int(np.count_nonzero(free_mask))

    cell_counts: list[int] = []
    disconnected_robots: list[int] = []
    all_starts_owned = True

    for i, start in enumerate(robot_starts):
        if assignment[start[0], start[1]] != i:
            all_starts_owned = False
        connected, count = _is_robot_region_connected(assignment, i, start)
        cell_counts.append(count)
        if not connected:
            disconnected_robots.append(i)

    return {
        "obstacles_clean": obstacles_clean,
        "assigned_free_cells": assigned_free,
        "total_free_cells": total_free,
        "coverage_fraction": (assigned_free / total_free) if total_free > 0 else 1.0,
        "all_starts_owned": all_starts_owned,
        "is_connected": len(disconnected_robots) == 0,
        "disconnected_robots": disconnected_robots,
        "cell_counts": cell_counts,
    }


def multi_source_geodesic_distances(
    grid: np.ndarray, seeds: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact 4-connected shortest-path distances and lexicographic Voronoi owners.

    Level-by-level BFS starting with seeds ordered 0..k-1 ensures every cell is visited
    at most once in O(H * W) time, with exact tie-breaking by smallest seed index.
    """
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    owner = np.full((h, w), -1, dtype=np.int32)

    frontier: list[tuple[int, int]] = []
    for idx, (r, c) in enumerate(seeds):
        if grid[r, c] != 0:
            raise ValueError(f"Seed {idx} at {(r, c)} is not on a free cell")
        dist[r, c] = 0
        owner[r, c] = idx
        frontier.append((r, c))

    current_dist = 0
    while frontier:
        next_frontier: list[tuple[int, int]] = []
        current_dist += 1
        for r, c in frontier:
            own = int(owner[r, c])
            for dr, dc in NEIGHBORS_4:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == 0 and dist[nr, nc] == -1:
                    dist[nr, nc] = current_dist
                    owner[nr, nc] = own
                    next_frontier.append((nr, nc))
        frontier = next_frontier

    return owner, dist


def voronoi_partition(
    grid: np.ndarray,
    robot_starts: list[tuple[int, int]],
    metric: Literal["geodesic", "euclidean", "manhattan"] = "geodesic",
) -> PartitionResult:
    """
    Partition free cells of `grid` among `k` robots using a Voronoi diagram.

    Parameters
    ----------
    grid : np.ndarray
        2D occupancy grid (0=free, non-zero=obstacle).
    robot_starts : list[tuple[int, int]]
        Start positions `(row, col)` for each robot.
    metric : {"geodesic", "euclidean", "manhattan"}
        - "geodesic": shortest-path distance in 4-connected free grid (provably connected).
        - "euclidean": L2 straight-line distance (may produce disconnected regions around obstacles).
        - "manhattan": L1 distance (may produce disconnected regions around obstacles).
    """
    arr, k = _validate_inputs(grid, robot_starts)
    t0 = time.perf_counter()

    h, w = arr.shape
    assignment = np.full((h, w), -1, dtype=np.int32)
    extra_meta: dict[str, Any] = {"metric": metric}

    if metric == "geodesic":
        owner, dist = multi_source_geodesic_distances(arr, robot_starts)
        assignment = owner
        reachable_dists = dist[dist >= 0]
        extra_meta["max_geodesic_dist"] = int(reachable_dists.max()) if reachable_dists.size else 0
    elif metric in ("euclidean", "manhattan"):
        free_coords = np.argwhere(arr == 0)  # (N, 2)
        if free_coords.size > 0:
            starts_arr = np.asarray(robot_starts, dtype=np.float64)  # (k, 2)
            diff = free_coords[:, None, :] - starts_arr[None, :, :]  # (N, k, 2)
            if metric == "euclidean":
                dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
            else:
                dists = np.abs(diff[:, :, 0]) + np.abs(diff[:, :, 1])
            owners = np.argmin(dists, axis=1)
            assignment[free_coords[:, 0], free_coords[:, 1]] = owners.astype(np.int32)
    else:
        raise ValueError(f"Unsupported Voronoi metric: {metric!r}")

    runtime_sec = time.perf_counter() - t0
    stats = verify_partition(arr, assignment, robot_starts)

    return PartitionResult(
        assignment=assignment,
        robot_starts=list(robot_starts),
        method=f"voronoi_{metric}",
        runtime_sec=runtime_sec,
        is_connected=stats["is_connected"],
        all_starts_owned=stats["all_starts_owned"],
        cell_counts=stats["cell_counts"],
        disconnected_robots=stats["disconnected_robots"],
        metadata={**extra_meta, **stats},
    )


def repair_partition_connectivity(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: list[tuple[int, int]],
) -> np.ndarray:
    """
    Repair a potentially disconnected partition so every robot owns a single
    4-connected region containing its start cell and covering all reachable free cells.

    Step 1 keeps only each robot's 4-connected component containing `robot_starts[i]`.
    Step 2 absorbs remaining unassigned reachable free cells via multi-source geodesic
    expansion (tie-broken by smaller current region size), which preserves 4-connectivity
    because every newly assigned cell is 4-adjacent to an existing cell of that robot.
    """
    arr = np.asarray(grid)
    h, w = arr.shape
    k = len(robot_starts)
    repaired = np.full((h, w), -1, dtype=np.int32)
    counts = [0] * k

    # Step 1: retain start-connected components (starts always belong to their own robot)
    start_owner_at = {start: i for i, start in enumerate(robot_starts)}
    for i, start in enumerate(robot_starts):
        sr, sc = start
        if arr[sr, sc] != 0:
            continue
        repaired[sr, sc] = i
        counts[i] += 1
        queue: deque[tuple[int, int]] = deque([start])
        while queue:
            r, c = queue.popleft()
            for dr, dc in NEIGHBORS_4:
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < h
                    and 0 <= nc < w
                    and arr[nr, nc] == 0
                    and repaired[nr, nc] == -1
                    and assignment[nr, nc] == i
                    and start_owner_at.get((nr, nc), i) == i
                ):
                    repaired[nr, nc] = i
                    counts[i] += 1
                    queue.append((nr, nc))

    # Step 2: multi-source geodesic expansion from kept components
    # Priority key: (geodesic_dist_from_kept_component, current_region_size, robot_id)
    pq: list[tuple[int, int, int, int, int]] = []
    for r in range(h):
        for c in range(w):
            owner = int(repaired[r, c])
            if owner >= 0:
                for dr, dc in NEIGHBORS_4:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and arr[nr, nc] == 0 and repaired[nr, nc] == -1:
                        heapq.heappush(pq, (1, counts[owner], owner, nr, nc))

    while pq:
        dist, _, owner, r, c = heapq.heappop(pq)
        if repaired[r, c] != -1:
            continue
        repaired[r, c] = owner
        counts[owner] += 1
        for dr, dc in NEIGHBORS_4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and arr[nr, nc] == 0 and repaired[nr, nc] == -1:
                heapq.heappush(pq, (dist + 1, counts[owner], owner, nr, nc))

    return repaired


def kmeans_partition(
    grid: np.ndarray,
    robot_starts: list[tuple[int, int]],
    max_iters: int = 100,
    tol: float = 1e-4,
    ensure_start_ownership: bool = True,
    repair_connectivity: bool = False,
) -> PartitionResult:
    """
    Partition free cells using Lloyd k-means initialized at `robot_starts`,
    followed by minimum-cost Hungarian matching from clusters to robot starts.

    When `repair_connectivity=False` (default), unconstrained coordinate k-means may
    produce disconnected islands around obstacles. When `repair_connectivity=True`,
    `repair_partition_connectivity` guarantees 100% 4-connectivity and full coverage.
    """
    arr, k = _validate_inputs(grid, robot_starts)
    t0 = time.perf_counter()

    h, w = arr.shape
    assignment = np.full((h, w), -1, dtype=np.int32)

    # Restrict clustering to cells reachable from at least one robot start
    geodesic_owner, _ = multi_source_geodesic_distances(arr, robot_starts)
    reachable_coords = np.argwhere(geodesic_owner >= 0)
    if reachable_coords.size == 0:
        runtime_sec = time.perf_counter() - t0
        return PartitionResult(
            assignment=assignment,
            robot_starts=list(robot_starts),
            method="kmeans",
            runtime_sec=runtime_sec,
            is_connected=False,
            all_starts_owned=False,
            cell_counts=[0] * k,
            disconnected_robots=list(range(k)),
            metadata={"iterations": 0},
        )

    pts = reachable_coords.astype(np.float64)
    centroids = np.asarray(robot_starts, dtype=np.float64).copy()
    labels = np.zeros(len(pts), dtype=np.int32)
    iterations = 0
    inertia = 0.0

    for it in range(1, max_iters + 1):
        iterations = it
        diff = pts[:, None, :] - centroids[None, :, :]
        sq_dists = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(sq_dists, axis=1).astype(np.int32)

        new_centroids = centroids.copy()
        for cid in range(k):
            mask = new_labels == cid
            if np.any(mask):
                new_centroids[cid] = np.mean(pts[mask], axis=0)
            else:
                # Re-seed empty cluster at the point farthest from its assigned centroid
                min_sq = np.min(sq_dists, axis=1)
                farthest_idx = int(np.argmax(min_sq))
                new_centroids[cid] = pts[farthest_idx]

        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
        centroids = new_centroids
        if it > 1 and np.array_equal(labels, new_labels) and shift <= tol:
            labels = new_labels
            break
        labels = new_labels
        if shift <= tol:
            break

    final_sq = np.sum((pts[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    inertia = float(np.sum(final_sq[np.arange(len(pts)), labels]))

    # Match clusters 1-to-1 to robot starts via Hungarian algorithm
    starts_arr = np.asarray(robot_starts, dtype=np.float64)
    cost_matrix = np.linalg.norm(starts_arr[:, None, :] - centroids[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    cluster_to_robot = {int(c): int(r) for r, c in zip(row_ind, col_ind)}

    mapped_labels = np.array([cluster_to_robot[int(c)] for c in labels], dtype=np.int32)
    assignment[reachable_coords[:, 0], reachable_coords[:, 1]] = mapped_labels

    if ensure_start_ownership:
        for i, (sr, sc) in enumerate(robot_starts):
            assignment[sr, sc] = i

    if repair_connectivity:
        assignment = repair_partition_connectivity(arr, assignment, robot_starts)

    runtime_sec = time.perf_counter() - t0
    stats = verify_partition(arr, assignment, robot_starts)

    return PartitionResult(
        assignment=assignment,
        robot_starts=list(robot_starts),
        method="kmeans_connected" if repair_connectivity else "kmeans",
        runtime_sec=runtime_sec,
        is_connected=stats["is_connected"],
        all_starts_owned=stats["all_starts_owned"],
        cell_counts=stats["cell_counts"],
        disconnected_robots=stats["disconnected_robots"],
        metadata={
            "iterations": iterations,
            "inertia": inertia,
            "repair_connectivity": repair_connectivity,
            **stats,
        },
    )
