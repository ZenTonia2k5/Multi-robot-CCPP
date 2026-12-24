"""
Standard Multi-Robot CCPP evaluation metrics, conflict checker, and valid lower bounds.

Metrics implemented (Multi-robot CCPP: partitioning + STC and min-max tree cover, Section 3.1):
- Makespan (max path length across robots)
- Total path length (sum of path lengths)
- Workload balance (balance ratio, CV, Jain's fairness index, area balance)
- Coverage (%) and overlap (%)
- Turn count (90-deg turns and 180-deg reversals)
- Remaining conflicts (vertex and edge-swap collisions)
- Analytical lower bounds (open-walk & closed-tour) + small-instance MILP lower bound
- Optimality gap (%) and approximation ratio

Owned by Member 3.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from src.utils.map_loader import NEIGHBORS_4, connected_components_4

Cell = tuple[int, int]
Path = Sequence[Cell]


@dataclass
class LowerBoundResult:
    """Valid lower bounds for a multi-robot CCPP instance."""

    num_free_cells: int
    num_robots: int
    lb_area_open: int
    lb_eccentricity_open: int
    lb_makespan_open: int
    lb_total_open: int
    lb_area_closed: int
    lb_eccentricity_closed: int
    lb_makespan_closed: int
    lb_total_closed: int
    lb_mip_open: int | None = None
    lb_mip_closed: int | None = None


@dataclass
class CCPPMetrics:
    """Complete evaluation summary for a multi-robot CCPP solution."""

    makespan: int
    total_length: int
    per_robot_lengths: list[int]
    coverage_pct: float
    covered_cells: int
    total_free_cells: int
    overlap_pct: float
    total_turns: int
    max_turns_per_robot: int
    per_robot_turns: list[int]
    workload_balance_ratio: float
    workload_cv: float
    jains_fairness_index: float
    area_balance_ratio: float | None
    vertex_conflicts: int
    edge_conflicts: int
    remaining_conflicts: int
    runtime_sec: float
    peak_memory_mb: float
    lower_bounds: LowerBoundResult
    optimality_gap_pct: float | None
    optimality_gap_vs_lb_pct: float | None
    approx_ratio_vs_lb: float | None
    is_closed_tour: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Flatten scalar metrics into a dictionary for CSV/JSON serialization."""
        return {
            "makespan": self.makespan,
            "total_length": self.total_length,
            "coverage_pct": self.coverage_pct,
            "covered_cells": self.covered_cells,
            "total_free_cells": self.total_free_cells,
            "overlap_pct": self.overlap_pct,
            "total_turns": self.total_turns,
            "max_turns_per_robot": self.max_turns_per_robot,
            "workload_balance_ratio": self.workload_balance_ratio,
            "workload_cv": self.workload_cv,
            "jains_fairness_index": self.jains_fairness_index,
            "area_balance_ratio": self.area_balance_ratio,
            "vertex_conflicts": self.vertex_conflicts,
            "edge_conflicts": self.edge_conflicts,
            "remaining_conflicts": self.remaining_conflicts,
            "runtime_sec": self.runtime_sec,
            "peak_memory_mb": self.peak_memory_mb,
            "lb_makespan_open": self.lower_bounds.lb_makespan_open,
            "lb_makespan_closed": self.lower_bounds.lb_makespan_closed,
            "lb_mip_open": self.lower_bounds.lb_mip_open,
            "lb_mip_closed": self.lower_bounds.lb_mip_closed,
            "optimality_gap_pct": self.optimality_gap_pct,
            "optimality_gap_vs_lb_pct": self.optimality_gap_vs_lb_pct,
            "approx_ratio_vs_lb": self.approx_ratio_vs_lb,
            "is_closed_tour": self.is_closed_tour,
        }


def path_length(path: Path) -> int:
    """Return number of step transitions in a path (`max(0, len(path) - 1)`)."""
    return max(0, len(path) - 1)


def count_turns(path: Path) -> int:
    """
    Count directional turns along a grid path.

    Consecutive identical positions (wait steps) are ignored when determining heading.
    A 90-degree change counts as 1 turn; a 180-degree reversal counts as 2 turns.
    """
    if len(path) < 3:
        return 0

    headings: list[tuple[int, int]] = []
    for i in range(len(path) - 1):
        dr = path[i + 1][0] - path[i][0]
        dc = path[i + 1][1] - path[i][1]
        if dr == 0 and dc == 0:
            continue
        headings.append((int(np.sign(dr)), int(np.sign(dc))))

    turns = 0
    for i in range(len(headings) - 1):
        h1, h2 = headings[i], headings[i + 1]
        if h1 == h2:
            continue
        if h1[0] == -h2[0] and h1[1] == -h2[1]:
            turns += 2  # 180-degree U-turn
        else:
            turns += 1  # 90-degree (or non-collinear) turn
    return turns


def count_path_conflicts(paths: Sequence[Path]) -> tuple[int, int, int]:
    """
    Count vertex and edge-swap conflicts across timed robot paths.

    Robots that finish early are assumed to stay at their terminal cell until `makespan`.
    Returns `(vertex_conflicts, edge_conflicts, total_conflicts)`.
    """
    if len(paths) <= 1:
        return 0, 0, 0

    max_len = max((len(p) for p in paths), default=0)
    if max_len == 0:
        return 0, 0, 0

    def pos_at(path: Path, t: int) -> Cell | None:
        if not path:
            return None
        return path[t] if t < len(path) else path[-1]

    vertex_conflicts = 0
    edge_conflicts = 0

    for t in range(max_len):
        positions = [pos_at(p, t) for p in paths]
        for i in range(len(paths)):
            if positions[i] is None:
                continue
            for j in range(i + 1, len(paths)):
                if positions[j] is None:
                    continue
                if positions[i] == positions[j]:
                    vertex_conflicts += 1

    for t in range(max_len - 1):
        for i in range(len(paths)):
            u_i = pos_at(paths[i], t)
            v_i = pos_at(paths[i], t + 1)
            if u_i is None or v_i is None or u_i == v_i:
                continue
            for j in range(i + 1, len(paths)):
                u_j = pos_at(paths[j], t)
                v_j = pos_at(paths[j], t + 1)
                if u_j is None or v_j is None or u_j == v_j:
                    continue
                if u_i == v_j and v_i == u_j:
                    edge_conflicts += 1

    return vertex_conflicts, edge_conflicts, vertex_conflicts + edge_conflicts


def _bfs_distance_from_start(grid: np.ndarray, start: Cell) -> np.ndarray:
    """Single-source 4-connected BFS shortest-path distance matrix (`-1` if unreachable)."""
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    sr, sc = start
    if grid[sr, sc] != 0:
        return dist
    dist[sr, sc] = 0
    queue: deque[Cell] = deque([(sr, sc)])
    while queue:
        r, c = queue.popleft()
        nd = int(dist[r, c]) + 1
        for dr, dc in NEIGHBORS_4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == 0 and dist[nr, nc] == -1:
                dist[nr, nc] = nd
                queue.append((nr, nc))
    return dist


def compute_mip_lower_bound(
    grid: np.ndarray,
    robot_starts: list[Cell],
    closed_tour: bool = False,
    max_cells: int = 80,
    time_limit_sec: float = 5.0,
) -> int | None:
    """
    Solve an assignment MILP relaxation on small instances (`N <= max_cells`) for a tighter
    valid lower bound on makespan:

        min  M
        s.t. sum_i x_{i,v} = 1                  for all reachable free cells v
             x_{i, s_i} = 1                     for all robots i
             sum_v x_{i,v} - offset <= M        for all i  (offset=1 open, 0 closed*)
             d(s_i, v) * m * x_{i,v} <= M       for all i, v (m=1 open, 2 closed)

    *When `N > k`, any robot covering >= 2 cells in a closed tour takes >= |V_i| steps.
    Returns `None` if `N > max_cells` or solver fails.
    """
    arr = np.asarray(grid)
    k = len(robot_starts)
    if k == 0:
        return None

    dists = np.stack([_bfs_distance_from_start(arr, s) for s in robot_starts], axis=0)
    reachable_mask = np.any(dists >= 0, axis=0)
    cells = [tuple(map(int, rc)) for rc in np.argwhere(reachable_mask)]
    n = len(cells)
    if n == 0:
        return 0
    if n > max_cells:
        return None

    if n <= k:
        return 0

    cell_to_idx = {cell: idx for idx, cell in enumerate(cells)}
    # Decision vars: x_{i, v} for i in 0..k-1, v in 0..n-1, followed by M
    num_x = k * n
    num_vars = num_x + 1
    m_idx = num_vars - 1

    c_obj = np.zeros(num_vars, dtype=np.float64)
    c_obj[m_idx] = 1.0

    integrality = np.ones(num_vars, dtype=int)
    integrality[m_idx] = 0

    lb = np.zeros(num_vars, dtype=np.float64)
    ub = np.ones(num_vars, dtype=np.float64)
    ub[m_idx] = float(2 * n)

    # Fix start cells and disallow unreachable (robot, cell) pairs
    for i, s in enumerate(robot_starts):
        s_idx = cell_to_idx.get(s)
        if s_idx is not None:
            lb[i * n + s_idx] = 1.0
        for v_idx, (r, c_pos) in enumerate(cells):
            if dists[i, r, c_pos] < 0:
                ub[i * n + v_idx] = 0.0

    rows_A: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    # 1. Coverage constraints: sum_i x_{i, v} == 1
    for v_idx in range(n):
        row = np.zeros(num_vars, dtype=np.float64)
        for i in range(k):
            row[i * n + v_idx] = 1.0
        rows_A.append(row)
        lbs.append(1.0)
        ubs.append(1.0)

    # 2. Area constraints:
    # Open walk: sum_v x_{i,v} - M <= 1
    # Closed tour: if |V_i| >= 2, length >= |V_i|. Since |V_i|=1 gives length 0,
    # and we only need sum_v x_{i,v} - M <= 1 when |V_i|=1 (or 0 otherwise),
    # note sum_v x_{i,v} - 1 <= M is always valid, and if n > k, the max-loaded robot
    # MUST have |V_i| >= 2, where length >= |V_i|! Using `<= 0` for the maximum
    # is valid whenever max |V_i| >= 2 (i.e. n > k), wait: for a robot with |V_i|=1,
    # sum_v x_{i,v} = 1 <= M holds automatically as long as M >= 1 (which holds since n > k => max >= 2 => M >= 2)!
    area_rhs = 0.0 if (closed_tour and n > k) else 1.0
    for i in range(k):
        row = np.zeros(num_vars, dtype=np.float64)
        row[i * n : (i + 1) * n] = 1.0
        row[m_idx] = -1.0
        rows_A.append(row)
        lbs.append(-np.inf)
        ubs.append(area_rhs)

    # 3. Distance constraints: mult * d(s_i, v) * x_{i, v} - M <= 0
    mult = 2.0 if closed_tour else 1.0
    for i in range(k):
        for v_idx, (r, c_pos) in enumerate(cells):
            d = int(dists[i, r, c_pos])
            if d > 0:
                row = np.zeros(num_vars, dtype=np.float64)
                row[i * n + v_idx] = mult * float(d)
                row[m_idx] = -1.0
                rows_A.append(row)
                lbs.append(-np.inf)
                ubs.append(0.0)

    A = np.vstack(rows_A)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, lbs, ubs),
        options={"time_limit": time_limit_sec},
    )
    if not res.success:
        return None
    val = int(np.ceil(float(res.fun) - 1e-6))
    if closed_tour and n > k and val % 2 == 1:
        # Bipartite grid graph: any closed walk of length >= 2 has even length
        val += 1
    return max(0, val)


def compute_lower_bounds(
    grid: np.ndarray,
    robot_starts: list[Cell],
    include_mip: bool = True,
    mip_max_cells: int = 80,
) -> LowerBoundResult:
    """
    Compute mathematically proven valid lower bounds for multi-robot CCPP on `grid`.

    Both open-walk and closed-tour (e.g. STC) bounds are computed.
    """
    arr = np.asarray(grid)
    k = len(robot_starts)
    if k == 0:
        raise ValueError("robot_starts must be non-empty")

    # Determine all cells reachable from at least one robot start
    min_dist = np.full(arr.shape, np.inf, dtype=np.float64)
    for s in robot_starts:
        d = _bfs_distance_from_start(arr, s)
        valid = d >= 0
        min_dist[valid] = np.minimum(min_dist[valid], d[valid])

    reachable = np.isfinite(min_dist)
    n = int(np.count_nonzero(reachable))
    if n == 0:
        return LowerBoundResult(0, k, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    max_min_dist = int(np.max(min_dist[reachable]))
    ceil_n_over_k = int((n + k - 1) // k)

    # Open-walk lower bounds
    lb_area_open = max(0, ceil_n_over_k - 1)
    lb_ecc_open = max_min_dist
    lb_makespan_open = max(lb_area_open, lb_ecc_open)
    lb_total_open = max(0, n - len(set(robot_starts)))

    # Closed-tour lower bounds (grid is bipartite => closed tour covering >= 2 cells is even)
    if n <= len(set(robot_starts)):
        lb_area_closed = 0
        lb_total_closed = 0
    else:
        lb_area_closed = ceil_n_over_k
        if lb_area_closed >= 2 and lb_area_closed % 2 == 1:
            lb_area_closed += 1
        lb_total_closed = max(0, n - len(set(robot_starts)) + 1)

    lb_ecc_closed = 2 * max_min_dist
    lb_makespan_closed = max(lb_area_closed, lb_ecc_closed)

    lb_mip_open: int | None = None
    lb_mip_closed: int | None = None
    if include_mip and n <= mip_max_cells:
        lb_mip_open = compute_mip_lower_bound(
            arr, robot_starts, closed_tour=False, max_cells=mip_max_cells
        )
        lb_mip_closed = compute_mip_lower_bound(
            arr, robot_starts, closed_tour=True, max_cells=mip_max_cells
        )

    return LowerBoundResult(
        num_free_cells=n,
        num_robots=k,
        lb_area_open=lb_area_open,
        lb_eccentricity_open=lb_ecc_open,
        lb_makespan_open=lb_makespan_open,
        lb_total_open=lb_total_open,
        lb_area_closed=lb_area_closed,
        lb_eccentricity_closed=lb_ecc_closed,
        lb_makespan_closed=lb_makespan_closed,
        lb_total_closed=lb_total_closed,
        lb_mip_open=lb_mip_open,
        lb_mip_closed=lb_mip_closed,
    )


def evaluate_ccpp_solution(
    grid: np.ndarray,
    paths: Sequence[Path],
    robot_starts: list[Cell],
    assignment: np.ndarray | None = None,
    runtime_sec: float = 0.0,
    peak_memory_mb: float = 0.0,
    is_closed_tour: bool = False,
    include_mip_lb: bool = True,
) -> CCPPMetrics:
    """Compute all standard Multi-Robot CCPP metrics and optimality gap."""
    arr = np.asarray(grid)
    k = len(robot_starts)
    if len(paths) != k:
        raise ValueError(f"Expected {k} paths, got {len(paths)}")

    lengths = [path_length(p) for p in paths]
    turns = [count_turns(p) for p in paths]

    makespan = max(lengths, default=0)
    total_length = sum(lengths)
    total_turns = sum(turns)
    max_turns = max(turns, default=0)

    # Coverage and overlap over reachable free cells
    comps = connected_components_4(arr)
    free_cells = set()
    for comp in comps:
        comp_set = set(comp)
        if any(s in comp_set for s in robot_starts):
            free_cells.update(comp_set)

    total_free = len(free_cells)
    visited_unique: set[Cell] = set()
    total_visits = 0
    for p in paths:
        for cell in p:
            if cell in free_cells:
                visited_unique.add(cell)
                total_visits += 1

    covered_cells = len(visited_unique)
    coverage_pct = (100.0 * covered_cells / total_free) if total_free > 0 else 100.0
    overlap_pct = (
        100.0 * (total_visits - covered_cells) / covered_cells
        if covered_cells > 0
        else 0.0
    )

    # Workload balance metrics
    len_arr = np.asarray(lengths, dtype=np.float64)
    mean_len = float(np.mean(len_arr)) if len_arr.size else 0.0
    std_len = float(np.std(len_arr)) if len_arr.size else 0.0
    sum_sq = float(np.sum(len_arr ** 2))
    if mean_len > 0:
        workload_balance_ratio = float(makespan / mean_len)
        workload_cv = float(std_len / mean_len)
        jains_fairness = float((total_length ** 2) / (k * sum_sq)) if sum_sq > 0 else 1.0
    else:
        workload_balance_ratio = 1.0
        workload_cv = 0.0
        jains_fairness = 1.0

    area_balance_ratio: float | None = None
    if assignment is not None:
        counts = [int(np.count_nonzero(assignment == i)) for i in range(k)]
        mean_area = float(np.mean(counts)) if counts else 0.0
        if mean_area > 0:
            area_balance_ratio = float(max(counts) / mean_area)

    v_conf, e_conf, tot_conf = count_path_conflicts(paths)
    lbs = compute_lower_bounds(arr, robot_starts, include_mip=include_mip_lb)

    ref_lb = lbs.lb_makespan_closed if is_closed_tour else lbs.lb_makespan_open
    mip_lb = lbs.lb_mip_closed if is_closed_tour else lbs.lb_mip_open
    best_lb = max(ref_lb, mip_lb) if mip_lb is not None else ref_lb

    if makespan > 0 and best_lb > 0:
        optimality_gap_pct = 100.0 * (makespan - best_lb) / makespan
        optimality_gap_vs_lb_pct = 100.0 * (makespan - best_lb) / best_lb
        approx_ratio = makespan / best_lb
    elif makespan == 0 and best_lb == 0:
        optimality_gap_pct = 0.0
        optimality_gap_vs_lb_pct = 0.0
        approx_ratio = 1.0
    else:
        optimality_gap_pct = None
        optimality_gap_vs_lb_pct = None
        approx_ratio = None

    return CCPPMetrics(
        makespan=makespan,
        total_length=total_length,
        per_robot_lengths=lengths,
        coverage_pct=coverage_pct,
        covered_cells=covered_cells,
        total_free_cells=total_free,
        overlap_pct=overlap_pct,
        total_turns=total_turns,
        max_turns_per_robot=max_turns,
        per_robot_turns=turns,
        workload_balance_ratio=workload_balance_ratio,
        workload_cv=workload_cv,
        jains_fairness_index=jains_fairness,
        area_balance_ratio=area_balance_ratio,
        vertex_conflicts=v_conf,
        edge_conflicts=e_conf,
        remaining_conflicts=tot_conf,
        runtime_sec=runtime_sec,
        peak_memory_mb=peak_memory_mb,
        lower_bounds=lbs,
        optimality_gap_pct=optimality_gap_pct,
        optimality_gap_vs_lb_pct=optimality_gap_vs_lb_pct,
        approx_ratio_vs_lb=approx_ratio,
        is_closed_tour=is_closed_tour,
    )
