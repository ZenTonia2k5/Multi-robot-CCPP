"""
Turn-minimizing Spanning Tree Coverage (TMSTC*) and trajectory smoothing.

Optimizes coarse spanning trees via an exact 4-bit local turn lookup table,
orientation-biased greedy Kruskal construction, 1-edge-swap local search, and
fine-grid path smoothing over partitions from Member 1/3, evaluated by Member 3's
turn and CCPP metrics.

Owned by Member 2.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import time
from typing import Any, Literal, Sequence

import numpy as np

from src.evaluation.metrics import Cell, count_turns, evaluate_ccpp_solution, path_length
from src.utils.map_loader import NEIGHBORS_4

MegaCell = tuple[int, int]
CoarseEdge = tuple[MegaCell, MegaCell]

COARSE_DIRS: tuple[tuple[int, int, int, int], ...] = (
    (-1, 0, 8, 4),
    (1, 0, 4, 8),
    (0, -1, 2, 1),
    (0, 1, 1, 2),
)


def _compute_node_turns_lut() -> tuple[int, ...]:
    lut: list[int] = []
    for mask in range(16):
        n = (mask >> 3) & 1
        s = (mask >> 2) & 1
        w = (mask >> 1) & 1
        e = mask & 1
        turns = int(n == w) + int(n == e) + int(s == w) + int(s == e)
        lut.append(turns)
    return tuple(lut)


NODE_TURNS_LUT: tuple[int, ...] = _compute_node_turns_lut()


@dataclass
class TurnReductionStats:
    initial_tree_turns: int
    optimized_tree_turns: int
    local_search_swaps: int
    orientation_chosen: str
    runtime_sec: float


@dataclass
class TurnComparisonRow:
    planner_name: str
    makespan: int
    total_length: int
    total_turns: int
    max_turns_per_robot: int
    turn_reduction_vs_bfs_pct: float
    turn_reduction_vs_dfs_pct: float
    coverage_pct: float
    overlap_pct: float
    workload_balance_ratio: float
    remaining_conflicts: int
    runtime_sec: float


def canonical_coarse_edge(a: MegaCell, b: MegaCell) -> CoarseEdge:
    return (a, b) if a <= b else (b, a)


def _edge_bits(u: MegaCell, v: MegaCell) -> tuple[int, int]:
    dr = v[0] - u[0]
    dc = v[1] - u[1]
    if dr == -1 and dc == 0:
        return 8, 4
    if dr == 1 and dc == 0:
        return 4, 8
    if dr == 0 and dc == -1:
        return 2, 1
    if dr == 0 and dc == 1:
        return 1, 2
    raise ValueError(f"Non-adjacent coarse cells: {u} and {v}")


def compute_tree_turn_cost(
    megacells: Sequence[MegaCell],
    tree_edges: Sequence[CoarseEdge],
) -> int:
    if not megacells:
        return 0
    masks: dict[MegaCell, int] = {m: 0 for m in megacells}
    for u, v in tree_edges:
        bu, bv = _edge_bits(u, v)
        masks[u] |= bu
        masks[v] |= bv
    return sum(NODE_TURNS_LUT[masks[m]] for m in megacells)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def build_greedy_turn_kruskal(
    megacells: Sequence[MegaCell],
    orientation: Literal["horizontal", "vertical"] = "horizontal",
) -> list[CoarseEdge]:
    n = len(megacells)
    if n <= 1:
        return []

    idx_of: dict[MegaCell, int] = {m: i for i, m in enumerate(megacells)}
    candidate_edges: list[tuple[int, int, int, int, int]] = []
    for ui, u in enumerate(megacells):
        for dr, dc, bu, bv in ((0, 1, 1, 2), (1, 0, 4, 8)):
            v = (u[0] + dr, u[1] + dc)
            vi = idx_of.get(v)
            if vi is not None:
                is_horiz = 1 if dr == 0 else 0
                orient_bias = 0 if (
                    (orientation == "horizontal" and is_horiz == 1)
                    or (orientation == "vertical" and is_horiz == 0)
                ) else 1
                candidate_edges.append((ui, vi, bu, bv, orient_bias))

    masks = [0] * n
    uf = _UnionFind(n)

    def marginal_delta(ui: int, vi: int, bu: int, bv: int) -> int:
        before = NODE_TURNS_LUT[masks[ui]] + NODE_TURNS_LUT[masks[vi]]
        after = NODE_TURNS_LUT[masks[ui] | bu] + NODE_TURNS_LUT[masks[vi] | bv]
        return after - before

    heap: list[tuple[int, int, int]] = []
    for e_idx, (ui, vi, bu, bv, orient_bias) in enumerate(candidate_edges):
        d = marginal_delta(ui, vi, bu, bv)
        heapq.heappush(heap, (d, orient_bias, e_idx))

    chosen: list[CoarseEdge] = []
    while heap and len(chosen) < n - 1:
        popped_delta, orient_bias, e_idx = heapq.heappop(heap)
        ui, vi, bu, bv, _ = candidate_edges[e_idx]
        if uf.find(ui) == uf.find(vi):
            continue
        cur_delta = marginal_delta(ui, vi, bu, bv)
        if cur_delta != popped_delta:
            heapq.heappush(heap, (cur_delta, orient_bias, e_idx))
            continue
        uf.union(ui, vi)
        masks[ui] |= bu
        masks[vi] |= bv
        chosen.append(canonical_coarse_edge(megacells[ui], megacells[vi]))

    return chosen


def local_search_tree_turns(
    megacells: Sequence[MegaCell],
    tree_edges: Sequence[CoarseEdge],
    max_swaps: int = 250,
) -> tuple[list[CoarseEdge], int]:
    n = len(megacells)
    if n <= 2 or len(tree_edges) != n - 1 or max_swaps <= 0:
        return list(tree_edges), 0

    idx_of: dict[MegaCell, int] = {m: i for i, m in enumerate(megacells)}
    all_adj_edges: list[tuple[int, int, int, int]] = []
    for ui, u in enumerate(megacells):
        for dr, dc, bu, bv in ((0, 1, 1, 2), (1, 0, 4, 8)):
            v = (u[0] + dr, u[1] + dc)
            vi = idx_of.get(v)
            if vi is not None:
                all_adj_edges.append((ui, vi, bu, bv))

    tree_set: set[tuple[int, int]] = set()
    masks = [0] * n
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]

    for u_cell, v_cell in tree_edges:
        ui, vi = idx_of[u_cell], idx_of[v_cell]
        bu, bv = _edge_bits(u_cell, v_cell)
        key = (ui, vi) if ui < vi else (vi, ui)
        tree_set.add(key)
        masks[ui] |= bu
        masks[vi] |= bv
        adj[ui].append((vi, bu, bv))
        adj[vi].append((ui, bv, bu))

    parent = [-1] * n
    parent_bits = [(0, 0)] * n
    depth = [0] * n

    def rebuild_rooted_tree() -> None:
        for i in range(n):
            parent[i] = -1
            depth[i] = 0
        visited = [False] * n
        visited[0] = True
        queue: deque[int] = deque([0])
        while queue:
            cur = queue.popleft()
            for nxt, b_cur, b_nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    parent[nxt] = cur
                    parent_bits[nxt] = (b_nxt, b_cur)
                    depth[nxt] = depth[cur] + 1
                    queue.append(nxt)
        if not all(visited):
            raise ValueError("tree_edges must form a connected spanning tree")

    def cycle_edges_between(u: int, v: int) -> list[tuple[int, int, int, int]]:
        cyc: list[tuple[int, int, int, int]] = []
        cu, cv = u, v
        while depth[cu] > depth[cv]:
            p = parent[cu]
            b_cu, b_p = parent_bits[cu]
            cyc.append((cu, p, b_cu, b_p))
            cu = p
        while depth[cv] > depth[cu]:
            p = parent[cv]
            b_cv, b_p = parent_bits[cv]
            cyc.append((cv, p, b_cv, b_p))
            cv = p
        while cu != cv:
            pu = parent[cu]
            b_cu, b_pu = parent_bits[cu]
            cyc.append((cu, pu, b_cu, b_pu))
            cu = pu
            pv = parent[cv]
            b_cv, b_pv = parent_bits[cv]
            cyc.append((cv, pv, b_cv, b_pv))
            cv = pv
        return cyc

    rebuild_rooted_tree()
    swaps = 0

    while swaps < max_swaps:
        best_delta = 0
        best_add: tuple[int, int, int, int] | None = None
        best_rem: tuple[int, int, int, int] | None = None

        for ui, vi, bu, bv in all_adj_edges:
            add_key = (ui, vi) if ui < vi else (vi, ui)
            if add_key in tree_set:
                continue
            cyc = cycle_edges_between(ui, vi)
            for ai, bi, ba, bb in cyc:
                touched: dict[int, int] = {}
                for node in (ui, vi, ai, bi):
                    if node not in touched:
                        touched[node] = masks[node]
                old_cost = sum(NODE_TURNS_LUT[m] for m in touched.values())
                touched[ui] |= bu
                touched[vi] |= bv
                touched[ai] &= ~ba
                touched[bi] &= ~bb
                new_cost = sum(NODE_TURNS_LUT[m] for m in touched.values())
                delta = new_cost - old_cost
                if delta < best_delta:
                    best_delta = delta
                    best_add = (ui, vi, bu, bv)
                    best_rem = (ai, bi, ba, bb)

        if best_delta >= 0 or best_add is None or best_rem is None:
            break

        ui, vi, bu, bv = best_add
        ai, bi, ba, bb = best_rem
        rem_key = (ai, bi) if ai < bi else (bi, ai)
        add_key = (ui, vi) if ui < vi else (vi, ui)

        tree_set.remove(rem_key)
        tree_set.add(add_key)

        masks[ai] &= ~ba
        masks[bi] &= ~bb
        masks[ui] |= bu
        masks[vi] |= bv

        adj[ai] = [x for x in adj[ai] if x[0] != bi]
        adj[bi] = [x for x in adj[bi] if x[0] != ai]
        adj[ui].append((vi, bu, bv))
        adj[vi].append((ui, bv, bu))

        swaps += 1
        rebuild_rooted_tree()

    final_edges = [
        canonical_coarse_edge(megacells[i], megacells[j]) for (i, j) in sorted(tree_set)
    ]
    return final_edges, swaps


def build_tmstc_spanning_tree(
    megacells: Sequence[MegaCell],
    orientation: Literal["auto", "horizontal", "vertical"] = "auto",
    use_local_search: bool = True,
    max_swaps: int = 250,
) -> tuple[list[CoarseEdge], TurnReductionStats]:
    t0 = time.perf_counter()
    if len(megacells) <= 1:
        init_turns = 4 if len(megacells) == 1 else 0
        return [], TurnReductionStats(
            initial_tree_turns=init_turns,
            optimized_tree_turns=init_turns,
            local_search_swaps=0,
            orientation_chosen="none",
            runtime_sec=time.perf_counter() - t0,
        )

    orientations: list[Literal["horizontal", "vertical"]] = (
        ["horizontal", "vertical"] if orientation == "auto" else [orientation]
    )

    best_edges: list[CoarseEdge] = []
    best_turns = 10**9
    best_init_turns = 10**9
    best_swaps = 0
    best_orient = "horizontal"

    for orient in orientations:
        greedy_edges = build_greedy_turn_kruskal(megacells, orientation=orient)
        init_cost = compute_tree_turn_cost(megacells, greedy_edges)
        if use_local_search:
            opt_edges, swaps = local_search_tree_turns(
                megacells, greedy_edges, max_swaps=max_swaps
            )
            opt_cost = compute_tree_turn_cost(megacells, opt_edges)
        else:
            opt_edges = greedy_edges
            swaps = 0
            opt_cost = init_cost

        if opt_cost < best_turns:
            best_turns = opt_cost
            best_init_turns = init_cost
            best_edges = opt_edges
            best_swaps = swaps
            best_orient = orient

    return best_edges, TurnReductionStats(
        initial_tree_turns=best_init_turns,
        optimized_tree_turns=best_turns,
        local_search_swaps=best_swaps,
        orientation_chosen=best_orient,
        runtime_sec=time.perf_counter() - t0,
    )


def smooth_coverage_path(
    grid: np.ndarray,
    region_mask: np.ndarray,
    path: Sequence[Cell],
    closed_tour: bool = True,
) -> list[Cell]:
    if len(path) <= 2:
        return list(path)

    arr = np.asarray(grid)
    mask = np.asarray(region_mask, dtype=bool)
    dedup: list[Cell] = [path[0]]
    for cell in path[1:]:
        if cell != dedup[-1]:
            dedup.append(cell)
    if not dedup:
        return list(path)

    visit_counts: dict[Cell, int] = {}
    for c in dedup:
        visit_counts[c] = visit_counts.get(c, 0) + 1

    cur = dedup
    improved = True
    while improved and len(cur) >= 3:
        improved = False
        i = 1
        out: list[Cell] = [cur[0]]
        while i < len(cur):
            if (
                i + 1 < len(cur)
                and out[-1] == cur[i + 1]
                and visit_counts.get(cur[i], 0) > 1
            ):
                mid = cur[i]
                rep = cur[i + 1]
                if visit_counts.get(rep, 0) > 1:
                    visit_counts[mid] -= 1
                    visit_counts[rep] -= 1
                    i += 2
                    improved = True
                    continue
            out.append(cur[i])
            i += 1
        cur = out

    h, w = arr.shape
    for idx in range(1, len(cur) - 1):
        u = cur[idx - 1]
        m1 = cur[idx]
        v = cur[idx + 1]
        if u == v or visit_counts.get(m1, 0) <= 1:
            continue
        if abs(u[0] - v[0]) == 1 and abs(u[1] - v[1]) == 1:
            cand_a = (u[0], v[1])
            cand_b = (v[0], u[1])
            m2 = cand_b if m1 == cand_a else cand_a
            if (
                0 <= m2[0] < h
                and 0 <= m2[1] < w
                and arr[m2[0], m2[1]] == 0
                and mask[m2[0], m2[1]]
                and visit_counts.get(m2, 0) >= 1
            ):
                lo = max(0, idx - 2)
                hi = min(len(cur), idx + 3)
                sub_before = cur[lo:hi]
                sub_after = list(sub_before)
                sub_after[idx - lo] = m2
                if count_turns(sub_after) < count_turns(sub_before):
                    visit_counts[m1] -= 1
                    visit_counts[m2] = visit_counts.get(m2, 0) + 1
                    cur[idx] = m2

    if closed_tour and cur[0] != cur[-1]:
        dist_back = abs(cur[-1][0] - cur[0][0]) + abs(cur[-1][1] - cur[0][1])
        if dist_back == 1:
            cur.append(cur[0])
        else:
            start_node = cur[-1]
            goal_node = cur[0]
            parent_bfs: dict[Cell, Cell | None] = {start_node: None}
            bfs_q: deque[Cell] = deque([start_node])
            found = False
            while bfs_q:
                r, c = bfs_q.popleft()
                if (r, c) == goal_node:
                    found = True
                    break
                for dr, dc in NEIGHBORS_4:
                    nr, nc = r + dr, c + dc
                    nxt = (nr, nc)
                    if (
                        0 <= nr < h
                        and 0 <= nc < w
                        and nxt not in parent_bfs
                        and arr[nr, nc] == 0
                        and mask[nr, nc]
                    ):
                        parent_bfs[nxt] = (r, c)
                        bfs_q.append(nxt)
            if not found:
                raise ValueError("Cannot close tour inside disconnected region_mask")
            rev_path: list[Cell] = []
            node: Cell | None = goal_node
            while node is not None and node != start_node:
                rev_path.append(node)
                node = parent_bfs[node]
            rev_path.reverse()
            cur.extend(rev_path)
    return cur


def tmstc_star_cover(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: Sequence[Cell],
    use_local_search: bool = True,
    smooth_paths: bool = True,
    closed_tour: bool = True,
    full_coverage: bool = True,
    alignment: tuple[int, int] | str = "auto",
    strict_connectivity: bool = False,
) -> list[list[Cell]]:
    from src.coverage.stc import check_partition_4_connectivity, stc_single_region

    arr = np.asarray(grid)
    if arr.ndim != 2:
        raise ValueError("grid must be a 2D array")
    assign_arr = np.asarray(assignment)
    if assign_arr.shape != arr.shape:
        raise ValueError("assignment shape must match grid shape")
    conn_report = check_partition_4_connectivity(arr, assign_arr, robot_starts)
    if strict_connectivity and not conn_report.is_connected:
        raise ValueError(
            f"Input partition violates 4-neighbor connectivity: "
            f"disconnected_robots={conn_report.disconnected_robots}, "
            f"all_starts_owned={conn_report.all_starts_owned}"
        )
    paths: list[list[Cell]] = []

    if not use_local_search:
        for i, start in enumerate(robot_starts):
            mask = (assign_arr == i) & (arr == 0)
            raw_path = stc_single_region(
                arr,
                mask,
                start,
                tree_method="tmstc",
                full_coverage=full_coverage,
                closed_tour=closed_tour,
                alignment=alignment,
            )
            if smooth_paths:
                raw_path = smooth_coverage_path(
                    arr, mask, raw_path, closed_tour=closed_tour
                )
            paths.append(raw_path)
        return paths

    candidate_methods = (
        "tmstc",
        "tmstc_horiz",
        "tmstc_vert",
        "tmstc_star_horiz",
        "tmstc_star_vert",
    )
    for i, start in enumerate(robot_starts):
        mask = (assign_arr == i) & (arr == 0)
        best_path: list[Cell] | None = None
        best_key = (10**9, 10**9)
        for cand_method in candidate_methods:
            cand_path = stc_single_region(
                arr,
                mask,
                start,
                tree_method=cand_method,
                full_coverage=full_coverage,
                closed_tour=closed_tour,
                alignment=alignment,
            )
            if smooth_paths:
                cand_path = smooth_coverage_path(
                    arr, mask, cand_path, closed_tour=closed_tour
                )
            cand_key = (count_turns(cand_path), path_length(cand_path))
            if cand_key < best_key or best_path is None:
                best_key = cand_key
                best_path = cand_path
        assert best_path is not None
        paths.append(best_path)
    return paths


def compare_turn_reduction(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: Sequence[Cell],
    closed_tour: bool = True,
) -> list[TurnComparisonRow]:
    from src.coverage.stc import stc_cover

    arr = np.asarray(grid)
    assign_arr = np.asarray(assignment)
    starts = list(robot_starts)

    variants: list[tuple[str, str, bool]] = [
        ("bfs_stc", "bfs", False),
        ("dfs_stc", "dfs", False),
        ("spiral_stc", "spiral", False),
        ("tmstc_greedy", "tmstc", False),
        ("tmstc_star", "tmstc_star", True),
    ]

    raw_results: list[tuple[str, Any, float]] = []
    turns_by_name: dict[str, int] = {}

    for name, tree_method, do_smooth in variants:
        t0 = time.perf_counter()
        if do_smooth:
            paths = tmstc_star_cover(
                arr,
                assign_arr,
                starts,
                use_local_search=True,
                smooth_paths=True,
                closed_tour=closed_tour,
            )
        else:
            paths = stc_cover(
                arr,
                assign_arr,
                starts,
                tree_method=tree_method,
                closed_tour=closed_tour,
            )
        elapsed = time.perf_counter() - t0
        metrics = evaluate_ccpp_solution(
            arr,
            paths,
            starts,
            assignment=assign_arr,
            runtime_sec=elapsed,
            is_closed_tour=closed_tour,
            include_mip_lb=False,
        )
        turns_by_name[name] = metrics.total_turns
        raw_results.append((name, metrics, elapsed))

    bfs_turns = max(1, turns_by_name.get("bfs_stc", 1))
    dfs_turns = max(1, turns_by_name.get("dfs_stc", 1))

    rows: list[TurnComparisonRow] = []
    for name, metrics, elapsed in raw_results:
        red_bfs = 100.0 * (turns_by_name["bfs_stc"] - metrics.total_turns) / bfs_turns
        red_dfs = 100.0 * (turns_by_name["dfs_stc"] - metrics.total_turns) / dfs_turns
        rows.append(
            TurnComparisonRow(
                planner_name=name,
                makespan=metrics.makespan,
                total_length=metrics.total_length,
                total_turns=metrics.total_turns,
                max_turns_per_robot=metrics.max_turns_per_robot,
                turn_reduction_vs_bfs_pct=red_bfs,
                turn_reduction_vs_dfs_pct=red_dfs,
                coverage_pct=metrics.coverage_pct,
                overlap_pct=metrics.overlap_pct,
                workload_balance_ratio=metrics.workload_balance_ratio,
                remaining_conflicts=metrics.remaining_conflicts,
                runtime_sec=elapsed,
            )
        )
    return rows
