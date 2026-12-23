"""
Linear-time Spanning Tree Coverage (STC) path planner for Multi-Robot CCPP.

Generates 4-connected closed or open coverage trajectories over per-robot grid
partitions produced by Member 1 (DARP) or Member 3 (Voronoi/k-means baselines),
verifies 4-neighbor partition connectivity, and outputs discrete fine-cell paths
compatible with Member 3's evaluation pipeline and metrics.

Owned by Member 2.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np

from src.evaluation.metrics import Cell
from src.utils.map_loader import NEIGHBORS_4

MegaCell = tuple[int, int]
CoarseEdge = tuple[MegaCell, MegaCell]

CANDIDATE_ALIGNMENTS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 1),
    (0, 1),
    (1, 0),
)


@dataclass
class CoarseGridAnalysis:
    alignment: tuple[int, int]
    complete_megacells: list[MegaCell]
    partial_megacells: list[MegaCell]
    complete_fine_cells: list[Cell]
    missed_partial_cells: list[Cell]
    unreachable_complete_cells: list[Cell]
    coarse_components: list[list[MegaCell]]


@dataclass
class PartitionConnectivityReport:
    is_connected: bool
    all_starts_owned: bool
    obstacles_clean: bool
    unassigned_reachable_cells: int
    per_robot_assigned_cells: list[int]
    per_robot_reachable_cells: list[int]
    disconnected_robots: list[int]
    unreachable_cells_by_robot: dict[int, list[Cell]]


@dataclass
class STCPlanResult:
    paths: list[list[Cell]]
    runtime_sec: float
    tree_method: str
    closed_tour: bool
    full_coverage: bool
    coarse_analyses: list[CoarseGridAnalysis]
    partition_connectivity: PartitionConnectivityReport | None = None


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


def megacell_subcells(
    mega: MegaCell,
    alignment: tuple[int, int] = (0, 0),
) -> tuple[Cell, Cell, Cell, Cell]:
    r = alignment[0] + 2 * mega[0]
    c = alignment[1] + 2 * mega[1]
    return ((r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1))


def fine_to_megacell(
    cell: Cell,
    alignment: tuple[int, int] = (0, 0),
) -> MegaCell:
    return ((cell[0] - alignment[0]) // 2, (cell[1] - alignment[1]) // 2)


def canonical_coarse_edge(a: MegaCell, b: MegaCell) -> CoarseEdge:
    return (a, b) if a <= b else (b, a)


def _extract_reachable_fine_component(
    grid: np.ndarray,
    region_mask: np.ndarray,
    start: Cell,
) -> list[Cell]:
    h, w = grid.shape
    sr, sc = start
    if not (0 <= sr < h and 0 <= sc < w):
        return []
    if grid[sr, sc] != 0 or not region_mask[sr, sc]:
        return []

    visited = np.zeros((h, w), dtype=bool)
    visited[sr, sc] = True
    queue: deque[Cell] = deque([start])
    comp: list[Cell] = []

    while queue:
        r, c = queue.popleft()
        comp.append((r, c))
        for dr, dc in NEIGHBORS_4:
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < h
                and 0 <= nc < w
                and not visited[nr, nc]
                and grid[nr, nc] == 0
                and region_mask[nr, nc]
            ):
                visited[nr, nc] = True
                queue.append((nr, nc))
    return comp


def check_partition_4_connectivity(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: Sequence[Cell],
) -> PartitionConnectivityReport:
    arr = np.asarray(grid)
    if arr.ndim != 2:
        raise ValueError("grid must be a 2D array")
    assign_arr = np.asarray(assignment)
    if assign_arr.shape != arr.shape:
        raise ValueError("assignment shape must match grid shape")

    h, w = arr.shape
    k = len(robot_starts)
    for idx, (sr, sc) in enumerate(robot_starts):
        if not (0 <= sr < h and 0 <= sc < w):
            raise ValueError(f"Robot {idx} start {(sr, sc)} out of grid bounds {(h, w)}")

    obstacles_clean = bool(np.all(assign_arr[arr != 0] < 0))

    visited_any = np.zeros((h, w), dtype=bool)
    q_any: deque[Cell] = deque()
    for sr, sc in robot_starts:
        if arr[sr, sc] == 0 and not visited_any[sr, sc]:
            visited_any[sr, sc] = True
            q_any.append((sr, sc))
    while q_any:
        r, c = q_any.popleft()
        for dr, dc in NEIGHBORS_4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited_any[nr, nc] and arr[nr, nc] == 0:
                visited_any[nr, nc] = True
                q_any.append((nr, nc))

    unassigned_reachable = int(
        np.count_nonzero(visited_any & ((assign_arr < 0) | (assign_arr >= k)))
    )

    per_robot_assigned: list[int] = []
    per_robot_reachable: list[int] = []
    disconnected_robots: list[int] = []
    unreachable_by_robot: dict[int, list[Cell]] = {}
    all_starts_owned = True

    for i, start in enumerate(robot_starts):
        sr, sc = start
        mask_i = (assign_arr == i) & (arr == 0)
        assigned_cnt = int(np.count_nonzero(mask_i))
        owns_start = bool(arr[sr, sc] == 0 and assign_arr[sr, sc] == i)
        if not owns_start:
            all_starts_owned = False
        comp_i = _extract_reachable_fine_component(arr, mask_i, start)
        reach_cnt = len(comp_i)
        per_robot_assigned.append(assigned_cnt)
        per_robot_reachable.append(reach_cnt)
        if not (owns_start and assigned_cnt > 0 and reach_cnt == assigned_cnt):
            disconnected_robots.append(i)
            if reach_cnt < assigned_cnt:
                all_assigned = {
                    (int(rc[0]), int(rc[1])) for rc in np.argwhere(mask_i)
                }
                missed_i = sorted(all_assigned - set(comp_i))
                if missed_i:
                    unreachable_by_robot[i] = missed_i

    is_connected = len(disconnected_robots) == 0 and all_starts_owned
    return PartitionConnectivityReport(
        is_connected=is_connected,
        all_starts_owned=all_starts_owned,
        obstacles_clean=obstacles_clean,
        unassigned_reachable_cells=unassigned_reachable,
        per_robot_assigned_cells=per_robot_assigned,
        per_robot_reachable_cells=per_robot_reachable,
        disconnected_robots=disconnected_robots,
        unreachable_cells_by_robot=unreachable_by_robot,
    )


def assert_partition_4_connected(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: Sequence[Cell],
) -> PartitionConnectivityReport:
    report = check_partition_4_connectivity(grid, assignment, robot_starts)
    if not report.is_connected:
        raise ValueError(
            f"Input partition violates 4-neighbor connectivity: "
            f"disconnected_robots={report.disconnected_robots}, "
            f"all_starts_owned={report.all_starts_owned}"
        )
    return report


def _coarse_connected_components(megacells: set[MegaCell]) -> list[list[MegaCell]]:
    remaining = set(megacells)
    comps: list[list[MegaCell]] = []
    for seed in sorted(megacells):
        if seed not in remaining:
            continue
        remaining.remove(seed)
        queue: deque[MegaCell] = deque([seed])
        comp: list[MegaCell] = []
        while queue:
            mr, mc = queue.popleft()
            comp.append((mr, mc))
            for dr, dc in NEIGHBORS_4:
                nxt = (mr + dr, mc + dc)
                if nxt in remaining:
                    remaining.remove(nxt)
                    queue.append(nxt)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def select_best_alignment(
    free_cells: set[Cell],
    start: Cell | None = None,
) -> tuple[int, int]:
    best_align = (0, 0)
    best_score = (-1, -1)

    for align in CANDIDATE_ALIGNMENTS:
        counts: dict[MegaCell, int] = {}
        for cell in free_cells:
            m = fine_to_megacell(cell, align)
            counts[m] = counts.get(m, 0) + 1
        complete = {m for m, cnt in counts.items() if cnt == 4}
        start_ok = (
            1
            if (start is not None and fine_to_megacell(start, align) in complete)
            else 0
        )
        score = (len(complete), start_ok)
        if score > best_score:
            best_score = score
            best_align = align

    return best_align


def analyze_coarse_grid(
    grid: np.ndarray,
    region_mask: np.ndarray | None = None,
    start: Cell | None = None,
    alignment: tuple[int, int] | str = "auto",
) -> CoarseGridAnalysis:
    arr = np.asarray(grid)
    if region_mask is None:
        mask = arr == 0
    else:
        mask = (arr == 0) & np.asarray(region_mask, dtype=bool)

    free_cells: set[Cell] = {
        (int(rc[0]), int(rc[1])) for rc in np.argwhere(mask)
    }

    if alignment == "auto":
        chosen_align = select_best_alignment(free_cells, start=start)
    else:
        chosen_align = (int(alignment[0]), int(alignment[1]))

    grouped: dict[MegaCell, list[Cell]] = {}
    for cell in sorted(free_cells):
        m = fine_to_megacell(cell, chosen_align)
        grouped.setdefault(m, []).append(cell)

    complete_megas: list[MegaCell] = []
    partial_megas: list[MegaCell] = []
    complete_fine: list[Cell] = []
    missed_partial: list[Cell] = []

    for m in sorted(grouped):
        cells_m = grouped[m]
        if len(cells_m) == 4:
            complete_megas.append(m)
            complete_fine.extend(cells_m)
        else:
            partial_megas.append(m)
            missed_partial.extend(cells_m)

    coarse_comps = _coarse_connected_components(set(complete_megas))

    unreachable_complete: list[Cell] = []
    if start is not None and coarse_comps:
        start_mega = fine_to_megacell(start, chosen_align)
        active_comp: set[MegaCell] = set()
        for comp in coarse_comps:
            if start_mega in comp:
                active_comp = set(comp)
                break
        if not active_comp:
            for m in complete_megas:
                unreachable_complete.extend(megacell_subcells(m, chosen_align))
        else:
            for m in complete_megas:
                if m not in active_comp:
                    unreachable_complete.extend(megacell_subcells(m, chosen_align))

    return CoarseGridAnalysis(
        alignment=chosen_align,
        complete_megacells=complete_megas,
        partial_megacells=partial_megas,
        complete_fine_cells=sorted(complete_fine),
        missed_partial_cells=sorted(missed_partial),
        unreachable_complete_cells=sorted(unreachable_complete),
        coarse_components=coarse_comps,
    )


def build_coarse_spanning_tree(
    comp: Sequence[MegaCell],
    root_mega: MegaCell | None = None,
    method: str = "dfs",
) -> list[CoarseEdge]:
    if len(comp) <= 1:
        return []

    if method in (
        "tmstc",
        "kruskal",
        "tmstc_star",
        "tmstc_horiz",
        "tmstc_vert",
        "tmstc_star_horiz",
        "tmstc_star_vert",
    ):
        from src.coverage.turn_reduction import build_tmstc_spanning_tree

        if method.endswith("_horiz"):
            orient = "horizontal"
        elif method.endswith("_vert"):
            orient = "vertical"
        else:
            orient = "auto"
        use_ls = method in ("tmstc_star", "tmstc_star_horiz", "tmstc_star_vert")
        edges, _ = build_tmstc_spanning_tree(
            comp,
            orientation=orient,
            use_local_search=use_ls,
        )
        return edges

    comp_set = set(comp)
    root = root_mega if (root_mega is not None and root_mega in comp_set) else comp[0]
    edges: list[CoarseEdge] = []

    if method == "bfs":
        visited: set[MegaCell] = {root}
        queue: deque[MegaCell] = deque([root])
        while queue:
            cur = queue.popleft()
            for dr, dc in NEIGHBORS_4:
                nxt = (cur[0] + dr, cur[1] + dc)
                if nxt in comp_set and nxt not in visited:
                    visited.add(nxt)
                    edges.append(canonical_coarse_edge(cur, nxt))
                    queue.append(nxt)
        return edges

    if method not in ("dfs", "spiral"):
        raise ValueError(f"Unsupported coarse tree method: {method!r}")

    visited_dfs: set[MegaCell] = {root}
    stack: list[tuple[MegaCell, tuple[int, int]]] = [(root, (0, 1))]

    while stack:
        cur, heading = stack[-1]
        hr, hc = heading
        if method == "spiral":
            ordered_dirs = [
                (-hc, hr),
                (hr, hc),
                (hc, -hr),
                (-hr, -hc),
            ]
        else:
            ordered_dirs = [
                (hr, hc),
                (-hc, hr),
                (hc, -hr),
                (-hr, -hc),
            ]

        chosen_nxt: MegaCell | None = None
        chosen_dir: tuple[int, int] = heading
        for dr, dc in ordered_dirs:
            cand = (cur[0] + dr, cur[1] + dc)
            if cand in comp_set and cand not in visited_dfs:
                chosen_nxt = cand
                chosen_dir = (dr, dc)
                break

        if chosen_nxt is not None:
            visited_dfs.add(chosen_nxt)
            edges.append(canonical_coarse_edge(cur, chosen_nxt))
            stack.append((chosen_nxt, chosen_dir))
        else:
            stack.pop()

    return edges


def build_stc_cycle_from_tree(
    comp: Sequence[MegaCell],
    tree_edges: Sequence[CoarseEdge],
    alignment: tuple[int, int] = (0, 0),
    start_cell: Cell | None = None,
    clockwise: bool = True,
) -> list[Cell]:
    if not comp:
        return []

    edge_set: set[CoarseEdge] = {canonical_coarse_edge(a, b) for a, b in tree_edges}

    def has_edge(a: MegaCell, b: MegaCell) -> bool:
        return canonical_coarse_edge(a, b) in edge_set

    next_cell: dict[Cell, Cell] = {}
    for mr, mc in comp:
        tl, tr, bl, br = megacell_subcells((mr, mc), alignment)

        if has_edge((mr, mc), (mr - 1, mc)):
            _, _, bl_n, _ = megacell_subcells((mr - 1, mc), alignment)
            next_cell[tl] = bl_n
        else:
            next_cell[tl] = tr

        if has_edge((mr, mc), (mr, mc + 1)):
            tl_e, _, _, _ = megacell_subcells((mr, mc + 1), alignment)
            next_cell[tr] = tl_e
        else:
            next_cell[tr] = br

        if has_edge((mr, mc), (mr + 1, mc)):
            _, tr_s, _, _ = megacell_subcells((mr + 1, mc), alignment)
            next_cell[br] = tr_s
        else:
            next_cell[br] = bl

        if has_edge((mr, mc), (mr, mc - 1)):
            _, _, _, br_w = megacell_subcells((mr, mc - 1), alignment)
            next_cell[bl] = br_w
        else:
            next_cell[bl] = tl

    expected_len = 4 * len(comp)
    first = (
        start_cell
        if (start_cell is not None and start_cell in next_cell)
        else megacell_subcells(comp[0], alignment)[0]
    )

    cycle: list[Cell] = []
    cur = first
    for _ in range(expected_len):
        cycle.append(cur)
        cur = next_cell[cur]

    if cur != first or len(set(cycle)) != expected_len:
        raise RuntimeError("Invalid spanning tree passed to build_stc_cycle_from_tree")

    if not clockwise:
        cycle = [cycle[0]] + list(reversed(cycle[1:]))
    return cycle


def _splice_fringe_dominoes(
    cycle: list[Cell],
    unassigned: set[Cell],
) -> list[Cell]:
    if len(cycle) < 2 or len(unassigned) < 2:
        return cycle

    next_v: dict[Cell, Cell] = {}
    edge_queue: deque[tuple[Cell, Cell]] = deque()
    n = len(cycle)
    for idx in range(n):
        u = cycle[idx]
        v = cycle[(idx + 1) % n]
        next_v[u] = v
        edge_queue.append((u, v))

    while edge_queue and len(unassigned) >= 2:
        u, v = edge_queue.popleft()
        if next_v.get(u) != v:
            continue
        dr = v[0] - u[0]
        dc = v[1] - u[1]
        for pr, pc in ((-dc, dr), (dc, -dr)):
            u2 = (u[0] + pr, u[1] + pc)
            v2 = (v[0] + pr, v[1] + pc)
            if u2 in unassigned and v2 in unassigned:
                unassigned.remove(u2)
                unassigned.remove(v2)
                next_v[u] = u2
                next_v[u2] = v2
                next_v[v2] = v
                edge_queue.append((u, u2))
                edge_queue.append((u2, v2))
                edge_queue.append((v2, v))
                break

    first = cycle[0]
    rebuilt: list[Cell] = []
    cur = first
    limit = len(next_v)
    for _ in range(limit):
        rebuilt.append(cur)
        cur = next_v[cur]
    return rebuilt


def _prepare_cycle_sequence(
    sid: int,
    entry_cell: Cell,
    prev_cell: Cell | None,
    cycles: list[list[Cell]],
    cycle_pos: list[dict[Cell, int]],
) -> tuple[list[Cell], bool]:
    if sid >= len(cycles):
        return [entry_cell], False

    cyc = cycles[sid]
    idx = cycle_pos[sid][entry_cell]
    cw = cyc[idx:] + cyc[:idx]
    if prev_cell is None or len(cw) < 2:
        return cw, True

    ccw = [cw[0]] + list(reversed(cw[1:]))
    h_in = (entry_cell[0] - prev_cell[0], entry_cell[1] - prev_cell[1])
    h_cw = (cw[1][0] - entry_cell[0], cw[1][1] - entry_cell[1])
    h_ccw = (ccw[1][0] - entry_cell[0], ccw[1][1] - entry_cell[1])
    if h_ccw == h_in and h_cw != h_in:
        return ccw, True
    return cw, True


def _assemble_component_tour_iterative(
    root_sid: int,
    start: Cell,
    cycles: list[list[Cell]],
    children_by_node: list[dict[Cell, list[tuple[int, Cell]]]],
) -> list[Cell]:
    cycle_pos: list[dict[Cell, int]] = [
        {cell: idx for idx, cell in enumerate(cyc)} for cyc in cycles
    ]
    tour: list[Cell] = [start]
    root_seq, root_close = _prepare_cycle_sequence(
        root_sid, start, None, cycles, cycle_pos
    )
    root_children = children_by_node[root_sid].get(root_seq[0], [])

    stack: list[list[object]] = [
        [root_sid, start, root_seq, 0, root_children, 0, root_close, None]
    ]

    while stack:
        frame = stack[-1]
        sid = int(frame[0])
        entry_cell = frame[1]
        seq = frame[2]
        seq_idx = int(frame[3])
        child_list = frame[4]
        child_idx = int(frame[5])
        close_back = bool(frame[6])
        parent_return = frame[7]

        assert isinstance(entry_cell, tuple)
        assert isinstance(seq, list)
        assert isinstance(child_list, list)

        cur_cell: Cell = seq[seq_idx]
        if child_idx < len(child_list):
            child_sid, child_entry = child_list[child_idx]
            frame[5] = child_idx + 1
            tour.append(child_entry)
            c_seq, c_close = _prepare_cycle_sequence(
                child_sid, child_entry, cur_cell, cycles, cycle_pos
            )
            c_children = children_by_node[child_sid].get(c_seq[0], [])
            stack.append(
                [child_sid, child_entry, c_seq, 0, c_children, 0, c_close, cur_cell]
            )
            continue

        next_idx = seq_idx + 1
        if next_idx < len(seq):
            nxt_cell: Cell = seq[next_idx]
            tour.append(nxt_cell)
            frame[3] = next_idx
            frame[4] = children_by_node[sid].get(nxt_cell, [])
            frame[5] = 0
            continue

        if close_back:
            tour.append(entry_cell)
        stack.pop()
        if parent_return is not None:
            assert isinstance(parent_return, tuple)
            tour.append(parent_return)

    return tour


def _trim_open_walk(tour: list[Cell]) -> list[Cell]:
    seen: set[Cell] = set()
    last_new = 0
    for idx, cell in enumerate(tour):
        if cell not in seen:
            seen.add(cell)
            last_new = idx
    return tour[: last_new + 1]


def stc_single_region(
    grid: np.ndarray,
    region_mask: np.ndarray,
    start: Cell,
    tree_method: str = "dfs",
    full_coverage: bool = True,
    closed_tour: bool = True,
    alignment: tuple[int, int] | str = "auto",
) -> list[Cell]:
    arr = np.asarray(grid)
    if arr.ndim != 2:
        raise ValueError("grid must be a 2D array")
    mask = np.asarray(region_mask, dtype=bool)
    if mask.shape != arr.shape:
        raise ValueError("region_mask shape must match grid shape")
    h, w = arr.shape
    sr, sc = start

    if not (0 <= sr < h and 0 <= sc < w):
        raise ValueError(f"Start position {start} out of grid bounds {(h, w)}")
    if arr[sr, sc] != 0 or not mask[sr, sc]:
        return [start]

    if not full_coverage:
        comp_cells_fc = _extract_reachable_fine_component(arr, mask, start)
        if not comp_cells_fc:
            return [start]
        reach_mask = np.zeros_like(mask, dtype=bool)
        for rr, cc in comp_cells_fc:
            reach_mask[rr, cc] = True
        analysis = analyze_coarse_grid(arr, reach_mask, start=start, alignment=alignment)
        start_mega = fine_to_megacell(start, analysis.alignment)
        target_comp: list[MegaCell] | None = None
        for comp in analysis.coarse_components:
            if start_mega in comp:
                target_comp = comp
                break
        if not target_comp:
            return [start]
        edges = build_coarse_spanning_tree(
            target_comp, root_mega=start_mega, method=tree_method
        )
        cycle = build_stc_cycle_from_tree(
            target_comp, edges, alignment=analysis.alignment, start_cell=start
        )
        return (cycle + [start]) if closed_tour else cycle

    comp_cells = _extract_reachable_fine_component(arr, mask, start)
    if len(comp_cells) <= 1:
        return [start]

    comp_set = set(comp_cells)
    if alignment == "auto":
        chosen_align = select_best_alignment(comp_set, start=start)
    else:
        chosen_align = (int(alignment[0]), int(alignment[1]))

    mega_counts: dict[MegaCell, int] = {}
    for cell in comp_cells:
        m = fine_to_megacell(cell, chosen_align)
        mega_counts[m] = mega_counts.get(m, 0) + 1

    complete_megas = {m for m, cnt in mega_counts.items() if cnt == 4}
    coarse_comps = _coarse_connected_components(complete_megas)

    unassigned: set[Cell] = set(comp_cells)
    for m in complete_megas:
        for sub in megacell_subcells(m, chosen_align):
            unassigned.discard(sub)

    start_mega = fine_to_megacell(start, chosen_align)
    cycles: list[list[Cell]] = []
    for c_comp in coarse_comps:
        root_m = start_mega if start_mega in c_comp else c_comp[0]
        tree_edges = build_coarse_spanning_tree(
            c_comp, root_mega=root_m, method=tree_method
        )
        start_in_c = start if root_m == start_mega and start not in unassigned else None
        cyc = build_stc_cycle_from_tree(
            c_comp, tree_edges, alignment=chosen_align, start_cell=start_in_c
        )
        cyc = _splice_fringe_dominoes(cyc, unassigned)
        cycles.append(cyc)

    if len(cycles) == 1 and not unassigned:
        cyc0 = cycles[0]
        s_idx = cyc0.index(start)
        rotated = cyc0[s_idx:] + cyc0[:s_idx]
        return (rotated + [start]) if closed_tour else rotated

    comp_id: dict[Cell, int] = {}
    for sid, cyc in enumerate(cycles):
        for cell in cyc:
            comp_id[cell] = sid

    next_sid = len(cycles)
    for cell in comp_cells:
        if cell not in comp_id:
            comp_id[cell] = next_sid
            next_sid += 1

    num_super = next_sid
    uf = _UnionFind(num_super)
    super_adj: list[list[tuple[int, Cell, Cell]]] = [[] for _ in range(num_super)]

    for u in comp_cells:
        su = comp_id[u]
        for dr, dc in NEIGHBORS_4:
            v = (u[0] + dr, u[1] + dc)
            sv = comp_id.get(v)
            if sv is not None and uf.find(su) != uf.find(sv):
                uf.union(su, sv)
                super_adj[su].append((sv, u, v))
                super_adj[sv].append((su, v, u))

    root_sid = comp_id[start]
    visited_super = [False] * num_super
    visited_super[root_sid] = True
    bfs_super: deque[int] = deque([root_sid])
    children_by_node: list[dict[Cell, list[tuple[int, Cell]]]] = [
        {} for _ in range(num_super)
    ]

    while bfs_super:
        cur_sid = bfs_super.popleft()
        for nxt_sid, p_cell, c_cell in super_adj[cur_sid]:
            if not visited_super[nxt_sid]:
                visited_super[nxt_sid] = True
                children_by_node[cur_sid].setdefault(p_cell, []).append(
                    (nxt_sid, c_cell)
                )
                bfs_super.append(nxt_sid)

    tour = _assemble_component_tour_iterative(
        root_sid, start, cycles, children_by_node
    )
    if not closed_tour:
        return _trim_open_walk(tour)
    return tour


def run_stc_planner(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: Sequence[Cell],
    tree_method: str = "dfs",
    full_coverage: bool = True,
    closed_tour: bool = True,
    alignment: tuple[int, int] | str = "auto",
    strict_connectivity: bool = False,
) -> STCPlanResult:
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
    t0 = time.perf_counter()

    paths: list[list[Cell]] = []
    analyses: list[CoarseGridAnalysis] = []

    for i, start in enumerate(robot_starts):
        mask = (assign_arr == i) & (arr == 0)
        analyses.append(
            analyze_coarse_grid(arr, mask, start=start, alignment=alignment)
        )
        paths.append(
            stc_single_region(
                arr,
                mask,
                start,
                tree_method=tree_method,
                full_coverage=full_coverage,
                closed_tour=closed_tour,
                alignment=alignment,
            )
        )

    return STCPlanResult(
        paths=paths,
        runtime_sec=time.perf_counter() - t0,
        tree_method=tree_method,
        closed_tour=closed_tour,
        full_coverage=full_coverage,
        coarse_analyses=analyses,
        partition_connectivity=conn_report,
    )


def stc_cover(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: Sequence[Cell],
    tree_method: str = "dfs",
    full_coverage: bool = True,
    closed_tour: bool = True,
    alignment: tuple[int, int] | str = "auto",
    strict_connectivity: bool = False,
) -> list[list[Cell]]:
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
    for i, start in enumerate(robot_starts):
        mask = (assign_arr == i) & (arr == 0)
        paths.append(
            stc_single_region(
                arr,
                mask,
                start,
                tree_method=tree_method,
                full_coverage=full_coverage,
                closed_tour=closed_tour,
                alignment=alignment,
            )
        )
    return paths


def plan_stc(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: Sequence[Cell],
    tree_method: str = "dfs",
    full_coverage: bool = True,
    closed_tour: bool = True,
    alignment: tuple[int, int] | str = "auto",
    strict_connectivity: bool = False,
) -> list[list[Cell]]:
    return stc_cover(
        grid,
        assignment,
        robot_starts,
        tree_method=tree_method,
        full_coverage=full_coverage,
        closed_tour=closed_tour,
        alignment=alignment,
        strict_connectivity=strict_connectivity,
    )


def plan_coverage(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: Sequence[Cell],
    tree_method: str = "dfs",
    full_coverage: bool = True,
    closed_tour: bool = True,
    alignment: tuple[int, int] | str = "auto",
    strict_connectivity: bool = False,
) -> list[list[Cell]]:
    return stc_cover(
        grid,
        assignment,
        robot_starts,
        tree_method=tree_method,
        full_coverage=full_coverage,
        closed_tour=closed_tour,
        alignment=alignment,
        strict_connectivity=strict_connectivity,
    )


def generate_stc_paths(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: Sequence[Cell],
    tree_method: str = "dfs",
    full_coverage: bool = True,
    closed_tour: bool = True,
    alignment: tuple[int, int] | str = "auto",
    strict_connectivity: bool = False,
) -> list[list[Cell]]:
    return stc_cover(
        grid,
        assignment,
        robot_starts,
        tree_method=tree_method,
        full_coverage=full_coverage,
        closed_tour=closed_tour,
        alignment=alignment,
        strict_connectivity=strict_connectivity,
    )


class STC:
    def __init__(
        self,
        tree_method: str = "dfs",
        full_coverage: bool = True,
        closed_tour: bool = True,
        alignment: tuple[int, int] | str = "auto",
        strict_connectivity: bool = False,
    ) -> None:
        self.tree_method = tree_method
        self.full_coverage = full_coverage
        self.closed_tour = closed_tour
        self.alignment = alignment
        self.strict_connectivity = strict_connectivity

    def plan(
        self,
        grid: np.ndarray,
        assignment: np.ndarray,
        robot_starts: Sequence[Cell],
    ) -> list[list[Cell]]:
        return stc_cover(
            grid,
            assignment,
            robot_starts,
            tree_method=self.tree_method,
            full_coverage=self.full_coverage,
            closed_tour=self.closed_tour,
            alignment=self.alignment,
            strict_connectivity=self.strict_connectivity,
        )

    def __call__(
        self,
        grid: np.ndarray,
        assignment: np.ndarray,
        robot_starts: Sequence[Cell],
    ) -> list[list[Cell]]:
        return self.plan(grid, assignment, robot_starts)
