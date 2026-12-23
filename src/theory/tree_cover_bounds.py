"""
Theoretical complexity, exact MILP, and 4-approximation bounds for Min-Max Tree Cover.

Implements the polynomial-time NP-hardness reduction from PARTITION, the 2*W(T)
double-tree tour bound with exact mapping to 2x2 STC tours, and Even et al. (2004)
4-approximation algorithms verified against exact HiGHS MILP and Member 3's metrics.

Owned by Member 2.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import time
from typing import Any, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

from src.evaluation.metrics import Cell
from src.utils.map_loader import NEIGHBORS_4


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


@dataclass
class WeightedGraph:
    num_vertices: int
    edges: list[tuple[int, int, float]]

    def __post_init__(self) -> None:
        if self.num_vertices < 0:
            raise ValueError("num_vertices must be >= 0")
        for u, v, w in self.edges:
            if not (0 <= u < self.num_vertices and 0 <= v < self.num_vertices):
                raise ValueError(f"Edge ({u}, {v}) out of vertex range [0, {self.num_vertices})")
            if float(w) < 0.0:
                raise ValueError("Edge weights must be non-negative")

    def adjacency(self) -> list[list[tuple[int, float, int]]]:
        adj: list[list[tuple[int, float, int]]] = [[] for _ in range(self.num_vertices)]
        for idx, (u, v, w) in enumerate(self.edges):
            adj[u].append((v, float(w), idx))
            adj[v].append((u, float(w), idx))
        return adj

    def dijkstra(self, source: int) -> tuple[np.ndarray, list[int]]:
        adj = self.adjacency()
        dist = np.full(self.num_vertices, np.inf, dtype=np.float64)
        parent = [-1] * self.num_vertices
        dist[source] = 0.0
        heap: list[tuple[float, int]] = [(0.0, source)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u] + 1e-12:
                continue
            for v, w, _ in adj[u]:
                nd = d + w
                if nd + 1e-12 < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(heap, (nd, v))
        return dist, parent

    def all_pairs_shortest_paths(self) -> np.ndarray:
        mat = np.full((self.num_vertices, self.num_vertices), np.inf, dtype=np.float64)
        for s in range(self.num_vertices):
            mat[s], _ = self.dijkstra(s)
        return mat

    @staticmethod
    def from_grid(
        grid: np.ndarray,
    ) -> tuple[WeightedGraph, list[Cell], dict[Cell, int]]:
        arr = np.asarray(grid)
        h, w = arr.shape
        cells: list[Cell] = []
        cell_to_idx: dict[Cell, int] = {}
        for r in range(h):
            for c in range(w):
                if arr[r, c] == 0:
                    cell_to_idx[(r, c)] = len(cells)
                    cells.append((r, c))

        edges: list[tuple[int, int, float]] = []
        for idx, (r, c) in enumerate(cells):
            for dr, dc in ((0, 1), (1, 0)):
                nb = (r + dr, c + dc)
                nb_idx = cell_to_idx.get(nb)
                if nb_idx is not None:
                    edges.append((idx, nb_idx, 1.0))

        return WeightedGraph(num_vertices=len(cells), edges=edges), cells, cell_to_idx


@dataclass
class PartitionReductionInstance:
    weights: list[int]
    total_sum: int
    target_half_sum: float
    is_even_sum: bool
    rooted_graph: WeightedGraph
    roots: tuple[int, int]
    rooted_threshold: float
    unrooted_graph: WeightedGraph
    unrooted_threshold: float


@dataclass
class TreeTourResult:
    root: int
    tree_edges: list[tuple[int, int, float]]
    tree_weight: float
    max_root_leaf_distance: float
    closed_euler_walk: list[int]
    closed_walk_cost: float
    open_deepest_leaf_walk: list[int]
    open_walk_cost: float
    shortcut_tour: list[int]
    shortcut_metric_cost: float
    satisfies_2x_bound: bool


@dataclass
class TreeCoverSolution:
    trees: list[tuple[int | None, set[int], list[tuple[int, int, float]]]]
    tree_weights: list[float]
    max_tree_weight: float
    total_tree_weight: float
    target_bound_b: float
    covered_vertices: set[int]
    is_valid_cover: bool
    method: str
    runtime_sec: float


@dataclass
class ApproximationVerificationResult:
    opt_max_tree_weight: float
    approx_max_tree_weight: float
    empirical_ratio: float
    within_4x_bound: bool
    closed_tour_makespan: float
    tour_within_2x_tree_bound: bool


def _extract_spanning_tree_of_subgraph(
    root: int,
    vertices: set[int],
    candidate_edges: Sequence[tuple[int, int, float]],
) -> tuple[set[int], list[tuple[int, int, float]]]:
    if not vertices or root not in vertices:
        return {root}, []

    sorted_edges = sorted(candidate_edges, key=lambda e: (e[2], min(e[0], e[1]), max(e[0], e[1])))
    v_list = sorted(vertices)
    idx_of = {v: i for i, v in enumerate(v_list)}
    uf = _UnionFind(len(v_list))
    adj: dict[int, list[tuple[int, float]]] = {v: [] for v in v_list}

    for u, v, w in sorted_edges:
        if u in idx_of and v in idx_of and uf.find(idx_of[u]) != uf.find(idx_of[v]):
            uf.union(idx_of[u], idx_of[v])
            adj[u].append((v, float(w)))
            adj[v].append((u, float(w)))

    reached: set[int] = {root}
    chosen_edges: list[tuple[int, int, float]] = []
    queue: deque[int] = deque([root])
    while queue:
        cur = queue.popleft()
        for nxt, w in adj[cur]:
            if nxt not in reached:
                reached.add(nxt)
                a, b = (cur, nxt) if cur <= nxt else (nxt, cur)
                chosen_edges.append((a, b, w))
                queue.append(nxt)

    return reached, chosen_edges


def verify_tree_cover_solution(
    graph: WeightedGraph,
    trees: Sequence[tuple[int | None, set[int], Sequence[tuple[int, int, float]]]],
    roots: Sequence[int] | None = None,
) -> bool:
    if roots is not None and len(trees) != len(roots):
        return False

    edge_lookup: dict[tuple[int, int], float] = {}
    for u, v, w in graph.edges:
        key = (u, v) if u <= v else (v, u)
        if key not in edge_lookup or w < edge_lookup[key]:
            edge_lookup[key] = float(w)

    covered: set[int] = set()
    for idx, (r, verts, edges) in enumerate(trees):
        if not verts:
            continue
        if roots is not None:
            if r != roots[idx] or roots[idx] not in verts:
                return False
        elif r is not None and r not in verts:
            return False

        if len(edges) != len(verts) - 1:
            return False

        uf = _UnionFind(len(verts))
        v_list = list(verts)
        v_idx = {v: i for i, v in enumerate(v_list)}
        for u, v, w in edges:
            if u not in v_idx or v not in v_idx:
                return False
            key = (u, v) if u <= v else (v, u)
            if key not in edge_lookup or w + 1e-7 < edge_lookup[key]:
                return False
            if not uf.union(v_idx[u], v_idx[v]):
                return False

        covered.update(verts)

    return covered == set(range(graph.num_vertices))


def solve_partition_exact(
    weights: Sequence[int],
) -> tuple[bool, list[int], list[int]]:
    vals = [int(w) for w in weights]
    if any(v <= 0 for v in vals):
        raise ValueError("PARTITION weights must be positive integers")
    n = len(vals)
    if n == 0:
        return True, [], []

    total = sum(vals)
    if total % 2 != 0:
        return False, [], list(range(n))

    target = total // 2
    dp: dict[int, tuple[int, int]] = {0: (-1, -1)}
    for idx, val in enumerate(vals):
        for s in sorted(dp.keys(), reverse=True):
            ns = s + val
            if ns <= target and ns not in dp:
                dp[ns] = (s, idx)

    if target not in dp:
        return False, [], list(range(n))

    group_0: list[int] = []
    cur = target
    while cur > 0:
        prev_s, item_idx = dp[cur]
        group_0.append(item_idx)
        cur = prev_s

    group_0.sort()
    g0_set = set(group_0)
    group_1 = [i for i in range(n) if i not in g0_set]
    return True, group_0, group_1


def reduce_partition_to_tree_cover(
    weights: Sequence[int],
) -> PartitionReductionInstance:
    vals = [int(w) for w in weights]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError("weights must be a non-empty sequence of positive integers")

    n = len(vals)
    total = sum(vals)
    half = total / 2.0

    rooted_edges: list[tuple[int, int, float]] = []
    for j, a_j in enumerate(vals):
        v_node = 2 + j
        rooted_edges.append((0, v_node, float(a_j)))
        rooted_edges.append((1, v_node, float(a_j)))

    rooted_graph = WeightedGraph(num_vertices=n + 2, edges=rooted_edges)

    unrooted_edges = list(rooted_edges)
    unrooted_edges.append((0, n + 2, float(total)))
    unrooted_edges.append((1, n + 3, float(total)))
    unrooted_graph = WeightedGraph(num_vertices=n + 4, edges=unrooted_edges)

    return PartitionReductionInstance(
        weights=vals,
        total_sum=total,
        target_half_sum=half,
        is_even_sum=(total % 2 == 0),
        rooted_graph=rooted_graph,
        roots=(0, 1),
        rooted_threshold=half,
        unrooted_graph=unrooted_graph,
        unrooted_threshold=1.5 * float(total),
    )


def map_partition_to_rooted_trees(
    inst: PartitionReductionInstance,
    group_0: Sequence[int],
) -> TreeCoverSolution:
    t0 = time.perf_counter()
    g0_set = set(int(i) for i in group_0)
    n = len(inst.weights)

    verts_0: set[int] = {0}
    edges_0: list[tuple[int, int, float]] = []
    verts_1: set[int] = {1}
    edges_1: list[tuple[int, int, float]] = []

    for j in range(n):
        v_node = 2 + j
        w = float(inst.weights[j])
        if j in g0_set:
            verts_0.add(v_node)
            edges_0.append((0, v_node, w))
        else:
            verts_1.add(v_node)
            edges_1.append((1, v_node, w))

    w0 = sum(e[2] for e in edges_0)
    w1 = sum(e[2] for e in edges_1)
    trees: list[tuple[int | None, set[int], list[tuple[int, int, float]]]] = [
        (0, verts_0, edges_0),
        (1, verts_1, edges_1),
    ]
    valid = verify_tree_cover_solution(inst.rooted_graph, trees, roots=inst.roots)
    return TreeCoverSolution(
        trees=trees,
        tree_weights=[w0, w1],
        max_tree_weight=max(w0, w1),
        total_tree_weight=w0 + w1,
        target_bound_b=inst.rooted_threshold,
        covered_vertices=verts_0 | verts_1,
        is_valid_cover=valid,
        method="partition_forward_mapping",
        runtime_sec=time.perf_counter() - t0,
    )


def extract_partition_from_rooted_trees(
    inst: PartitionReductionInstance,
    cover: TreeCoverSolution,
) -> tuple[bool, list[int], list[int]]:
    if not inst.is_even_sum or not cover.is_valid_cover:
        return False, [], list(range(len(inst.weights)))
    if cover.max_tree_weight > inst.rooted_threshold + 1e-6:
        return False, [], list(range(len(inst.weights)))

    verts_0 = cover.trees[0][1]
    group_0 = [j for j in range(len(inst.weights)) if (2 + j) in verts_0]
    g0_set = set(group_0)
    group_1 = [j for j in range(len(inst.weights)) if j not in g0_set]

    s0 = sum(inst.weights[j] for j in group_0)
    s1 = sum(inst.weights[j] for j in group_1)
    if s0 == s1 == inst.total_sum // 2:
        return True, group_0, group_1
    return False, [], list(range(len(inst.weights)))


def map_partition_to_unrooted_trees(
    inst: PartitionReductionInstance,
    group_0: Sequence[int],
) -> TreeCoverSolution:
    t0 = time.perf_counter()
    g0_set = set(int(i) for i in group_0)
    n = len(inst.weights)
    s_val = float(inst.total_sum)
    p0 = n + 2
    p1 = n + 3

    verts_0: set[int] = {0, p0}
    edges_0: list[tuple[int, int, float]] = [(0, p0, s_val)]
    verts_1: set[int] = {1, p1}
    edges_1: list[tuple[int, int, float]] = [(1, p1, s_val)]

    for j in range(n):
        v_node = 2 + j
        w = float(inst.weights[j])
        if j in g0_set:
            verts_0.add(v_node)
            edges_0.append((0, v_node, w))
        else:
            verts_1.add(v_node)
            edges_1.append((1, v_node, w))

    w0 = sum(e[2] for e in edges_0)
    w1 = sum(e[2] for e in edges_1)
    trees: list[tuple[int | None, set[int], list[tuple[int, int, float]]]] = [
        (0, verts_0, edges_0),
        (1, verts_1, edges_1),
    ]
    valid = verify_tree_cover_solution(inst.unrooted_graph, trees, roots=None)
    return TreeCoverSolution(
        trees=trees,
        tree_weights=[w0, w1],
        max_tree_weight=max(w0, w1),
        total_tree_weight=w0 + w1,
        target_bound_b=inst.unrooted_threshold,
        covered_vertices=verts_0 | verts_1,
        is_valid_cover=valid,
        method="partition_unrooted_forward_mapping",
        runtime_sec=time.perf_counter() - t0,
    )


def extract_partition_from_unrooted_trees(
    inst: PartitionReductionInstance,
    cover: TreeCoverSolution,
) -> tuple[bool, list[int], list[int]]:
    n = len(inst.weights)
    if not inst.is_even_sum or not cover.is_valid_cover or len(cover.trees) != 2:
        return False, [], list(range(n))
    if cover.max_tree_weight > inst.unrooted_threshold + 1e-6:
        return False, [], list(range(n))

    verts_a = cover.trees[0][1]
    verts_b = cover.trees[1][1]
    if 0 in verts_a and 0 not in verts_b:
        verts_with_0 = verts_a
    elif 0 in verts_b and 0 not in verts_a:
        verts_with_0 = verts_b
    else:
        return False, [], list(range(n))

    group_0 = [j for j in range(n) if (2 + j) in verts_with_0]
    g0_set = set(group_0)
    group_1 = [j for j in range(n) if j not in g0_set]

    s0 = sum(inst.weights[j] for j in group_0)
    s1 = sum(inst.weights[j] for j in group_1)
    if s0 == s1 == inst.total_sum // 2:
        return True, group_0, group_1
    return False, [], list(range(n))


def double_tree_walk(
    num_vertices: int,
    tree_edges: Sequence[tuple[int, int, float]],
    root: int,
    metric_dist: np.ndarray | None = None,
) -> TreeTourResult:
    if not (0 <= root < num_vertices):
        raise ValueError(f"Root {root} out of range [0, {num_vertices})")

    adj: dict[int, list[tuple[int, float]]] = {root: []}
    tree_weight = 0.0
    for u, v, w in tree_edges:
        fw = float(w)
        if fw < 0.0:
            raise ValueError("Tree edge weights must be non-negative")
        tree_weight += fw
        adj.setdefault(u, []).append((v, fw))
        adj.setdefault(v, []).append((u, fw))

    dist_from_root: dict[int, float] = {root: 0.0}
    hop_depth: dict[int, int] = {root: 0}
    parent: dict[int, int] = {root: -1}
    children: dict[int, list[tuple[int, float]]] = {v: [] for v in adj}
    queue: deque[int] = deque([root])

    while queue:
        cur = queue.popleft()
        for nxt, w in adj[cur]:
            if nxt not in dist_from_root:
                dist_from_root[nxt] = dist_from_root[cur] + w
                hop_depth[nxt] = hop_depth[cur] + 1
                parent[nxt] = cur
                children[cur].append((nxt, w))
                queue.append(nxt)

    if len(dist_from_root) != len(adj) or len(tree_edges) != len(adj) - 1:
        raise ValueError("Provided edges do not form a connected tree containing root")

    deepest_node = max(dist_from_root, key=lambda v: dist_from_root[v])
    max_depth = dist_from_root[deepest_node]

    preferred_last_child: dict[int, int] = {}
    cur_back = deepest_node
    while parent[cur_back] != -1:
        p = parent[cur_back]
        preferred_last_child[p] = cur_back
        cur_back = p

    for u in children:
        last_c = preferred_last_child.get(u)
        children[u].sort(key=lambda item: (1 if item[0] == last_c else 0, item[0]))

    closed_walk: list[int] = [root]
    closed_cost = 0.0
    stack: list[tuple[int, int, float]] = [(root, 0, 0.0)]

    while stack:
        u, c_idx, w_back = stack[-1]
        if c_idx < len(children[u]):
            nxt, w_down = children[u][c_idx]
            stack[-1] = (u, c_idx + 1, w_back)
            closed_walk.append(nxt)
            closed_cost += w_down
            stack.append((nxt, 0, w_down))
        else:
            stack.pop()
            if stack:
                parent_u = stack[-1][0]
                closed_walk.append(parent_u)
                closed_cost += w_back

    edge_w_lookup: dict[tuple[int, int], float] = {}
    for u, v, w in tree_edges:
        edge_w_lookup[(u, v)] = float(w)
        edge_w_lookup[(v, u)] = float(w)

    seen: set[int] = set()
    preorder: list[int] = []
    last_new_idx = 0
    for idx, v in enumerate(closed_walk):
        if v not in seen:
            seen.add(v)
            preorder.append(v)
            last_new_idx = idx

    open_walk = closed_walk[: last_new_idx + 1]
    open_cost = sum(
        edge_w_lookup[(open_walk[t], open_walk[t + 1])]
        for t in range(len(open_walk) - 1)
    )

    shortcut_tour = (preorder + [root]) if len(preorder) > 1 else [root]
    if metric_dist is None:
        def _tree_pair_dist(a: int, b: int) -> float:
            ca, cb = a, b
            while hop_depth[ca] > hop_depth[cb]:
                ca = parent[ca]
            while hop_depth[cb] > hop_depth[ca]:
                cb = parent[cb]
            while ca != cb:
                ca = parent[ca]
                cb = parent[cb]
            return dist_from_root[a] + dist_from_root[b] - 2.0 * dist_from_root[ca]

        shortcut_cost = sum(
            _tree_pair_dist(shortcut_tour[t], shortcut_tour[t + 1])
            for t in range(len(shortcut_tour) - 1)
        )
    else:
        metric_mat = np.asarray(metric_dist, dtype=np.float64)
        shortcut_cost = sum(
            float(metric_mat[shortcut_tour[t], shortcut_tour[t + 1]])
            for t in range(len(shortcut_tour) - 1)
        )

    ok_2x = (
        closed_cost <= 2.0 * tree_weight + 1e-9
        and open_cost <= 2.0 * tree_weight + 1e-9
        and shortcut_cost <= 2.0 * tree_weight + 1e-9
    )

    return TreeTourResult(
        root=root,
        tree_edges=[(u, v, float(w)) for u, v, w in tree_edges],
        tree_weight=tree_weight,
        max_root_leaf_distance=max_depth,
        closed_euler_walk=closed_walk,
        closed_walk_cost=closed_cost,
        open_deepest_leaf_walk=open_walk,
        open_walk_cost=open_cost,
        shortcut_tour=shortcut_tour,
        shortcut_metric_cost=shortcut_cost,
        satisfies_2x_bound=ok_2x,
    )


def stc_tour_vs_coarse_tree_bound(num_coarse_megacells: int) -> dict[str, int | float]:
    if num_coarse_megacells < 1:
        raise ValueError("num_coarse_megacells must be >= 1")
    coarse_tree_edges = num_coarse_megacells - 1
    center_tree_weight = 2 * coarse_tree_edges
    inter_megacell_steps = 2 * coarse_tree_edges
    intra_megacell_steps = 2 * num_coarse_megacells + 2
    fine_cells = 4 * num_coarse_megacells
    stc_closed_tour_steps = inter_megacell_steps + intra_megacell_steps
    stc_open_walk_steps = stc_closed_tour_steps - 1
    subdivided_2x_tree_weight = center_tree_weight + 2
    return {
        "coarse_megacells": num_coarse_megacells,
        "coarse_tree_weight": coarse_tree_edges,
        "center_to_center_tree_weight": center_tree_weight,
        "inter_megacell_steps": inter_megacell_steps,
        "intra_megacell_steps": intra_megacell_steps,
        "fine_cells_covered": fine_cells,
        "stc_closed_tour_length": stc_closed_tour_steps,
        "stc_open_walk_length": stc_open_walk_steps,
        "subdivided_tree_weight": subdivided_2x_tree_weight,
        "ratio_to_subdivided_tree": stc_closed_tour_steps / float(subdivided_2x_tree_weight),
    }


def coarse_tree_cover_to_stc_makespan_bound(
    opt_coarse_tree_weight: int,
    approx_coarse_tree_weight: int,
) -> dict[str, int | float | bool]:
    if opt_coarse_tree_weight < 0 or approx_coarse_tree_weight < 0:
        raise ValueError("Coarse tree weights must be non-negative")
    opt_stc_closed_makespan = 4 * opt_coarse_tree_weight + 4
    approx_stc_closed_makespan = 4 * approx_coarse_tree_weight + 4
    stc_makespan_ratio = approx_stc_closed_makespan / float(opt_stc_closed_makespan)
    return {
        "opt_coarse_tree_weight": opt_coarse_tree_weight,
        "approx_coarse_tree_weight": approx_coarse_tree_weight,
        "opt_stc_closed_makespan": opt_stc_closed_makespan,
        "approx_stc_closed_makespan": approx_stc_closed_makespan,
        "stc_makespan_ratio": stc_makespan_ratio,
        "within_4x_stc_makespan": approx_stc_closed_makespan <= 4 * opt_stc_closed_makespan,
    }


def solve_exact_rooted_tree_cover_milp(
    graph: WeightedGraph,
    roots: Sequence[int],
    time_limit_sec: float = 15.0,
) -> TreeCoverSolution:
    t0 = time.perf_counter()
    n = graph.num_vertices
    k = len(roots)
    if k == 0:
        raise ValueError("roots must be non-empty")

    if n <= set(roots).__len__() and set(range(n)).issubset(set(roots)):
        trees_trivial: list[tuple[int | None, set[int], list[tuple[int, int, float]]]] = [
            (int(r), {int(r)}, []) for r in roots
        ]
        return TreeCoverSolution(
            trees=trees_trivial,
            tree_weights=[0.0] * k,
            max_tree_weight=0.0,
            total_tree_weight=0.0,
            target_bound_b=0.0,
            covered_vertices=set(range(n)),
            is_valid_cover=True,
            method="exact_rooted_milp",
            runtime_sec=time.perf_counter() - t0,
        )

    arcs: list[tuple[int, int, float]] = []
    in_arcs: list[list[int]] = [[] for _ in range(n)]
    out_arcs: list[list[int]] = [[] for _ in range(n)]
    for u, v, w in graph.edges:
        fw = float(w)
        a_fwd = len(arcs)
        arcs.append((u, v, fw))
        out_arcs[u].append(a_fwd)
        in_arcs[v].append(a_fwd)

        a_rev = len(arcs)
        arcs.append((v, u, fw))
        out_arcs[v].append(a_rev)
        in_arcs[u].append(a_rev)

    num_arcs = len(arcs)
    offset_x = 0
    offset_y = k * n
    offset_f = k * n + k * num_arcs
    m_idx = k * n + 2 * k * num_arcs
    num_vars = m_idx + 1

    def idx_x(i: int, v: int) -> int:
        return offset_x + i * n + v

    def idx_y(i: int, a: int) -> int:
        return offset_y + i * num_arcs + a

    def idx_f(i: int, a: int) -> int:
        return offset_f + i * num_arcs + a

    c_obj = np.zeros(num_vars, dtype=np.float64)
    c_obj[m_idx] = 1.0

    integrality = np.zeros(num_vars, dtype=int)
    integrality[:offset_f] = 1

    lb = np.zeros(num_vars, dtype=np.float64)
    ub = np.ones(num_vars, dtype=np.float64)
    ub[offset_f:m_idx] = float(max(1, n - 1))
    total_w = sum(float(w) for _, _, w in graph.edges)
    ub[m_idx] = max(1.0, total_w)

    for i, r in enumerate(roots):
        lb[idx_x(i, r)] = 1.0
        ub[idx_x(i, r)] = 1.0

    rows: list[np.ndarray] = []
    row_lb: list[float] = []
    row_ub: list[float] = []

    for v in range(n):
        row = np.zeros(num_vars, dtype=np.float64)
        for i in range(k):
            row[idx_x(i, v)] = 1.0
        rows.append(row)
        row_lb.append(1.0)
        row_ub.append(np.inf)

    for i, r in enumerate(roots):
        for v in range(n):
            row = np.zeros(num_vars, dtype=np.float64)
            for a in in_arcs[v]:
                row[idx_y(i, a)] = 1.0
            if v != r:
                row[idx_x(i, v)] = -1.0
            rows.append(row)
            row_lb.append(0.0)
            row_ub.append(0.0)

    for i in range(k):
        for e_idx in range(len(graph.edges)):
            a_fwd = 2 * e_idx
            a_rev = 2 * e_idx + 1
            u_e, v_e, _ = graph.edges[e_idx]
            for end_v in (u_e, v_e):
                row = np.zeros(num_vars, dtype=np.float64)
                row[idx_y(i, a_fwd)] = 1.0
                row[idx_y(i, a_rev)] = 1.0
                row[idx_x(i, end_v)] = -1.0
                rows.append(row)
                row_lb.append(-np.inf)
                row_ub.append(0.0)

    for i, r in enumerate(roots):
        for v in range(n):
            if v == r:
                continue
            row = np.zeros(num_vars, dtype=np.float64)
            for a in in_arcs[v]:
                row[idx_f(i, a)] = 1.0
            for a in out_arcs[v]:
                row[idx_f(i, a)] -= 1.0
            row[idx_x(i, v)] = -1.0
            rows.append(row)
            row_lb.append(0.0)
            row_ub.append(0.0)

    cap = float(max(1, n - 1))
    for i in range(k):
        for a in range(num_arcs):
            row = np.zeros(num_vars, dtype=np.float64)
            row[idx_f(i, a)] = 1.0
            row[idx_y(i, a)] = -cap
            rows.append(row)
            row_lb.append(-np.inf)
            row_ub.append(0.0)

    for i in range(k):
        row = np.zeros(num_vars, dtype=np.float64)
        for a, (_, _, fw) in enumerate(arcs):
            row[idx_y(i, a)] = fw
        row[m_idx] = -1.0
        rows.append(row)
        row_lb.append(-np.inf)
        row_ub.append(0.0)

    mat_a = np.vstack(rows)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(mat_a, row_lb, row_ub),
        options={"time_limit": time_limit_sec},
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"Rooted tree cover MILP failed: {res.message}")

    sol_x = res.x
    trees: list[tuple[int | None, set[int], list[tuple[int, int, float]]]] = []
    weights_out: list[float] = []
    covered: set[int] = set()

    for i, r in enumerate(roots):
        raw_verts = {v for v in range(n) if sol_x[idx_x(i, v)] > 0.5}
        raw_verts.add(int(r))
        raw_edges: list[tuple[int, int, float]] = []
        for a, (u, v, fw) in enumerate(arcs):
            if sol_x[idx_y(i, a)] > 0.5:
                eu, ev = (u, v) if u <= v else (v, u)
                raw_edges.append((eu, ev, fw))
        clean_verts, clean_edges = _extract_spanning_tree_of_subgraph(
            int(r), raw_verts, raw_edges
        )
        tw = sum(e[2] for e in clean_edges)
        trees.append((int(r), clean_verts, clean_edges))
        weights_out.append(tw)
        covered.update(clean_verts)

    valid = verify_tree_cover_solution(graph, trees, roots=roots)
    max_w = max(weights_out, default=0.0)
    return TreeCoverSolution(
        trees=trees,
        tree_weights=weights_out,
        max_tree_weight=max_w,
        total_tree_weight=sum(weights_out),
        target_bound_b=float(res.fun),
        covered_vertices=covered,
        is_valid_cover=valid,
        method="exact_rooted_milp",
        runtime_sec=time.perf_counter() - t0,
    )


def solve_exact_unrooted_tree_cover_milp(
    graph: WeightedGraph,
    k: int,
    time_limit_sec: float = 60.0,
) -> TreeCoverSolution:
    t0 = time.perf_counter()
    n = graph.num_vertices
    if k < 1:
        raise ValueError("k must be >= 1")
    if n <= k:
        trees_trivial: list[tuple[int | None, set[int], list[tuple[int, int, float]]]] = []
        for i in range(k):
            v = min(i, n - 1) if n > 0 else 0
            verts = {v} if n > 0 else set()
            trees_trivial.append((v if n > 0 else None, verts, []))
        return TreeCoverSolution(
            trees=trees_trivial,
            tree_weights=[0.0] * k,
            max_tree_weight=0.0,
            total_tree_weight=0.0,
            target_bound_b=0.0,
            covered_vertices=set(range(n)),
            is_valid_cover=True,
            method="exact_unrooted_milp",
            runtime_sec=time.perf_counter() - t0,
        )

    arcs: list[tuple[int, int, float]] = []
    in_arcs: list[list[int]] = [[] for _ in range(n)]
    out_arcs: list[list[int]] = [[] for _ in range(n)]
    for u, v, w in graph.edges:
        fw = float(w)
        a_fwd = len(arcs)
        arcs.append((u, v, fw))
        out_arcs[u].append(a_fwd)
        in_arcs[v].append(a_fwd)

        a_rev = len(arcs)
        arcs.append((v, u, fw))
        out_arcs[v].append(a_rev)
        in_arcs[u].append(a_rev)

    num_arcs = len(arcs)
    offset_x = 0
    offset_r = k * n
    offset_y = 2 * k * n
    offset_f = 2 * k * n + k * num_arcs
    offset_s = 2 * k * n + 2 * k * num_arcs
    m_idx = 3 * k * n + 2 * k * num_arcs
    num_vars = m_idx + 1

    def idx_x(i: int, v: int) -> int:
        return offset_x + i * n + v

    def idx_r(i: int, v: int) -> int:
        return offset_r + i * n + v

    def idx_y(i: int, a: int) -> int:
        return offset_y + i * num_arcs + a

    def idx_f(i: int, a: int) -> int:
        return offset_f + i * num_arcs + a

    def idx_s(i: int, v: int) -> int:
        return offset_s + i * n + v

    c_obj = np.zeros(num_vars, dtype=np.float64)
    c_obj[m_idx] = 1.0

    integrality = np.zeros(num_vars, dtype=int)
    integrality[:offset_f] = 1

    cap = float(max(1, n - 1))
    lb = np.zeros(num_vars, dtype=np.float64)
    ub = np.ones(num_vars, dtype=np.float64)
    ub[offset_f:offset_s] = cap
    ub[offset_s:m_idx] = cap
    total_w = sum(float(w) for _, _, w in graph.edges)
    ub[m_idx] = max(1.0, total_w)

    rows: list[np.ndarray] = []
    row_lb: list[float] = []
    row_ub: list[float] = []

    for v in range(n):
        row = np.zeros(num_vars, dtype=np.float64)
        for i in range(k):
            row[idx_x(i, v)] = 1.0
        rows.append(row)
        row_lb.append(1.0)
        row_ub.append(np.inf)

    for v in range(n):
        row = np.zeros(num_vars, dtype=np.float64)
        for i in range(k):
            row[idx_r(i, v)] = 1.0
        rows.append(row)
        row_lb.append(-np.inf)
        row_ub.append(1.0)

    for i in range(k):
        row = np.zeros(num_vars, dtype=np.float64)
        for v in range(n):
            row[idx_r(i, v)] = 1.0
        rows.append(row)
        row_lb.append(1.0)
        row_ub.append(1.0)

    for i in range(k - 1):
        row = np.zeros(num_vars, dtype=np.float64)
        for v in range(n):
            row[idx_r(i, v)] = float(v)
            row[idx_r(i + 1, v)] = -float(v)
        rows.append(row)
        row_lb.append(-np.inf)
        row_ub.append(-1.0)

    for i in range(k):
        for v in range(n):
            row = np.zeros(num_vars, dtype=np.float64)
            row[idx_r(i, v)] = 1.0
            row[idx_x(i, v)] = -1.0
            rows.append(row)
            row_lb.append(-np.inf)
            row_ub.append(0.0)

    for i in range(k):
        for v in range(n):
            row = np.zeros(num_vars, dtype=np.float64)
            for a in in_arcs[v]:
                row[idx_y(i, a)] = 1.0
            row[idx_x(i, v)] = -1.0
            row[idx_r(i, v)] = 1.0
            rows.append(row)
            row_lb.append(0.0)
            row_ub.append(0.0)

    for i in range(k):
        for e_idx in range(len(graph.edges)):
            a_fwd = 2 * e_idx
            a_rev = 2 * e_idx + 1
            u_e, v_e, _ = graph.edges[e_idx]
            for end_v in (u_e, v_e):
                row = np.zeros(num_vars, dtype=np.float64)
                row[idx_y(i, a_fwd)] = 1.0
                row[idx_y(i, a_rev)] = 1.0
                row[idx_x(i, end_v)] = -1.0
                rows.append(row)
                row_lb.append(-np.inf)
                row_ub.append(0.0)

    for i in range(k):
        for v in range(n):
            row = np.zeros(num_vars, dtype=np.float64)
            row[idx_s(i, v)] = 1.0
            row[idx_r(i, v)] = -cap
            rows.append(row)
            row_lb.append(-np.inf)
            row_ub.append(0.0)

    for i in range(k):
        for v in range(n):
            row = np.zeros(num_vars, dtype=np.float64)
            for a in in_arcs[v]:
                row[idx_f(i, a)] = 1.0
            row[idx_s(i, v)] = 1.0
            for a in out_arcs[v]:
                row[idx_f(i, a)] -= 1.0
            row[idx_x(i, v)] = -1.0
            row[idx_r(i, v)] = 1.0
            rows.append(row)
            row_lb.append(0.0)
            row_ub.append(0.0)

    for i in range(k):
        for a in range(num_arcs):
            row = np.zeros(num_vars, dtype=np.float64)
            row[idx_f(i, a)] = 1.0
            row[idx_y(i, a)] = -cap
            rows.append(row)
            row_lb.append(-np.inf)
            row_ub.append(0.0)

    for i in range(k):
        row = np.zeros(num_vars, dtype=np.float64)
        for a, (_, _, fw) in enumerate(arcs):
            row[idx_y(i, a)] = fw
        row[m_idx] = -1.0
        rows.append(row)
        row_lb.append(-np.inf)
        row_ub.append(0.0)

    mat_a = np.vstack(rows)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(mat_a, row_lb, row_ub),
        options={"time_limit": time_limit_sec},
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"Unrooted tree cover MILP failed: {res.message}")

    sol_x = res.x
    trees: list[tuple[int | None, set[int], list[tuple[int, int, float]]]] = []
    weights_out: list[float] = []
    covered: set[int] = set()

    for i in range(k):
        chosen_root = max(range(n), key=lambda v: sol_x[idx_r(i, v)])
        raw_verts = {v for v in range(n) if sol_x[idx_x(i, v)] > 0.5}
        raw_verts.add(chosen_root)
        raw_edges: list[tuple[int, int, float]] = []
        for a, (u, v, fw) in enumerate(arcs):
            if sol_x[idx_y(i, a)] > 0.5:
                eu, ev = (u, v) if u <= v else (v, u)
                raw_edges.append((eu, ev, fw))
        clean_verts, clean_edges = _extract_spanning_tree_of_subgraph(
            chosen_root, raw_verts, raw_edges
        )
        tw = sum(e[2] for e in clean_edges)
        trees.append((chosen_root, clean_verts, clean_edges))
        weights_out.append(tw)
        covered.update(clean_verts)

    valid = verify_tree_cover_solution(graph, trees, roots=None)
    max_w = max(weights_out, default=0.0)
    return TreeCoverSolution(
        trees=trees,
        tree_weights=weights_out,
        max_tree_weight=max_w,
        total_tree_weight=sum(weights_out),
        target_bound_b=float(res.fun),
        covered_vertices=covered,
        is_valid_cover=valid,
        method="exact_unrooted_milp",
        runtime_sec=time.perf_counter() - t0,
    )


def verify_np_hardness_reduction(weights: Sequence[int]) -> dict[str, Any]:
    can_part, g0, g1 = solve_partition_exact(weights)
    inst = reduce_partition_to_tree_cover(weights)
    rooted_opt = solve_exact_rooted_tree_cover_milp(inst.rooted_graph, inst.roots)
    unrooted_opt = solve_exact_unrooted_tree_cover_milp(inst.unrooted_graph, k=2)

    rooted_meets_b = rooted_opt.max_tree_weight <= inst.rooted_threshold + 1e-6
    unrooted_meets_b = unrooted_opt.max_tree_weight <= inst.unrooted_threshold + 1e-6
    extracted_ok, ext_g0, ext_g1 = extract_partition_from_rooted_trees(inst, rooted_opt)
    unrooted_extracted_ok, _, _ = extract_partition_from_unrooted_trees(inst, unrooted_opt)

    return {
        "weights": list(inst.weights),
        "total_sum": inst.total_sum,
        "partition_feasible": can_part,
        "partition_groups": (g0, g1),
        "rooted_threshold": inst.rooted_threshold,
        "rooted_opt_makespan": rooted_opt.max_tree_weight,
        "rooted_meets_threshold": rooted_meets_b,
        "unrooted_threshold": inst.unrooted_threshold,
        "unrooted_opt_makespan": unrooted_opt.max_tree_weight,
        "unrooted_meets_threshold": unrooted_meets_b,
        "extracted_partition_valid": extracted_ok,
        "unrooted_extracted_partition_valid": unrooted_extracted_ok,
        "extracted_groups": (ext_g0, ext_g1),
        "iff_verified": (
            can_part
            == rooted_meets_b
            == unrooted_meets_b
            == extracted_ok
            == unrooted_extracted_ok
        ),
    }


def _split_rooted_tree_chunks(
    root: int,
    tree_vertices: set[int],
    tree_edges: Sequence[tuple[int, int, float]],
    chunk_min_weight: float,
    stop_tree_weight: float,
) -> tuple[list[tuple[set[int], list[tuple[int, int, float]]]], tuple[set[int], list[tuple[int, int, float]]]]:
    active_verts = set(tree_vertices)
    adj: dict[int, dict[int, float]] = {v: {} for v in active_verts}
    total_w = 0.0
    for u, v, w in tree_edges:
        fw = float(w)
        adj[u][v] = fw
        adj[v][u] = fw
        total_w += fw

    chunks: list[tuple[set[int], list[tuple[int, int, float]]]] = []

    while total_w > stop_tree_weight + 1e-9:
        parent: dict[int, int] = {root: -1}
        depth: dict[int, int] = {root: 0}
        children: dict[int, list[int]] = {v: [] for v in active_verts}
        order: list[int] = []
        queue: deque[int] = deque([root])
        while queue:
            cur = queue.popleft()
            order.append(cur)
            for nxt in adj[cur]:
                if nxt not in parent:
                    parent[nxt] = cur
                    depth[nxt] = depth[cur] + 1
                    children[cur].append(nxt)
                    queue.append(nxt)

        sub_w: dict[int, float] = {v: 0.0 for v in order}
        for u in reversed(order):
            for c in children[u]:
                sub_w[u] += adj[u][c] + sub_w[c]

        heavy_nodes = [v for v in order if sub_w[v] > chunk_min_weight + 1e-9]
        if not heavy_nodes:
            break
        u_split = max(heavy_nodes, key=lambda v: depth[v])

        branch_list = [
            (adj[u_split][c] + sub_w[c], c) for c in children[u_split]
        ]
        branch_list.sort(key=lambda item: item[0], reverse=True)

        chosen_children: list[int] = []
        acc_w = 0.0
        for bw, c in branch_list:
            chosen_children.append(c)
            acc_w += bw
            if acc_w >= chunk_min_weight - 1e-9:
                break

        chunk_verts: set[int] = {u_split}
        chunk_edges: list[tuple[int, int, float]] = []
        removed_w = 0.0

        for c in chosen_children:
            w_uc = adj[u_split].pop(c)
            adj[c].pop(u_split)
            eu, ev = (u_split, c) if u_split <= c else (c, u_split)
            chunk_edges.append((eu, ev, w_uc))
            removed_w += w_uc

            sub_q: deque[int] = deque([c])
            seen_sub: set[int] = {c}
            while sub_q:
                sv = sub_q.popleft()
                chunk_verts.add(sv)
                for sn, sw in list(adj[sv].items()):
                    if sn not in seen_sub:
                        seen_sub.add(sn)
                        a, b = (sv, sn) if sv <= sn else (sn, sv)
                        chunk_edges.append((a, b, sw))
                        removed_w += sw
                        sub_q.append(sn)
                adj.pop(sv, None)
                active_verts.discard(sv)

        total_w -= removed_w
        chunks.append((chunk_verts, chunk_edges))

    rem_edges: list[tuple[int, int, float]] = []
    for u in sorted(active_verts):
        for v, w in adj[u].items():
            if u < v:
                rem_edges.append((u, v, w))

    return chunks, (active_verts, rem_edges)


def _test_bound_unrooted(
    graph: WeightedGraph,
    k: int,
    bound_b: float,
) -> list[tuple[int | None, set[int], list[tuple[int, int, float]]]] | None:
    n = graph.num_vertices
    if n == 0:
        return [(None, set(), []) for _ in range(k)]

    valid_edges = [
        (u, v, float(w)) for u, v, w in graph.edges if float(w) <= bound_b + 1e-9
    ]
    valid_edges.sort(key=lambda e: (e[2], min(e[0], e[1]), max(e[0], e[1])))

    uf = _UnionFind(n)
    mst_edges_by_node: list[list[tuple[int, int, float]]] = [[] for _ in range(n)]
    selected_mst_edges: list[tuple[int, int, float]] = []
    for u, v, w in valid_edges:
        if uf.union(u, v):
            selected_mst_edges.append((u, v, w))

    comp_verts: dict[int, set[int]] = {}
    for v in range(n):
        comp_verts.setdefault(uf.find(v), set()).add(v)

    if len(comp_verts) > k:
        return None

    comp_edges: dict[int, list[tuple[int, int, float]]] = {
        cid: [] for cid in comp_verts
    }
    for u, v, w in selected_mst_edges:
        comp_edges[uf.find(u)].append((u, v, w))

    produced: list[tuple[int | None, set[int], list[tuple[int, int, float]]]] = []
    for cid in sorted(comp_verts):
        verts = comp_verts[cid]
        edges = comp_edges[cid]
        root = min(verts)
        if bound_b <= 1e-12:
            produced.append((root, verts, edges))
            continue

        chunks, (rem_v, rem_e) = _split_rooted_tree_chunks(
            root=root,
            tree_vertices=verts,
            tree_edges=edges,
            chunk_min_weight=2.0 * bound_b,
            stop_tree_weight=4.0 * bound_b,
        )
        for cv, ce in chunks:
            produced.append((min(cv), cv, ce))
        produced.append((min(rem_v), rem_v, rem_e))
        if len(produced) > k:
            return None

    while len(produced) < k:
        produced.append((0, {0}, []))

    return produced


def even_et_al_unrooted_tree_cover(
    graph: WeightedGraph,
    k: int,
) -> TreeCoverSolution:
    t0 = time.perf_counter()
    if k < 1:
        raise ValueError("k must be >= 1")
    n = graph.num_vertices
    if n <= k:
        trees_small: list[tuple[int | None, set[int], list[tuple[int, int, float]]]] = []
        for i in range(k):
            v = min(i, n - 1) if n > 0 else 0
            trees_small.append((v if n > 0 else None, {v} if n > 0 else set(), []))
        return TreeCoverSolution(
            trees=trees_small,
            tree_weights=[0.0] * k,
            max_tree_weight=0.0,
            total_tree_weight=0.0,
            target_bound_b=0.0,
            covered_vertices=set(range(n)),
            is_valid_cover=True,
            method="even_et_al_2004_unrooted_4approx",
            runtime_sec=time.perf_counter() - t0,
        )

    zero_try = _test_bound_unrooted(graph, k, 0.0)
    if zero_try is not None:
        w_zero = [sum(e[2] for e in t[2]) for t in zero_try]
        return TreeCoverSolution(
            trees=zero_try,
            tree_weights=w_zero,
            max_tree_weight=max(w_zero, default=0.0),
            total_tree_weight=sum(w_zero),
            target_bound_b=0.0,
            covered_vertices=set(range(n)),
            is_valid_cover=verify_tree_cover_solution(graph, zero_try),
            method="even_et_al_2004_unrooted_4approx",
            runtime_sec=time.perf_counter() - t0,
        )

    hi = sum(float(w) for _, _, w in graph.edges)
    best_trees = _test_bound_unrooted(graph, k, hi)
    if best_trees is None:
        raise ValueError("Graph has more connected components than k")

    all_integral = all(abs(w - round(w)) < 1e-9 for _, _, w in graph.edges)
    if all_integral:
        lo_int = 1
        hi_int = int(round(hi))
        while lo_int < hi_int:
            mid_int = (lo_int + hi_int) // 2
            cand = _test_bound_unrooted(graph, k, float(mid_int))
            if cand is not None:
                hi_int = mid_int
                best_trees = cand
            else:
                lo_int = mid_int + 1
        hi = float(hi_int)
    else:
        lo = 0.0
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            cand = _test_bound_unrooted(graph, k, mid)
            if cand is not None:
                hi = mid
                best_trees = cand
            else:
                lo = mid

    weights_out = [sum(e[2] for e in t[2]) for t in best_trees]
    covered: set[int] = set()
    for _, vset, _ in best_trees:
        covered.update(vset)

    return TreeCoverSolution(
        trees=best_trees,
        tree_weights=weights_out,
        max_tree_weight=max(weights_out, default=0.0),
        total_tree_weight=sum(weights_out),
        target_bound_b=hi,
        covered_vertices=covered,
        is_valid_cover=verify_tree_cover_solution(graph, best_trees),
        method="even_et_al_2004_unrooted_4approx",
        runtime_sec=time.perf_counter() - t0,
    )


def _reconstruct_shortest_path_edges(
    root: int,
    target: int,
    parent: Sequence[int],
    edge_lookup: dict[tuple[int, int], float],
) -> tuple[set[int], list[tuple[int, int, float]]]:
    verts: set[int] = {target}
    edges: list[tuple[int, int, float]] = []
    cur = target
    while cur != root:
        p = parent[cur]
        if p < 0:
            break
        key = (cur, p) if cur <= p else (p, cur)
        edges.append((key[0], key[1], edge_lookup[key]))
        verts.add(p)
        cur = p
    return verts, edges


def _test_bound_rooted(
    graph: WeightedGraph,
    roots: Sequence[int],
    bound_b: float,
    root_dists: list[np.ndarray],
    root_parents: list[list[int]],
    edge_lookup: dict[tuple[int, int], float],
) -> list[tuple[int | None, set[int], list[tuple[int, int, float]]]] | None:
    n = graph.num_vertices
    k = len(roots)

    for v in range(n):
        if min(float(root_dists[i][v]) for i in range(k)) > bound_b + 1e-9:
            return None

    valid_edges = [
        (u, v, float(w)) for u, v, w in graph.edges if float(w) <= bound_b + 1e-9
    ]
    valid_edges.sort(key=lambda e: (e[2], min(e[0], e[1]), max(e[0], e[1])))

    uf = _UnionFind(n)
    comp_root_owner: dict[int, int] = {}
    for i, r in enumerate(roots):
        comp_root_owner[uf.find(r)] = i

    forest_edges: list[tuple[int, int, float]] = []
    for u, v, w in valid_edges:
        ru, rv = uf.find(u), uf.find(v)
        if ru == rv:
            continue
        owner_u = comp_root_owner.get(ru)
        owner_v = comp_root_owner.get(rv)
        if owner_u is not None and owner_v is not None:
            continue
        uf.union(ru, rv)
        new_rep = uf.find(ru)
        if owner_u is not None:
            comp_root_owner[new_rep] = owner_u
        elif owner_v is not None:
            comp_root_owner[new_rep] = owner_v
        forest_edges.append((u, v, w))

    for v in range(n):
        if uf.find(v) not in comp_root_owner:
            return None

    f_verts: list[set[int]] = [{int(r)} for r in roots]
    f_edges: list[list[tuple[int, int, float]]] = [[] for _ in range(k)]
    for v in range(n):
        owner = comp_root_owner[uf.find(v)]
        f_verts[owner].add(v)
    for u, v, w in forest_edges:
        owner = comp_root_owner[uf.find(u)]
        f_edges[owner].append((u, v, w))

    if bound_b <= 1e-12:
        return [(int(roots[i]), f_verts[i], f_edges[i]) for i in range(k)]

    chunks: list[tuple[set[int], list[tuple[int, int, float]]]] = []
    residuals: list[tuple[set[int], list[tuple[int, int, float]]]] = []

    for i, r in enumerate(roots):
        c_list, (rem_v, rem_e) = _split_rooted_tree_chunks(
            root=int(r),
            tree_vertices=f_verts[i],
            tree_edges=f_edges[i],
            chunk_min_weight=bound_b,
            stop_tree_weight=2.0 * bound_b,
        )
        chunks.extend(c_list)
        rem_w = sum(e[2] for e in rem_e)
        if rem_w > bound_b + 1e-9:
            chunks.append((rem_v, rem_e))
            residuals.append(({int(r)}, []))
        else:
            residuals.append((rem_v, rem_e))

    p = len(chunks)
    if p > k:
        return None

    matched_chunk_for_root: dict[int, tuple[int, int]] = {}
    if p > 0:
        big_m = 1e12
        cost_mat = np.full((p, k), big_m, dtype=np.float64)
        closest_node = np.full((p, k), -1, dtype=int)

        for q, (c_verts, _) in enumerate(chunks):
            for j in range(k):
                best_v = min(c_verts, key=lambda v: float(root_dists[j][v]))
                d_val = float(root_dists[j][best_v])
                if d_val <= bound_b + 1e-9:
                    cost_mat[q, j] = d_val
                    closest_node[q, j] = best_v

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        for q_idx, j_idx in zip(row_ind, col_ind):
            if cost_mat[q_idx, j_idx] >= big_m * 0.5:
                return None
            matched_chunk_for_root[int(j_idx)] = (
                int(q_idx),
                int(closest_node[q_idx, j_idx]),
            )

    final_trees: list[tuple[int | None, set[int], list[tuple[int, int, float]]]] = []
    for j, r in enumerate(roots):
        comb_v = set(residuals[j][0])
        comb_e = list(residuals[j][1])

        if j in matched_chunk_for_root:
            q_idx, target_v = matched_chunk_for_root[j]
            comb_v.update(chunks[q_idx][0])
            comb_e.extend(chunks[q_idx][1])
            sp_v, sp_e = _reconstruct_shortest_path_edges(
                int(r), target_v, root_parents[j], edge_lookup
            )
            comb_v.update(sp_v)
            comb_e.extend(sp_e)

        clean_v, clean_e = _extract_spanning_tree_of_subgraph(int(r), comb_v, comb_e)
        final_trees.append((int(r), clean_v, clean_e))

    return final_trees


def even_et_al_rooted_tree_cover(
    graph: WeightedGraph,
    roots: Sequence[int],
) -> TreeCoverSolution:
    t0 = time.perf_counter()
    k = len(roots)
    if k == 0:
        raise ValueError("roots must be non-empty")
    n = graph.num_vertices
    if len(set(roots)) != k:
        raise ValueError("roots must be distinct")
    if any(not (0 <= int(r) < n) for r in roots):
        raise ValueError(f"roots must be in [0, {n})")

    edge_lookup: dict[tuple[int, int], float] = {}
    for u, v, w in graph.edges:
        key = (u, v) if u <= v else (v, u)
        fw = float(w)
        if key not in edge_lookup or fw < edge_lookup[key]:
            edge_lookup[key] = fw

    root_dists: list[np.ndarray] = []
    root_parents: list[list[int]] = []
    for r in roots:
        d, p = graph.dijkstra(int(r))
        root_dists.append(d)
        root_parents.append(p)

    lb_dist = 0.0
    for v in range(n):
        min_d = min(float(root_dists[i][v]) for i in range(k))
        if not np.isfinite(min_d):
            raise ValueError(f"Vertex {v} is unreachable from all roots")
        if min_d > lb_dist:
            lb_dist = min_d

    if lb_dist <= 1e-12:
        zero_try = _test_bound_rooted(
            graph, roots, 0.0, root_dists, root_parents, edge_lookup
        )
        if zero_try is not None:
            w_zero = [sum(e[2] for e in t[2]) for t in zero_try]
            return TreeCoverSolution(
                trees=zero_try,
                tree_weights=w_zero,
                max_tree_weight=max(w_zero, default=0.0),
                total_tree_weight=sum(w_zero),
                target_bound_b=0.0,
                covered_vertices=set(range(n)),
                is_valid_cover=verify_tree_cover_solution(graph, zero_try, roots=roots),
                method="even_et_al_2004_rooted_4approx",
                runtime_sec=time.perf_counter() - t0,
            )

    hi = max(lb_dist, sum(float(w) for _, _, w in graph.edges))
    best_trees = _test_bound_rooted(
        graph, roots, hi, root_dists, root_parents, edge_lookup
    )
    if best_trees is None:
        raise ValueError("Graph cannot be covered by rooted trees from given roots")

    all_integral = all(abs(w - round(w)) < 1e-9 for _, _, w in graph.edges)
    if all_integral:
        lo_int = max(1, int(np.ceil(lb_dist - 1e-9)))
        hi_int = max(lo_int, int(round(hi)))
        cand_lo = _test_bound_rooted(
            graph, roots, float(lo_int), root_dists, root_parents, edge_lookup
        )
        if cand_lo is not None:
            hi = float(lo_int)
            best_trees = cand_lo
        else:
            lo_int += 1
            while lo_int < hi_int:
                mid_int = (lo_int + hi_int) // 2
                cand = _test_bound_rooted(
                    graph, roots, float(mid_int), root_dists, root_parents, edge_lookup
                )
                if cand is not None:
                    hi_int = mid_int
                    best_trees = cand
                else:
                    lo_int = mid_int + 1
            hi = float(hi_int)
    else:
        lo = max(0.0, lb_dist - 1e-9)
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            cand = _test_bound_rooted(
                graph, roots, mid, root_dists, root_parents, edge_lookup
            )
            if cand is not None:
                hi = mid
                best_trees = cand
            else:
                lo = mid

    weights_out = [sum(e[2] for e in t[2]) for t in best_trees]
    covered: set[int] = set()
    for _, vset, _ in best_trees:
        covered.update(vset)

    return TreeCoverSolution(
        trees=best_trees,
        tree_weights=weights_out,
        max_tree_weight=max(weights_out, default=0.0),
        total_tree_weight=sum(weights_out),
        target_bound_b=hi,
        covered_vertices=covered,
        is_valid_cover=verify_tree_cover_solution(graph, best_trees, roots=roots),
        method="even_et_al_2004_rooted_4approx",
        runtime_sec=time.perf_counter() - t0,
    )


def verify_even_et_al_4_approx(
    graph: WeightedGraph,
    k: int,
    roots: Sequence[int] | None = None,
    time_limit_sec: float = 15.0,
) -> ApproximationVerificationResult:
    if roots is not None:
        opt_sol = solve_exact_rooted_tree_cover_milp(
            graph, roots, time_limit_sec=time_limit_sec
        )
        approx_sol = even_et_al_rooted_tree_cover(graph, roots)
    else:
        opt_sol = solve_exact_unrooted_tree_cover_milp(
            graph, k, time_limit_sec=time_limit_sec
        )
        approx_sol = even_et_al_unrooted_tree_cover(graph, k)

    opt_w = opt_sol.max_tree_weight
    app_w = approx_sol.max_tree_weight
    if opt_w <= 1e-12:
        ratio = 1.0 if app_w <= 1e-12 else float("inf")
        within_4x = app_w <= 1e-9
    else:
        ratio = app_w / opt_w
        within_4x = app_w <= 4.0 * opt_w + 1e-7

    tour_costs: list[float] = []
    all_2x = True
    for r_node, verts, edges in approx_sol.trees:
        if not verts or r_node is None:
            tour_costs.append(0.0)
            continue
        tr = double_tree_walk(graph.num_vertices, edges, r_node)
        tour_costs.append(tr.closed_walk_cost)
        if not tr.satisfies_2x_bound:
            all_2x = False

    return ApproximationVerificationResult(
        opt_max_tree_weight=opt_w,
        approx_max_tree_weight=app_w,
        empirical_ratio=ratio,
        within_4x_bound=within_4x,
        closed_tour_makespan=max(tour_costs, default=0.0),
        tour_within_2x_tree_bound=all_2x,
    )


def tree_cover_grid_paths(
    grid: np.ndarray,
    robot_starts: Sequence[Cell],
    closed_tour: bool = True,
) -> tuple[list[list[Cell]], TreeCoverSolution]:
    graph, cells, cell_to_idx = WeightedGraph.from_grid(grid)
    root_indices = [cell_to_idx[s] for s in robot_starts]
    cover = even_et_al_rooted_tree_cover(graph, root_indices)

    paths: list[list[Cell]] = []
    for idx, (r_node, verts, edges) in enumerate(cover.trees):
        if r_node is None or len(verts) <= 1:
            paths.append([robot_starts[idx]])
            continue
        walk_res = double_tree_walk(graph.num_vertices, edges, r_node)
        node_seq = (
            walk_res.closed_euler_walk
            if closed_tour
            else walk_res.open_deepest_leaf_walk
        )
        paths.append([cells[v] for v in node_seq])

    return paths, cover
