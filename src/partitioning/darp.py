"""DARP (Divide Areas based on Robots' initial Positions) - Member 1.

Exports `darp_partition` (aliases: `solve_darp`, `run_darp`) returning an int32 array
with robot IDs 0..k-1 and -1 for obstacles.
(Owned by Member 1)
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.sparse import coo_matrix as _coo_matrix
    from scipy.sparse.csgraph import connected_components as _sp_cc
except ImportError:
    _coo_matrix = None
    _sp_cc = None

Coord = Tuple[int, int]

__all__ = [
    "DARP",
    "DARPConfig",
    "darp_partition",
    "solve_darp",
    "run_darp",
    "largest_free_component",
]


@dataclass
class DARPConfig:
    max_iter: int = 300
    lr: float = 0.02                    # used only when weighting="multiplicative"
    lr_decay: float = 0.99
    metric: str = "geodesic"            # "geodesic" | "euclidean"
    weighting: str = "additive"         # "additive" | "multiplicative"
    connectivity_weight: float = 0.5    # used only when weighting="multiplicative"
    seed: int = 42
    obstacle_value: int = -1
    balance_passes: int = 500
    balance_time_limit: float = 20.0
    balance_rel_tol: float = 0.01
    stall_iters: int = 8
    conn_check_every: int = 5
    unreachable: str = "drop"           # "drop" | "raise"
    record_every: int = 0               # >0 records frames every N iterations
    max_frames: int = 240


_RING = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
_POW2 = (1 << np.arange(8)).astype(np.int64)


def _build_removable_table() -> np.ndarray:
    """Lookup table: True if removing a cell does not disconnect its 4-neighbors locally."""
    table = np.zeros(256, dtype=bool)
    for mask in range(256):
        bits = [(mask >> j) & 1 for j in range(8)]
        if not any(bits[j] for j in (0, 2, 4, 6)):
            continue
        if all(bits):
            table[mask] = True
            continue
        runs = 0
        for j in range(8):
            if bits[j] and not bits[j - 1]:
                t, has_edge = j, False
                while bits[t % 8]:
                    if (t % 8) % 2 == 0:
                        has_edge = True
                    t += 1
                runs += int(has_edge)
        table[mask] = runs == 1
    return table


_REMOVABLE = _build_removable_table()


def _cc_numpy(n: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Connected components using numpy hook and pointer jumping."""
    parent = np.arange(n, dtype=np.int64)
    while u.size:
        pu, pv = parent[u], parent[v]
        diff = pu != pv
        if not diff.any():
            break
        u, v, pu, pv = u[diff], v[diff], pu[diff], pv[diff]
        np.minimum.at(parent, np.maximum(pu, pv), np.minimum(pu, pv))
        while True:
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
    return parent


class _Graph:
    """Compact 4-connected grid graph over active free cells (indices 0..n-1)."""

    def __init__(self, active: np.ndarray) -> None:
        h, w = active.shape
        rr, cc = np.nonzero(active)
        n = rr.size
        idx = np.full((h, w), -1, dtype=np.int32)
        idx[rr, cc] = np.arange(n, dtype=np.int32)
        pad = np.full((h + 2, w + 2), -1, dtype=np.int32)
        pad[1:-1, 1:-1] = idx
        ring = np.stack([pad[1 + dr + rr, 1 + dc + cc] for dr, dc in _RING], axis=1)

        self.h, self.w, self.n = h, w, n
        self.rows, self.cols, self.idx = rr, cc, idx
        self.ring = ring
        self.nbr4 = ring[:, ::2].copy()
        ids = np.arange(n, dtype=np.int32)
        me, ms = ring[:, 2] >= 0, ring[:, 4] >= 0
        self.eu = np.concatenate([ids[me], ids[ms]])
        self.ev = np.concatenate([ring[me, 2], ring[ms, 4]])

    def components(self, edge_mask: Optional[np.ndarray] = None) -> np.ndarray:
        u, v = (self.eu, self.ev) if edge_mask is None else (self.eu[edge_mask], self.ev[edge_mask])
        if _sp_cc is not None:
            g = _coo_matrix((np.ones(u.size, dtype=np.int8), (u, v)), shape=(self.n, self.n))
            return _sp_cc(g, directed=False)[1]
        return _cc_numpy(self.n, u, v)

    def components_same_label(self, lab: np.ndarray) -> np.ndarray:
        return self.components(lab[self.eu] == lab[self.ev])

    def bfs_dist(self, src: int) -> np.ndarray:
        dist = np.full(self.n, -1, dtype=np.int32)
        dist[src] = 0
        frontier = np.array([src], dtype=np.int32)
        d = 0
        while frontier.size:
            d += 1
            cand = self.nbr4[frontier].ravel()
            cand = cand[cand >= 0]
            cand = cand[dist[cand] < 0]
            if not cand.size:
                break
            cand = np.unique(cand)
            dist[cand] = d
            frontier = cand
        return dist

    def fill(self, lab: np.ndarray) -> None:
        """Multi-source BFS spreading labels from assigned cells (>=0) to unassigned (-1)."""
        frontier = np.flatnonzero(lab >= 0)
        while frontier.size:
            cand = self.nbr4[frontier].ravel()
            src = np.repeat(frontier, 4)
            ok = cand >= 0
            cand, src = cand[ok], src[ok]
            ok = lab[cand] < 0
            cand, src = cand[ok], src[ok]
            if not cand.size:
                break
            cand, first = np.unique(cand, return_index=True)
            lab[cand] = lab[src[first]]
            frontier = cand


class _Balancer:
    """Transfers cells between adjacent regions until counts match targets while keeping connectivity."""

    def __init__(
        self,
        G: _Graph,
        lab: np.ndarray,
        E: np.ndarray,
        starts_idx: np.ndarray,
        targets: np.ndarray,
        max_rounds: int,
        on_round=None,
        time_limit: float = 20.0,
    ) -> None:
        self.G, self.lab, self.E = G, lab, E
        self.k = len(starts_idx)
        self.starts = starts_idx
        self.is_start = np.zeros(G.n, dtype=bool)
        self.is_start[starts_idx] = True
        self.targets = targets.astype(np.int64)
        self.counts = np.bincount(lab, minlength=self.k).astype(np.int64)
        self.max_rounds = max_rounds
        self.on_round = on_round
        self.rng = np.random.default_rng(12345)
        self._nbr_list = None
        self.deadline = time.perf_counter() + time_limit

    def _removable_local(self, v: int, src: int) -> bool:
        r8 = self.G.ring[v]
        same = (r8 >= 0) & (self.lab[r8] == src)
        return bool(_REMOVABLE[int(_POW2[same].sum())])

    def _subtree_pick(self, src: int, dst: int, room: int) -> List[int]:
        """Pick the largest BFS subtree of src with size <= room that touches dst."""
        G, lab = self.G, self.lab
        start = int(self.starts[src])
        n = G.n
        parent = np.full(n, -1, dtype=np.int32)
        visited = np.zeros(n, dtype=bool)
        visited[start] = True
        levels = [np.array([start], dtype=np.int32)]
        frontier = levels[0]
        while True:
            cand = G.nbr4[frontier].ravel()
            par = np.repeat(frontier, 4)
            ok = cand >= 0
            cand, par = cand[ok], par[ok]
            ok = (lab[cand] == src) & ~visited[cand]
            cand, par = cand[ok], par[ok]
            if not cand.size:
                break
            cand, first = np.unique(cand, return_index=True)
            parent[cand] = par[first]
            visited[cand] = True
            levels.append(cand)
            frontier = cand
        cells = np.flatnonzero(visited)
        nb = G.nbr4[cells]
        touch = np.zeros(n, dtype=np.int8)
        touch[cells] = ((nb >= 0) & (lab[nb] == dst)).any(axis=1)
        size = np.zeros(n, dtype=np.int64)
        size[cells] = 1
        for lev in reversed(levels[1:]):
            np.add.at(size, parent[lev], size[lev])
            np.maximum.at(touch, parent[lev], touch[lev])
        ok = (touch[cells] == 1) & (size[cells] <= room) & ~self.is_start[cells]
        if not ok.any():
            return []
        cand = cells[ok]
        u = int(cand[np.argmax(size[cand])])
        in_sub = np.zeros(n, dtype=bool)
        in_sub[u] = True
        for lev in levels:
            m = in_sub[parent[lev]] & ~in_sub[lev]
            if m.any():
                in_sub[lev[m]] = True
        return np.flatnonzero(in_sub).tolist()

    def move(self, src: int, dst: int, m: int) -> List[int]:
        """Move up to m cells from src to dst."""
        G, lab = self.G, self.lab
        moved: List[int] = []
        # Phase 1: simple-point boundary cells
        while len(moved) < m:
            cells = np.flatnonzero(lab == src)
            nb = G.nbr4[cells]
            touch = ((nb >= 0) & (lab[nb] == dst)).any(axis=1)
            cand = cells[touch]
            cand = cand[~self.is_start[cand]]
            if cand.size == 0:
                break
            key = self.E[dst][cand] - self.E[src][cand]
            cand = cand[np.argsort(key, kind="stable")].tolist()
            got = 0
            for v in cand:
                if len(moved) >= m:
                    break
                if self._removable_local(v, src):
                    lab[v] = dst
                    moved.append(v)
                    got += 1
            if got == 0:
                break
        # Phase 2: BFS subtree transfer
        picks = 0
        while len(moved) < m and picks < 12:
            if time.perf_counter() > self.deadline:
                break
            sub = self._subtree_pick(src, dst, m - len(moved))
            picks += 1
            if not sub:
                break
            lab[sub] = dst
            moved.extend(sub)
        c = len(moved)
        if c:
            self.counts[src] -= c
            self.counts[dst] += c
        return moved

    def _recombine(self, a: int, b: int, tries: int = 24) -> bool:
        """Merge regions a and b, build a random spanning tree, and cut one edge near target."""
        G, lab = self.G, self.lab
        sa, sb = int(self.starts[a]), int(self.starts[b])
        s = self.counts - self.targets
        if abs(int(s[a] - s[b])) < 2:
            return False
        union = np.flatnonzero((lab == a) | (lab == b))
        total = union.size
        ideal_b = int(self.targets[b]) + (int(s[a]) + int(s[b])) / 2.0
        inside = bytearray(G.n)
        for v in union.tolist():
            inside[v] = 1
        if self._nbr_list is None:
            self._nbr_list = [[u for u in row if u >= 0] for row in G.nbr4.tolist()]
        nbr = self._nbr_list
        best = None
        for _ in range(tries):
            if time.perf_counter() > self.deadline:
                break
            parent = {sa: -1}
            order = []
            frontier = [(sa, -1)]
            done = bytearray(G.n)
            rnd = self.rng.random(total * 4 + 4).tolist()
            i = 0
            while frontier:
                j = int(rnd[i] * len(frontier))
                i += 1
                frontier[j], frontier[-1] = frontier[-1], frontier[j]
                v, par = frontier.pop()
                if done[v]:
                    continue
                done[v] = 1
                parent[v] = par
                order.append(v)
                for u in nbr[v]:
                    if inside[u] and not done[u]:
                        frontier.append((u, v))
            if sb not in parent:
                return False
            size = dict.fromkeys(order, 1)
            for v in reversed(order[1:]):
                size[parent[v]] += size[v]
            u = sb
            while u != sa:
                err = abs(size[u] - ideal_b)
                if best is None or err < best[0]:
                    best = (err, order, parent, u)
                u = parent[u]
            if best is not None and best[0] < 1:
                break
        if best is None:
            return False
        _, order, parent, cut = best
        part_b = {cut}
        for v in order:
            if parent[v] in part_b:
                part_b.add(v)
        nb_size = len(part_b)
        new_sa = total - nb_size - int(self.targets[a])
        new_sb = nb_size - int(self.targets[b])
        if new_sa * new_sa + new_sb * new_sb >= int(s[a]) ** 2 + int(s[b]) ** 2:
            return False
        lab[union] = a
        lab[list(part_b)] = b
        self.counts[a] = total - nb_size
        self.counts[b] = nb_size
        return True

    def _adjacent_pairs(self) -> List[Tuple[int, int]]:
        G, lab, k = self.G, self.lab, self.k
        d = lab[G.eu] != lab[G.ev]
        a = lab[G.eu[d]].astype(np.int64)
        b = lab[G.ev[d]].astype(np.int64)
        key = np.unique(np.minimum(a, b) * k + np.maximum(a, b))
        return [(int(x // k), int(x % k)) for x in key]

    def _chain_step(self, pairs: List[Tuple[int, int]]) -> bool:
        """Transfer 1 cell along a donor -> ... -> receiver path, rolling back on failure."""
        k = self.k
        s = self.counts - self.targets
        adj: List[List[int]] = [[] for _ in range(k)]
        for a, b in pairs:
            adj[a].append(b)
            adj[b].append(a)
        cand = [(int(s[d] - s[r]), d, r) for d in range(k) for r in range(k) if s[d] - s[r] >= 2]
        cand.sort(reverse=True)
        for _, d, r in cand[:16]:
            parent = {d: -1}
            queue = [d]
            for u in queue:
                if u == r:
                    break
                for v in adj[u]:
                    if v not in parent:
                        parent[v] = u
                        queue.append(v)
            if r not in parent:
                continue
            path = [r]
            while path[-1] != d:
                path.append(parent[path[-1]])
            path.reverse()
            log: List[Tuple[int, int, int]] = []
            ok = True
            for j in range(len(path) - 1, 0, -1):
                a, b = path[j - 1], path[j]
                mv = self.move(a, b, 1)
                if not mv:
                    ok = False
                    break
                log.append((mv[0], a, b))
            if ok:
                return True
            for v, a, b in reversed(log):
                self.lab[v] = a
                self.counts[b] -= 1
                self.counts[a] += 1
        return False

    def run(self) -> None:
        for _ in range(self.max_rounds):
            s = self.counts - self.targets
            if not s.any() or time.perf_counter() > self.deadline:
                break
            pairs = self._adjacent_pairs()
            pairs.sort(key=lambda p: -abs(int(s[p[0]] - s[p[1]])))
            progressed = False
            for a, b in pairs:
                s = self.counts - self.targets
                gap = int(s[a] - s[b])
                if abs(gap) < 2:
                    continue
                src, dst = (a, b) if gap > 0 else (b, a)
                progressed |= bool(self.move(src, dst, abs(gap) // 2))
            if not progressed:
                progressed = self._chain_step(pairs)
            if not progressed:
                for a, b in pairs:
                    progressed |= self._recombine(a, b)
            if not progressed:
                break
            if self.on_round:
                self.on_round(self.lab)


class DARP:
    def __init__(self, config: Optional[DARPConfig] = None, **kwargs: Any) -> None:
        if config is None:
            valid = set(DARPConfig.__dataclass_fields__.keys())
            config = DARPConfig(**{k: v for k, v in kwargs.items() if k in valid})
        self.config = config
        self.history: Dict[str, List[float]] = {"max_diff": [], "disconnected_cells": [], "lr": []}
        self.info: Dict[str, Any] = {}
        self.stages: List[Dict[str, Any]] = []
        self.frames: List[Dict[str, Any]] = []
        self._stride, self._tick = 1, 0

    @staticmethod
    def _compute_targets(n_free: int, k: int, weights: Optional[Sequence[float]] = None) -> np.ndarray:
        if weights is None:
            w = np.full(k, 1.0 / k, dtype=np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64)
            w = w / np.sum(w)
        targets = np.floor(w * n_free).astype(np.int64)
        rem = n_free - int(np.sum(targets))
        if rem > 0:
            frac = (w * n_free) - targets
            for idx in np.argsort(-frac, kind="stable")[:rem]:
                targets[idx] += 1
        return targets

    def _to2d(self, G: _Graph, lab: np.ndarray) -> np.ndarray:
        out = np.full((G.h, G.w), -1, dtype=np.int16)
        out[G.rows, G.cols] = lab
        return out

    def _stage(self, G: _Graph, lab: np.ndarray, title: str, targets: np.ndarray, starts_idx: np.ndarray) -> None:
        counts = np.bincount(lab, minlength=len(targets))
        comp = G.components_same_label(lab)
        disc = int(np.sum(comp != comp[starts_idx][lab]))
        self.stages.append({
            "title": title,
            "labels": self._to2d(G, lab),
            "counts": counts,
            "max_diff": int(np.max(np.abs(counts - targets))),
            "disconnected": disc,
        })

    def _frame(self, G: _Graph, lab: np.ndarray, phase: str, it: int, force: bool = False) -> None:
        cfg = self.config
        if cfg.record_every <= 0:
            return
        self._tick += 1
        if not force and self._tick % cfg.record_every:
            return
        self.frames.append({"phase": phase, "it": it, "labels": self._to2d(G, lab).astype(np.int8)})
        if len(self.frames) > cfg.max_frames:
            self.frames = self.frames[::2]
            self._stride *= 2

    def partition(
        self,
        grid: np.ndarray,
        robot_starts: Sequence[Coord],
        weights: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        cfg = self.config
        t_start = time.perf_counter()
        grid_arr = np.asarray(grid)
        h, w = grid_arr.shape
        obs = cfg.obstacle_value
        free = grid_arr != obs
        k = len(robot_starts)
        starts = [(int(r), int(c)) for r, c in robot_starts]
        for i, (sr, sc) in enumerate(starts):
            if not (0 <= sr < h and 0 <= sc < w) or not free[sr, sc]:
                raise ValueError(f"Invalid start {(sr, sc)} for robot {i}.")
        if len(set(starts)) != k:
            raise ValueError("Robot starts must be distinct.")
        n_free = int(free.sum())
        if n_free < k:
            raise ValueError("Free cells must be >= number of robots.")
        w_arr = np.ones(k) if weights is None else np.asarray(weights, dtype=np.float64)
        if w_arr.shape != (k,):
            raise ValueError("weights must have length k.")

        self.history = {"max_diff": [], "disconnected_cells": [], "lr": []}
        self.stages, self.frames, self._stride, self._tick = [], [], 1, 0

        # 1. Build graph, drop unreachable free cells, compute per-component targets
        G = _Graph(free)
        s_full = np.array([G.idx[r, c] for r, c in starts], dtype=np.int64)
        comp_all = G.components()
        rob_comp = comp_all[s_full]
        reach = np.isin(comp_all, rob_comp)
        dropped = int(G.n - reach.sum())
        if dropped:
            if cfg.unreachable == "raise":
                raise ValueError(f"{dropped} free cells are unreachable from every robot.")
            warnings.warn(f"DARP: {dropped} free cells are unreachable from every robot and are dropped (-1).")
            active = free.copy()
            active[G.rows[~reach], G.cols[~reach]] = False
            G = _Graph(active)
            comp_all = G.components()
        starts_idx = np.array([G.idx[r, c] for r, c in starts], dtype=np.int64)
        rob_comp = comp_all[starts_idx]
        n = G.n

        targets = np.zeros(k, dtype=np.int64)
        for c in np.unique(rob_comp):
            members = np.flatnonzero(rob_comp == c)
            targets[members] = self._compute_targets(int(np.sum(comp_all == c)), len(members), w_arr[members])

        # 2. Distance matrix (in steps)
        E = np.empty((k, n), dtype=np.float32)
        for i in range(k):
            if cfg.metric == "geodesic":
                d = G.bfs_dist(int(starts_idx[i])).astype(np.float32)
            else:
                sr, sc = starts[i]
                d = np.hypot(G.rows - sr, G.cols - sc).astype(np.float32)
                d[comp_all != rob_comp[i]] = -1.0
            E[i] = np.where(d >= 0, d, 1e6)
        if cfg.weighting != "additive":
            rng = np.random.default_rng(cfg.seed)
            E += rng.uniform(0.0, 1e-3, size=E.shape).astype(np.float32)

        # 3. DARP loop
        additive = cfg.weighting == "additive"
        buf = np.empty((k, n), dtype=np.float32)
        if additive:
            a_w = np.arange(k, dtype=np.float64) * 1e-4
            C = E.astype(np.float64) + a_w[:, None]
            best = {"md": np.inf, "lab": None}
            stall = 0
        else:
            scale = np.maximum(np.where(E < 1e5, E, 0).max(axis=1), 1.0).astype(np.float32)
            En = np.where(E < 1e5, E / scale[:, None], 1e3).astype(np.float32)
            M = np.ones(k, dtype=np.float32)
            P = np.ones((k, n), dtype=np.float32)
            lr = cfg.lr
        mean = max(n / k, 1.0)
        tol = max(2.0, cfg.balance_rel_tol * mean)
        lab = np.zeros(n, dtype=np.int32)
        max_diff = np.inf
        disc = 0
        it_done = 0
        for it in range(cfg.max_iter):
            if additive:
                lab = C.argmin(axis=0).astype(np.int32)
            else:
                np.multiply(En, M[:, None], out=buf)
                buf *= P
                lab = buf.argmin(axis=0).astype(np.int32)
            lab[starts_idx] = np.arange(k, dtype=np.int32)
            counts = np.bincount(lab, minlength=k).astype(np.float64)
            diff = counts - targets
            max_diff = float(np.max(np.abs(diff)))

            if it == 0:
                self._stage(G, lab, "Initial assignment", targets, starts_idx)
            check = additive or (it % max(1, cfg.conn_check_every) == 0) or max_diff <= tol
            if check:
                comp = G.components_same_label(lab)
                orphan = comp != comp[starts_idx][lab]
                disc = int(orphan.sum())
                if disc and not additive:
                    nodes = np.flatnonzero(orphan)
                    P[lab[nodes], nodes] *= 1.0 + cfg.connectivity_weight

            self.history["max_diff"].append(max_diff)
            self.history["disconnected_cells"].append(float(disc))
            self.history["lr"].append(float(0.0 if additive else lr))
            if cfg.record_every > 0 and it % cfg.record_every == 0:
                self._frame(G, lab, "DARP iterations", it)
            it_done = it + 1
            if additive:
                if max_diff < 0.99 * best["md"]:
                    stall = 0
                else:
                    stall += 1
                if max_diff < best["md"]:
                    best = {"md": max_diff, "lab": lab.copy()}

            if disc == 0 and max_diff <= tol:
                break
            if additive and stall >= cfg.stall_iters:
                break
            if additive:
                # Gauss-Seidel pass: pick additive bias a_i so robot i gets target_i cells
                order = np.argsort(-np.abs(diff), kind="stable")
                suf = np.empty((k + 1, n), dtype=np.float64)
                suf[k] = np.inf
                for j in range(k - 1, -1, -1):
                    np.minimum(suf[j + 1], C[order[j]], out=suf[j])
                pre = np.full(n, np.inf)
                for j, i in enumerate(order):
                    m_oth = np.minimum(pre, suf[j + 1])
                    t = m_oth - E[i]
                    kth = n - int(targets[i]) - 1
                    srt = np.partition(t, [kth, kth + 1])
                    lo, hi = srt[kth], srt[kth + 1]
                    if hi > lo:
                        a_w[i] = 0.5 * (lo + hi)
                    else:
                        c_gt = int(np.count_nonzero(t > hi))
                        c_ge = int(np.count_nonzero(t >= hi))
                        tg = int(targets[i])
                        a_w[i] = hi + 1e-6 if abs(c_gt - tg) <= abs(c_ge - tg) else hi - 1e-6
                    np.add(E[i], a_w[i], out=C[i])
                    np.minimum(pre, C[i], out=pre)
            else:
                M *= np.maximum(1.0 + lr * (diff / mean), 0.1).astype(np.float32)
                M /= M.mean()
                lr *= cfg.lr_decay

        if additive and best["lab"] is not None and best["md"] < max_diff:
            lab = best["lab"]
        self._stage(G, lab, f"DARP loop ({it_done} it.)", targets, starts_idx)
        counts_darp = np.bincount(lab, minlength=k)
        t_darp = time.perf_counter()

        # 4. Connectivity repair
        comp = G.components_same_label(lab)
        keep = comp == comp[starts_idx][lab]
        lab2 = np.where(keep, lab, -1).astype(np.int32)
        G.fill(lab2)
        lab = lab2
        self._stage(G, lab, "Connectivity repair", targets, starts_idx)
        self._frame(G, lab, "Connectivity repair", it_done, force=True)
        lab_repaired = lab.copy()
        t_rep = time.perf_counter()

        # 5. Load balancing
        bal = _Balancer(
            G, lab, E, starts_idx, targets, cfg.balance_passes,
            on_round=lambda l: self._frame(G, l, "Load balancing", it_done),
            time_limit=cfg.balance_time_limit,
        )
        bal.run()
        comp = G.components_same_label(lab)
        connected = int(np.unique(comp).size) == k
        if not connected:
            lab = lab_repaired
            connected = True
        self._stage(G, lab, "Balanced (final)", targets, starts_idx)
        self._frame(G, lab, "Balanced (final)", it_done, force=True)
        t_end = time.perf_counter()

        # Always mark obstacles and dropped cells as -1 to match pipeline / verify_partition
        out = np.full((h, w), -1, dtype=np.int32)
        out[G.rows, G.cols] = lab
        final_counts = np.bincount(lab, minlength=k)
        self.info = {
            "n_free": n_free,
            "n_active": n,
            "dropped_cells": dropped,
            "k": k,
            "targets": targets.copy(),
            "counts_darp": counts_darp,
            "counts_final": final_counts,
            "iterations": it_done,
            "connected": bool(connected),
            "starts_owned": True,
            "max_diff_final": int(np.max(np.abs(final_counts - targets))),
            "spread_final": int(final_counts.max() - final_counts.min()),
            "tol_cells": float(tol),
            "starts": starts,
            "time_total": t_end - t_start,
            "time_darp": t_darp - t_start,
            "time_repair": t_rep - t_darp,
            "time_balance": t_end - t_rep,
        }
        return out


def darp_partition(grid: np.ndarray, robot_starts: Sequence[Coord], **kwargs: Any) -> np.ndarray:
    """Entry point compatible with both 0/1 (MovingAI/pipeline) and 0/-1 grids."""
    kw = dict(kwargs)
    weights = kw.pop("weights", None)
    if "obstacle_value" not in kw:
        arr = np.asarray(grid)
        if np.any(arr == 1) and not np.any(arr == -1):
            kw["obstacle_value"] = 1
    return DARP(**kw).partition(grid, robot_starts, weights=weights)


solve_darp = darp_partition
run_darp = darp_partition


def largest_free_component(grid: np.ndarray, obstacle_value: int = -1) -> np.ndarray:
    """Boolean mask of the largest 4-connected free component."""
    free = np.asarray(grid) != obstacle_value
    G = _Graph(free)
    if G.n == 0:
        return free
    comp = G.components()
    best = np.bincount(comp).argmax()
    out = np.zeros_like(free)
    out[G.rows[comp == best], G.cols[comp == best]] = True
    return out
