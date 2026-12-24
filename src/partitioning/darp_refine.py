"""
DARP refinement extensions: LS, ALNS, GA and heterogeneous robot speeds.
(Owned by Member 1)
"""
from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.partitioning.darp import DARP

METHODS = ("darp", "ls", "alns", "ga")


@dataclass(frozen=True)
class Robot:
    speed: float = 1.0  # cells / second


class Instance:
    def __init__(self, grid, starts, robots=None, obstacle=-1, alpha=0.25, tol=0.05, cost_fn=None):
        free = np.asarray(grid) != obstacle
        self.h, self.w = free.shape
        self.starts = [int(r) * self.w + int(c) for r, c in starts]
        self.k = len(self.starts)
        self.robots = list(robots) if robots else [Robot()] * self.k
        assert len(self.robots) == self.k, "need one Robot per start position"
        ids = {int(i) for i in np.flatnonzero(free)}
        self.nbr = {
            v: [
                u for u, ok in (
                    (v - self.w, v >= self.w),
                    (v + self.w, v + self.w < self.h * self.w),
                    (v - 1, v % self.w > 0),
                    (v + 1, v % self.w < self.w - 1),
                ) if ok and u in ids
            ]
            for v in ids
        }
        self.free = set().union(*[set(self.bfs(s)) for s in self.starts])
        speed = sum(r.speed for r in self.robots)
        self.target = [len(self.free) * r.speed / speed for r in self.robots]
        self.alpha, self.tol, self.cost_fn = alpha, tol, cost_fn
        self.cache = {}

    def bfs(self, src, allowed=None):
        dist = {src: 0}
        q = deque([src])
        while q:
            v = q.popleft()
            for u in self.nbr[v]:
                if u not in dist and (allowed is None or u in allowed):
                    dist[u] = dist[v] + 1
                    q.append(u)
        return dist

    def border(self, region):
        return sum(any(u not in region for u in self.nbr[v]) for v in region)

    def cost(self, i, region):
        key = (i, frozenset(region))
        if key not in self.cache:
            if self.cost_fn:
                c = self.cost_fn({divmod(v, self.w) for v in region}, divmod(self.starts[i], self.w), self.robots[i])
            else:
                c = (len(region) + self.alpha * self.border(region)) / self.robots[i].speed
            if len(self.cache) > 4000:
                self.cache.clear()
            self.cache[key] = c
        return self.cache[key]

    def times(self, regions):
        return [self.cost(i, r) for i, r in enumerate(regions)]

    def excess(self, regions):
        """Total cells exceeding the allowed balance tolerance around speed-weighted targets."""
        return sum(max(0, abs(len(r) - t) - max(1, self.tol * t)) for r, t in zip(regions, self.target))

    def metrics(self, regions):
        t = self.times(regions)
        return {
            "max_cost": max(t),
            "costs": t,
            "cells": [len(r) for r in regions],
            "max_dev_pct": 100 * max(abs(len(r) - g) / g for r, g in zip(regions, self.target)),
            "cost_cv": float(np.std(t) / np.mean(t)),
            "border_cells": sum(self.border(r) for r in regions),
            "connected": all(len(self.bfs(s, r)) == len(r) for s, r in zip(self.starts, regions)),
        }


def darp_regions(ins, weights=None, seed=0):
    grid = np.full((ins.h, ins.w), -1)
    grid.flat[list(ins.free)] = 0
    lab = DARP(seed=seed, balance_time_limit=5.0).partition(
        grid, [divmod(s, ins.w) for s in ins.starts], weights=weights or [r.speed for r in ins.robots]
    )
    return [set(np.flatnonzero(lab.ravel() == i).tolist()) for i in range(ins.k)]


# Neighborhood operators

def patch(ins, rng, source, target, size, banned):
    """Connected BFS patch inside `source` touching `target`."""
    seeds = [v for v in source if v not in target and v != banned and any(u in target for u in ins.nbr[v])]
    if not seeds:
        return set()
    out = {rng.choice(sorted(seeds))}
    q = deque(out)
    while q and len(out) < size:
        for u in ins.nbr[q.popleft()]:
            if u in source and u not in target and u != banned and u not in out and len(out) < size:
                out.add(u)
                q.append(u)
    return out


def cut(ins, region, cells, start):
    """Remove `cells`; return (component still connected to start, detached cells)."""
    keep = set(ins.bfs(start, region - cells))
    return keep, region - keep


def heavy_light(ins, rng, regions):
    """Pick an adjacent (heavy, light) region pair weighted by squared cost gap."""
    t = ins.times(regions)
    pairs, weight = [], []
    for i in range(ins.k):
        border = {u for v in regions[i] for u in ins.nbr[v]}
        for j in range(ins.k):
            if i != j and t[i] > t[j] and border & regions[j]:
                pairs.append((i, j))
                weight.append((t[i] - t[j]) ** 2 + 1e-9)
    return (rng.choices(pairs, weight)[0], t) if pairs else (None, t)


def op_transfer(ins, rng, regions, size):
    pair, _ = heavy_light(ins, rng, regions)
    if not pair:
        return None
    a, b = pair
    p = patch(ins, rng, regions[a], regions[b], size, ins.starts[a])
    if not p:
        return None
    keep, moved = cut(ins, regions[a], p, ins.starts[a])
    if len(moved) > 3 * size:
        return None
    new = list(regions)
    new[a], new[b] = keep, regions[b] | moved
    return new


def op_regrow(ins, rng, regions, size):
    """ALNS destroy+repair: merge two adjacent regions and regrow them proportionally."""
    pair, t = heavy_light(ins, rng, regions)
    if not pair:
        return None
    a, b = pair
    union = regions[a] | regions[b]
    share = t[b] and len(regions[b]) / t[b]
    speed_a = len(regions[a]) / t[a]
    target = {a: len(union) * speed_a / (speed_a + share), b: len(union) * share / (speed_a + share)}
    new_sets = {a: {ins.starts[a]}, b: {ins.starts[b]}}
    front = {i: [u for u in ins.nbr[ins.starts[i]] if u in union] for i in (a, b)}
    taken = {ins.starts[a], ins.starts[b]}
    greedy = rng.random() < 0.5
    while front[a] or front[b]:
        i = min((x for x in (a, b) if front[x]), key=lambda x: len(new_sets[x]) / target[x])
        v = front[i].pop(0 if greedy else rng.randrange(len(front[i])))
        if v in taken:
            continue
        taken.add(v)
        new_sets[i].add(v)
        front[i] += [u for u in ins.nbr[v] if u in union and u not in taken]
    if taken != union:
        return None
    new = list(regions)
    new[a], new[b] = new_sets[a], new_sets[b]
    return new


# Search algorithms

def _score(ins, regions):
    t = ins.times(regions)
    return max(t) + 0.05 * sum(t) / len(t) + ins.excess(regions)


def neighbourhood_search(ins, regions, ops, budget, seed, anneal, adaptive=True, max_size=16):
    rng = random.Random(seed)
    cur = best = regions
    cur_s = best_s = _score(ins, regions)
    weight = [1.0] * len(ops)
    history, used, tries = [max(ins.times(regions))], 0, 0
    t0, t1 = 0.02 * cur_s, 0.001 * cur_s
    while used < budget and tries < 4 * budget:
        tries += 1
        j = rng.choices(range(len(ops)), weight)[0]
        new = ops[j](ins, rng, cur, rng.randint(1, max_size))
        reward = 0.1
        if new is not None:
            used += 1
            s = _score(ins, new)
            temp = t0 * (t1 / t0) ** (used / budget)
            if s < cur_s or (anneal and rng.random() < math.exp(-(s - cur_s) / temp)):
                reward = 1.0 if s < cur_s else 0.4
                cur, cur_s = new, s
                if s < best_s:
                    best, best_s, reward = new, s, 3.0
            history.append(max(ins.times(best)))
        if adaptive:
            weight[j] = max(0.05, 0.9 * weight[j] + 0.1 * reward)
    return best, history


def genetic(ins, budget, seed, pop_size=12):
    """GA optimizing log workload weights decoded by DARP."""
    rng = random.Random(seed)
    base = [math.log(r.speed) for r in ins.robots]
    used, memo, history = 0, {}, []

    def decode(g):
        nonlocal used
        key = tuple(round(x, 2) for x in g)
        if key not in memo:
            regions = darp_regions(ins, [math.exp(x) for x in key], seed)
            memo[key] = (_score(ins, regions), regions)
            used += 1
            history.append(max(ins.times(min(memo.values(), key=lambda m: m[0])[1])))
        return memo[key]

    pop = [base] + [[b + rng.gauss(0, 0.2) for b in base] for _ in range(pop_size - 1)]
    for _ in range(budget):
        pop.sort(key=lambda g: decode(g)[0])
        if used >= budget:
            break
        nxt = pop[:2]
        while len(nxt) < pop_size:
            p1, p2 = (min(rng.sample(pop, 3), key=lambda g: decode(g)[0]) for _ in range(2))
            child = [x + rng.uniform(-0.25, 1.25) * (y - x) for x, y in zip(p1, p2)]
            nxt.append([x + rng.gauss(0, 0.1) if rng.random() < 0.5 else x for x in child])
        pop = nxt
    return min(memo.values(), key=lambda m: m[0])[1], history


def refine(grid, starts, method="alns", robots=None, budget=600, seed=0, **opt):
    """Refine a DARP partition. Extra options: cost_fn, alpha, tol, anneal, adaptive, max_size."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    t0 = time.perf_counter()
    ins = Instance(grid, starts, robots, **{k: opt.pop(k) for k in ("cost_fn", "alpha", "tol") if k in opt})
    regions, hist = darp_regions(ins, seed=seed), []
    if method == "ls":
        regions, hist = neighbourhood_search(
            ins, regions, [op_transfer], budget, seed, opt.get("anneal", False), max_size=opt.get("max_size", 8)
        )
    elif method == "alns":
        regions, hist = neighbourhood_search(
            ins, regions, [op_transfer, op_regrow], budget, seed,
            opt.get("anneal", True), opt.get("adaptive", True), opt.get("max_size", 24),
        )
    elif method == "ga":
        regions, hist = genetic(ins, max(12, budget // 10), seed)
    m = ins.metrics(regions)
    m["runtime"] = time.perf_counter() - t0
    labels = np.full((ins.h, ins.w), -1, dtype=np.int32)
    for i, r in enumerate(regions):
        labels.flat[list(r)] = i
    return {"labels": labels, "metrics": m, "history": hist}
