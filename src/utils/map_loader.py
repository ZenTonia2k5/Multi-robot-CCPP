"""
MovingAI .map parser, grid downsampler, connectivity helpers, and seeded start sampler.

Owned by Member 3.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Iterable

import numpy as np

FREE_CHARS = {".", "G", "S"}
OBSTACLE_CHARS = {"@", "O", "T", "W"}
NEIGHBORS_4: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def load_movingai_map(path: str | Path) -> np.ndarray:
    """Parse a MovingAI `.map` file into a 2D uint8 grid (0=free, 1=obstacle)."""
    map_path = Path(path)
    lines = map_path.read_text(encoding="utf-8").splitlines()

    height: int | None = None
    width: int | None = None
    map_start_idx: int | None = None

    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower.startswith("height "):
            height = int(line.split()[1])
        elif lower.startswith("width "):
            width = int(line.split()[1])
        elif lower == "map":
            map_start_idx = idx + 1
            break

    if map_start_idx is None:
        raise ValueError(f"Missing 'map' header in MovingAI map file: {map_path}")

    grid_lines = [ln.rstrip("\r\n") for ln in lines[map_start_idx:] if ln.strip()]
    if height is None:
        height = len(grid_lines)
    if width is None:
        width = len(grid_lines[0]) if grid_lines else 0

    if len(grid_lines) != height:
        raise ValueError(
            f"Expected {height} map rows in {map_path}, found {len(grid_lines)}"
        )

    grid = np.zeros((height, width), dtype=np.uint8)
    for r, row_str in enumerate(grid_lines):
        if len(row_str) != width:
            raise ValueError(
                f"Row {r} in {map_path} has width {len(row_str)}, expected {width}"
            )
        for c, ch in enumerate(row_str):
            if ch in FREE_CHARS:
                grid[r, c] = 0
            elif ch in OBSTACLE_CHARS:
                grid[r, c] = 1
            else:
                raise ValueError(f"Unsupported map character {ch!r} at ({r}, {c})")
    return grid


def save_movingai_map(grid: np.ndarray, path: str | Path) -> None:
    """Write a 2D occupancy grid (0=free, non-zero=obstacle) in MovingAI `.map` format."""
    arr = np.asarray(grid)
    if arr.ndim != 2:
        raise ValueError("grid must be 2D")
    height, width = arr.shape
    rows = [
        "type octile",
        f"height {height}",
        f"width {width}",
        "map",
    ]
    for r in range(height):
        rows.append("".join("@" if arr[r, c] != 0 else "." for c in range(width)))
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def downsample_grid(
    grid: np.ndarray,
    target_shape: tuple[int, int] | None = None,
    factor: int | None = None,
    obstacle_threshold: float = 0.25,
) -> np.ndarray:
    """
    Downsample a 2D occupancy grid using block occupancy pooling.

    A downsampled cell becomes an obstacle (1) if the fraction of obstacle cells
    in its corresponding source block is >= `obstacle_threshold`.
    """
    arr = (np.asarray(grid) != 0).astype(np.float64)
    if arr.ndim != 2:
        raise ValueError("grid must be 2D")
    src_h, src_w = arr.shape

    if (target_shape is None) == (factor is None):
        raise ValueError("Specify exactly one of target_shape or factor")

    if factor is not None:
        if factor < 1:
            raise ValueError("factor must be >= 1")
        dst_h = max(1, src_h // factor)
        dst_w = max(1, src_w // factor)
    else:
        assert target_shape is not None
        dst_h, dst_w = target_shape
        if dst_h < 1 or dst_w < 1:
            raise ValueError("target_shape dimensions must be >= 1")

    row_edges = np.linspace(0, src_h, dst_h + 1, dtype=int)
    col_edges = np.linspace(0, src_w, dst_w + 1, dtype=int)

    out = np.zeros((dst_h, dst_w), dtype=np.uint8)
    for r in range(dst_h):
        r0, r1 = int(row_edges[r]), max(int(row_edges[r]) + 1, int(row_edges[r + 1]))
        for c in range(dst_w):
            c0, c1 = int(col_edges[c]), max(int(col_edges[c]) + 1, int(col_edges[c + 1]))
            block = arr[r0:min(r1, src_h), c0:min(c1, src_w)]
            if float(np.mean(block)) >= obstacle_threshold:
                out[r, c] = 1
    return out


def connected_components_4(grid: np.ndarray) -> list[list[tuple[int, int]]]:
    """Return all 4-connected components of free cells (`grid == 0`)."""
    arr = np.asarray(grid)
    h, w = arr.shape
    visited = np.zeros((h, w), dtype=bool)
    components: list[list[tuple[int, int]]] = []

    for r in range(h):
        for c in range(w):
            if arr[r, c] != 0 or visited[r, c]:
                continue
            comp: list[tuple[int, int]] = []
            queue: deque[tuple[int, int]] = deque([(r, c)])
            visited[r, c] = True
            while queue:
                cr, cc = queue.popleft()
                comp.append((cr, cc))
                for dr, dc in NEIGHBORS_4:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and arr[nr, nc] == 0:
                        visited[nr, nc] = True
                        queue.append((nr, nc))
            components.append(comp)
    components.sort(key=len, reverse=True)
    return components


def seal_unreachable_pockets(grid: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected free component; mark smaller pockets as obstacles."""
    arr = (np.asarray(grid) != 0).astype(np.uint8)
    comps = connected_components_4(arr)
    if len(comps) <= 1:
        return arr
    cleaned = np.ones_like(arr, dtype=np.uint8)
    for r, c in comps[0]:
        cleaned[r, c] = 0
    return cleaned


def sample_robot_starts(
    grid: np.ndarray,
    k: int,
    seed: int = 42,
    min_manhattan_separation: int = 1,
) -> list[tuple[int, int]]:
    """
    Sample `k` distinct robot start cells from the largest free connected component.

    Uses a deterministic RNG so experiments are reproducible.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    comps = connected_components_4(grid)
    if not comps:
        raise ValueError("Grid has no free cells")
    free_cells = comps[0]
    if len(free_cells) < k:
        raise ValueError(
            f"Largest connected component has {len(free_cells)} cells, fewer than k={k}"
        )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(free_cells))
    chosen: list[tuple[int, int]] = []

    for idx in indices:
        cand = free_cells[int(idx)]
        if all(
            abs(cand[0] - r) + abs(cand[1] - c) >= min_manhattan_separation
            for r, c in chosen
        ):
            chosen.append(cand)
            if len(chosen) == k:
                return chosen

    # Fallback without separation constraint if grid is tight
    chosen_set = set(chosen)
    for idx in indices:
        cand = free_cells[int(idx)]
        if cand not in chosen_set:
            chosen.append(cand)
            chosen_set.add(cand)
            if len(chosen) == k:
                break
    return chosen


def load_benchmark_maps(
    benchmarks_dir: str | Path,
    map_names: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    """Load all `.map` files (or a filtered list of stems/filenames) from `benchmarks_dir`."""
    root = Path(benchmarks_dir)
    if not root.exists():
        raise FileNotFoundError(f"Benchmarks directory not found: {root}")

    wanted = set(map_names) if map_names is not None else None
    loaded: dict[str, np.ndarray] = {}
    for map_file in sorted(root.glob("*.map")):
        if wanted is not None and map_file.stem not in wanted and map_file.name not in wanted:
            continue
        loaded[map_file.stem] = load_movingai_map(map_file)
    return loaded
