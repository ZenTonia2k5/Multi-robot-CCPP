"""
Visualization and simulation animation utilities for Multi-Robot CCPP.

Provides:
- Partition plotting (showing obstacles, robot regions, and start positions)
- Multi-robot coverage path plotting (trajectories, starts, turns)
- Step-by-step coverage animation exported as GIF for report & video demos

Owned by Member 3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from src.evaluation.metrics import Cell, Path as RobotPath


def _robot_palette(k: int) -> list[tuple[float, float, float, float]]:
    """Return `k` visually distinct RGBA colors."""
    cmap = plt.get_cmap("tab10" if k <= 10 else "tab20")
    return [cmap(i % cmap.N) for i in range(k)]


def _render_partition_background(
    ax: plt.Axes,
    grid: np.ndarray,
    assignment: np.ndarray,
    k: int,
    alpha: float = 0.45,
) -> None:
    """Render obstacles in dark charcoal and assigned regions in translucent robot colors."""
    h, w = grid.shape
    rgba = np.ones((h, w, 4), dtype=np.float64)
    palette = _robot_palette(k)

    for i in range(k):
        mask = assignment == i
        if np.any(mask):
            r, g, b, _ = palette[i]
            rgba[mask] = (r, g, b, alpha)

    obs_mask = grid != 0
    rgba[obs_mask] = (0.15, 0.17, 0.22, 1.0)

    ax.imshow(rgba, origin="upper", interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, w, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, h, 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linewidth=0.35, alpha=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)


def plot_partition(
    grid: np.ndarray,
    assignment: np.ndarray,
    robot_starts: list[Cell],
    title: str = "Area Partition",
    output_path: str | Path | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Plot a 2D grid partition with robot start positions."""
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    else:
        fig = ax.figure

    k = len(robot_starts)
    _render_partition_background(ax, grid, assignment, k, alpha=0.55)
    palette = _robot_palette(k)

    for i, (sr, sc) in enumerate(robot_starts):
        ax.scatter(
            sc,
            sr,
            marker="*",
            s=180,
            color=palette[i],
            edgecolors="black",
            linewidths=0.9,
            zorder=5,
            label=f"R{i} ({int(np.count_nonzero(assignment == i))})",
        )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    if k <= 10:
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=150)

    if own_fig and output_path is not None:
        plt.close(fig)
    return fig


def plot_coverage_paths(
    grid: np.ndarray,
    paths: Sequence[RobotPath],
    robot_starts: list[Cell],
    assignment: np.ndarray | None = None,
    title: str = "Multi-Robot Coverage Paths",
    output_path: str | Path | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Overlay each robot's coverage trajectory on the grid and optional partition."""
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6.5, 6.5), dpi=150)
    else:
        fig = ax.figure

    k = len(robot_starts)
    if assignment is not None:
        _render_partition_background(ax, grid, assignment, k, alpha=0.35)
    else:
        h, w = grid.shape
        bg = np.where(grid != 0, 0.18, 0.98)
        ax.imshow(bg, cmap="gray", vmin=0.0, vmax=1.0, origin="upper", interpolation="nearest")
        ax.set_xticks(np.arange(-0.5, w, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, h, 1), minor=True)
        ax.grid(which="minor", color="#cbd5e1", linewidth=0.35, alpha=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)

    palette = _robot_palette(k)
    for i, path in enumerate(paths):
        if path:
            rows = [p[0] for p in path]
            cols = [p[1] for p in path]
            ax.plot(
                cols,
                rows,
                color=palette[i],
                linewidth=1.7,
                alpha=0.92,
                zorder=4,
                label=f"R{i} (L={max(0, len(path) - 1)})",
            )
        sr, sc = robot_starts[i]
        ax.scatter(
            sc,
            sr,
            marker="*",
            s=170,
            color=palette[i],
            edgecolors="black",
            linewidths=0.8,
            zorder=6,
        )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    if k <= 10:
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=150)

    if own_fig and output_path is not None:
        plt.close(fig)
    return fig


def animate_coverage(
    grid: np.ndarray,
    paths: Sequence[RobotPath],
    robot_starts: list[Cell],
    output_gif: str | Path,
    title: str = "Multi-Robot CCPP Simulation",
    fps: int = 8,
    max_frames: int = 120,
) -> Path:
    """
    Create an animated GIF showing all `k` robots covering the grid simultaneously.

    Subsamples timesteps uniformly if makespan exceeds `max_frames` to keep rendering fast.
    """
    out = Path(output_gif)
    out.parent.mkdir(parents=True, exist_ok=True)

    k = len(robot_starts)
    h, w = grid.shape
    makespan = max((len(p) for p in paths), default=1)
    palette = _robot_palette(k)

    step_indices = np.linspace(0, max(0, makespan - 1), num=min(makespan, max_frames), dtype=int)
    step_indices = np.unique(step_indices)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)

    def _draw_frame(t_idx: int) -> None:
        ax.clear()
        rgba = np.ones((h, w, 4), dtype=np.float64)
        rgba[grid != 0] = (0.15, 0.17, 0.22, 1.0)

        for i, p in enumerate(paths):
            if not p:
                continue
            upto = min(t_idx + 1, len(p))
            r_col = mcolors.to_rgba(palette[i], alpha=0.45)
            for cr, cc in p[:upto]:
                if grid[cr, cc] == 0:
                    rgba[cr, cc] = r_col

        ax.imshow(rgba, origin="upper", interpolation="nearest")
        for i, p in enumerate(paths):
            if not p:
                cr, cc = robot_starts[i]
            else:
                pos = p[min(t_idx, len(p) - 1)]
                cr, cc = pos
                upto = min(t_idx + 1, len(p))
                ax.plot(
                    [pt[1] for pt in p[:upto]],
                    [pt[0] for pt in p[:upto]],
                    color=palette[i],
                    linewidth=1.5,
                    alpha=0.9,
                )
            ax.scatter(
                cc,
                cr,
                marker="o",
                s=110,
                color=palette[i],
                edgecolors="black",
                linewidths=0.9,
                zorder=5,
            )
        ax.set_title(f"{title} (t = {t_idx}/{max(0, makespan - 1)})", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    anim = FuncAnimation(fig, _draw_frame, frames=step_indices, interval=1000 // max(1, fps))
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out
