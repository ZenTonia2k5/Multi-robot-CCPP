"""
DARP visualizer: saves dashboard PNG, pipeline stages PNG, and evolution GIF.
(Owned by Member 1)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partitioning.darp import DARP, largest_free_component

Coord = Tuple[int, int]

# Theme & colors
PALETTE = [
    "#3B82F6", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#06B6D4",
    "#EC4899", "#84CC16", "#F97316", "#14B8A6", "#6366F1", "#A16207",
]

THEMES: Dict[str, Dict[str, str]] = {
    "light": dict(
        bg="#F6F7FB", panel="#FFFFFF", text="#111827", muted="#6B7280",
        obstacle="#2B3040", border="#FFFFFF", grid="#E5E7EB", accent="#E11D48",
        good="#059669", bad="#DC2626", card="#FFFFFF", cardedge="#E5E7EB",
    ),
    "dark": dict(
        bg="#0F131A", panel="#171C26", text="#E5E7EB", muted="#9CA3AF",
        obstacle="#05070B", border="#0F131A", grid="#2A3140", accent="#FB7185",
        good="#34D399", bad="#F87171", card="#171C26", cardedge="#2A3140",
    ),
}


def robot_colors(k: int) -> List[str]:
    if k <= len(PALETTE):
        return PALETTE[:k]
    cmap = plt.get_cmap("hsv")
    return [matplotlib.colors.to_hex(cmap(i / k)) for i in range(k)]


def _rgb(hex_color: str, lighten: float = 0.0) -> np.ndarray:
    c = np.array(matplotlib.colors.to_rgb(hex_color))
    return c * (1 - lighten) + lighten


def labels_to_rgb(lab: np.ndarray, colors: Sequence[str], theme: Dict[str, str]) -> np.ndarray:
    h, w = lab.shape
    img = np.empty((h, w, 3), dtype=np.float32)
    img[:] = _rgb(theme["obstacle"])
    for i, c in enumerate(colors):
        img[lab == i] = _rgb(c, 0.10 if theme is THEMES["light"] else 0.0)
    return img


def border_segments(lab: np.ndarray) -> np.ndarray:
    """Line segments separating adjacent cells with different robot labels."""
    segs = []
    a, b = lab[:, :-1], lab[:, 1:]
    rr, cc = np.nonzero((a != b) & (a >= 0) & (b >= 0))
    if rr.size:
        x = cc + 0.5
        segs.append(np.stack([np.stack([x, rr - 0.5], 1), np.stack([x, rr + 0.5], 1)], 1))
    a, b = lab[:-1, :], lab[1:, :]
    rr, cc = np.nonzero((a != b) & (a >= 0) & (b >= 0))
    if rr.size:
        y = rr + 0.5
        segs.append(np.stack([np.stack([cc - 0.5, y], 1), np.stack([cc + 0.5, y], 1)], 1))
    return np.concatenate(segs, 0) if segs else np.zeros((0, 2, 2))


def _border_lw(shape: Tuple[int, int]) -> float:
    return float(np.clip(70.0 / max(shape), 0.5, 2.4))


def draw_partition(
    ax,
    lab: np.ndarray,
    starts: Sequence[Coord],
    colors: Sequence[str],
    theme: Dict[str, str],
    *,
    markers: bool = True,
    ids: bool = True,
    marker_scale: float = 1.0,
):
    """Draw a partition map. Returns (image, line_collection) for animation updates."""
    h, w = lab.shape
    im = ax.imshow(
        labels_to_rgb(lab, colors, theme),
        interpolation="nearest",
        origin="upper",
        extent=(-0.5, w - 0.5, h - 0.5, -0.5),
    )
    lc = LineCollection(
        border_segments(lab),
        colors=theme["border"],
        linewidths=_border_lw((h, w)),
        capstyle="round",
        zorder=3,
    )
    ax.add_collection(lc)
    if markers:
        size = float(np.clip(16000.0 / max(h, w), 110, 520)) * marker_scale
        for i, (r, c) in enumerate(starts):
            ax.scatter(
                [c], [r], marker="o", s=size * 1.25, c="#FFFFFF",
                edgecolors="#111827", linewidths=1.6, zorder=5,
            )
            ax.scatter(
                [c], [r], marker="*", s=size * 0.82, c=colors[i],
                edgecolors="#111827", linewidths=1.1, zorder=6,
            )
            if ids:
                ax.annotate(
                    f"R{i}", (c, r), xytext=(0, size ** 0.5 * 0.95 + 6),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold", color="white", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#111827", ec="none", alpha=0.88),
                )
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(theme["grid"])
        sp.set_linewidth(1.2)
    return im, lc


def _style_axes(ax, theme, title: Optional[str] = None):
    ax.set_facecolor(theme["panel"])
    for sp in ax.spines.values():
        sp.set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"], labelsize=9)
    if title:
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=theme["text"], pad=9)


def draw_bars(
    ax,
    counts: np.ndarray,
    targets: np.ndarray,
    colors: Sequence[str],
    theme,
    prev: Optional[np.ndarray] = None,
    prev_label: str = "after DARP loop",
    legend: bool = True,
):
    k = len(counts)
    x = np.arange(k)
    ax.clear()
    _style_axes(ax, theme)
    width = 0.38 if prev is not None else 0.62
    if prev is not None:
        ax.bar(
            x - width / 2, prev, width, color=colors, alpha=0.32,
            edgecolor=colors, linewidth=1.2, label=prev_label, zorder=2,
        )
        ax.bar(x + width / 2, counts, width, color=colors, label="final", zorder=3)
    else:
        ax.bar(x, counts, width, color=colors, zorder=3)
    for i in range(k):
        ax.hlines(
            targets[i], i - 0.46, i + 0.46, colors=theme["text"],
            linestyles=(0, (4, 3)), linewidth=1.3, zorder=5,
        )
    top = max(float(np.max(counts)), float(np.max(targets)), float(np.max(prev)) if prev is not None else 0)
    for i in range(k if k <= 24 else 0):
        xx = i + (width / 2 if prev is not None else 0)
        ax.text(
            xx, counts[i] + top * 0.012, f"{int(counts[i]):,}", ha="center", va="bottom",
            fontsize=8.2 if k <= 10 else 6.5, color=theme["text"], fontweight="bold", zorder=6,
        )
    step = max(1, k // 20)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([f"R{i}" for i in range(0, k, step)], fontsize=9 if k <= 12 else 7)
    ax.set_ylim(0, top * 1.18)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.grid(axis="y", color=theme["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    handles = [Line2D([0], [0], color=theme["text"], linestyle=(0, (4, 3)), lw=1.3, label="target")]
    if prev is not None:
        handles = [
            Patch(fc="#9CA3AF", alpha=0.35, ec="#6B7280", label=prev_label),
            Patch(fc="#6B7280", label="final"),
        ] + handles
    if not legend:
        return
    leg = ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
        frameon=False, fontsize=8.5, labelcolor=theme["muted"], handlelength=1.6,
    )
    leg.set_zorder(10)


# Dashboard plot
def _kpi_strip(
    fig,
    items: List[Tuple[str, str, Optional[bool]]],
    theme,
    y: float,
    h: float,
    left: float = 0.03,
    right: float = 0.952,
):
    ax = fig.add_axes([left, y, right - left, h])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    n = len(items)
    gap = 0.012
    wd = (1 - gap * (n - 1)) / n
    for j, (label, value, ok) in enumerate(items):
        x0 = j * (wd + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x0, 0.02), wd, 0.96, boxstyle="round,pad=0,rounding_size=0.06",
                fc=theme["card"], ec=theme["cardedge"], lw=1.1, mutation_aspect=0.12,
            )
        )
        ax.text(
            x0 + 0.014, 0.70, label.upper(), fontsize=8, color=theme["muted"],
            fontweight="bold", va="center", ha="left",
        )
        col = theme["text"] if ok is None else (theme["good"] if ok else theme["bad"])
        ax.text(
            x0 + 0.014, 0.30, value, fontsize=15, color=col,
            fontweight="bold", va="center", ha="left",
        )


def plot_dashboard(
    solver: DARP,
    grid: np.ndarray,
    starts: Sequence[Coord],
    path: Path,
    theme_name: str = "light",
    title: Optional[str] = None,
) -> Path:
    theme = THEMES[theme_name]
    info = solver.info
    k = info["k"]
    colors = robot_colors(k)
    lab = solver.stages[-1]["labels"]
    targets, counts = info["targets"], info["counts_final"]
    h, w = lab.shape

    fig = plt.figure(figsize=(17.5, 10.2), facecolor=theme["bg"])
    fig.text(
        0.03, 0.962, title or "DARP - Multi-robot area partitioning",
        fontsize=21, fontweight="bold", color=theme["text"], va="center",
    )
    fig.text(
        0.03, 0.927,
        f"Divide Areas based on Robots' initial Positions | grid {h}x{w} | "
        f"metric: {solver.config.metric} | weighting: {solver.config.weighting}",
        fontsize=10.5, color=theme["muted"], va="center",
    )

    spread = info["spread_final"]
    items = [
        ("Free cells", f"{info['n_active']:,}", None),
        ("Robots", f"{k}", None),
        ("DARP iterations", f"{info['iterations']}", None),
        ("Runtime", f"{info['time_total'] * 1000:,.0f} ms" if info["time_total"] < 10 else f"{info['time_total']:.1f} s", None),
        ("Balance (max - min)", f"{spread} cell" + ("" if spread == 1 else "s"), spread <= max(2, 0.1 * info["n_active"] / k)),
        ("Connected regions", "yes" if info["connected"] else "no", bool(info["connected"])),
        ("Starts owned", "yes" if info["starts_owned"] else "no", bool(info["starts_owned"])),
    ]
    _kpi_strip(fig, items, theme, y=0.845, h=0.065)

    gs = GridSpec(
        2, 3, figure=fig, width_ratios=[1.6, 1.6, 1.15], height_ratios=[1, 1],
        left=0.03, right=0.952, top=0.785, bottom=0.075, wspace=0.16, hspace=0.42,
    )

    ax_map = fig.add_subplot(gs[:, :2])
    ax_map.set_facecolor(theme["bg"])
    draw_partition(ax_map, lab, starts, colors, theme, ids=k <= 24, marker_scale=1.0 if k <= 24 else 0.45)
    ax_map.set_title(
        "Final partition (one connected region per robot)", loc="left",
        fontsize=11.5, fontweight="bold", color=theme["text"], pad=9,
    )
    handles = [Patch(fc=colors[i], ec="none", label=f"R{i}: {int(counts[i]):,}") for i in range(k if k <= 24 else 0)]
    handles.append(Patch(fc=theme["obstacle"], ec="none", label="obstacle"))
    handles.append(
        Line2D(
            [0], [0], marker="*", color="none", markerfacecolor="#FFFFFF",
            markeredgecolor="#111827", markersize=13, label="robot start",
        )
    )
    ncol = min(len(handles), 6 if k <= 10 else 8)
    ax_map.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.015), ncol=ncol,
        frameon=False, fontsize=9, labelcolor=theme["text"], handlelength=1.3, columnspacing=1.4,
    )

    ax_bar = fig.add_subplot(gs[0, 2])
    draw_bars(ax_bar, counts, targets, colors, theme, prev=info["counts_darp"])
    ax_bar.set_title("Cells per robot", loc="left", fontsize=11.5, fontweight="bold", color=theme["text"], pad=30)

    ax_c = fig.add_subplot(gs[1, 2])
    _style_axes(ax_c, theme)
    ax_c.set_title("Convergence", loc="left", fontsize=11.5, fontweight="bold", color=theme["text"], pad=30)
    hist = solver.history
    xs = np.arange(len(hist["max_diff"]))
    xf = xs[-1] + max(1.0, len(xs) * 0.18)
    ax_c.fill_between(xs, hist["max_diff"], color=theme["accent"], alpha=0.14, zorder=2)
    ax_c.plot(xs, hist["max_diff"], color=theme["accent"], lw=2.2, marker="o", ms=3.5, zorder=3)
    ax_c.plot(
        [xs[-1], xf], [hist["max_diff"][-1], info["max_diff_final"]],
        color=theme["good"], lw=2.0, ls=(0, (3, 2)), zorder=3,
    )
    ax_c.scatter(
        [xf], [info["max_diff_final"]], marker="*", s=240, color=theme["good"],
        edgecolor="white", linewidth=1.0, zorder=6, clip_on=False,
    )
    ax_c.annotate(
        f"repair + balance\nmax |diff| = {info['max_diff_final']}", (xf, info["max_diff_final"]),
        xytext=(-8, 52), textcoords="offset points", ha="right", fontsize=8.8,
        color=theme["good"], fontweight="bold",
    )
    ax_c.set_xlim(-0.6, xf + max(0.8, len(xs) * 0.06))
    ax_c.set_xticks(np.arange(0, len(xs) + 1))
    ax_c.set_xlabel("DARP iteration", fontsize=9, color=theme["muted"])
    ax_c.set_ylabel("max |count - target| (cells)", fontsize=9, color=theme["muted"])
    ax_c.set_ylim(bottom=0)
    ax_c.grid(color=theme["grid"], linewidth=0.8, zorder=0)
    ax_c.set_axisbelow(True)
    ax2 = ax_c.twinx()
    dc = np.asarray(hist["disconnected_cells"], dtype=float)
    ax2.step(xs, dc, where="post", color="#6366F1", lw=1.8, alpha=0.95)
    ax2.set_ylim(0, max(1.0, dc.max() * 1.15))
    ax2.tick_params(colors="#6366F1", labelsize=9)
    ax2.set_ylabel("disconnected cells", fontsize=9, color="#6366F1")
    for sp in ax2.spines.values():
        sp.set_visible(False)
    lines = [
        Line2D([0], [0], color=theme["accent"], lw=2.2, marker="o", ms=4, label="max |count - target|"),
        Line2D([0], [0], color="#6366F1", lw=1.8, label="disconnected cells"),
    ]
    ax_c.legend(
        handles=lines, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
        frameon=False, fontsize=8.5, labelcolor=theme["muted"], handlelength=1.8,
    )

    fig.savefig(path, dpi=140, facecolor=theme["bg"])
    plt.close(fig)
    return path


# Pipeline stages plot
def plot_stages(solver: DARP, starts: Sequence[Coord], path: Path, theme_name: str = "light") -> Path:
    theme = THEMES[theme_name]
    stages = solver.stages
    k = solver.info["k"]
    colors = robot_colors(k)
    n = len(stages)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 6.5), facecolor=theme["bg"])
    axes = np.atleast_1d(axes)
    for j, (ax, st) in enumerate(zip(axes, stages)):
        ax.set_facecolor(theme["bg"])
        draw_partition(ax, st["labels"], starts, colors, theme, ids=False, marker_scale=0.8)
        ax.set_title(
            f"{j + 1}. {st['title']}", fontsize=13, fontweight="bold",
            color=theme["text"], pad=24, loc="left",
        )
        ok_c = st["disconnected"] == 0
        ok_b = st["max_diff"] == 0
        ax.text(
            0.0, 1.015, f"max |diff| = {st['max_diff']:,}", transform=ax.transAxes,
            fontsize=10, color=theme["good"] if ok_b else theme["muted"], fontweight="bold", va="bottom",
        )
        ax.text(
            1.0, 1.015, f"{st['disconnected']:,} disconnected" if st["disconnected"] else "all connected",
            transform=ax.transAxes, fontsize=10, ha="right", va="bottom",
            color=theme["good"] if ok_c else theme["bad"], fontweight="bold",
        )
    fig.suptitle(
        "DARP pipeline: from initial assignment to balanced connected regions",
        fontsize=17, fontweight="bold", color=theme["text"], x=0.012, ha="left", y=0.995,
    )
    fig.subplots_adjust(left=0.012, right=0.988, top=0.86, bottom=0.02, wspace=0.05)
    fig.savefig(path, dpi=130, facecolor=theme["bg"])
    plt.close(fig)
    return path


# Animation GIF
def make_animation(
    solver: DARP,
    starts: Sequence[Coord],
    path: Path,
    theme_name: str = "light",
    fps: int = 6,
    max_frames: int = 90,
) -> Optional[Path]:
    frames = solver.frames
    if not frames:
        return None
    theme = THEMES[theme_name]
    info = solver.info
    k = info["k"]
    colors = robot_colors(k)
    targets = info["targets"]

    if len(frames) > max_frames:
        sel = np.unique(np.linspace(0, len(frames) - 1, max_frames).round().astype(int))
        frames = [frames[i] for i in sel]
    frames = frames + [frames[-1]] * int(fps * 1.8)

    fig = plt.figure(figsize=(12.6, 6.4), facecolor=theme["bg"])
    gs = GridSpec(
        1, 2, figure=fig, width_ratios=[1.75, 1],
        left=0.02, right=0.975, top=0.80, bottom=0.07, wspace=0.10,
    )
    ax_map = fig.add_subplot(gs[0])
    ax_map.set_facecolor(theme["bg"])
    ax_bar = fig.add_subplot(gs[1])
    first = frames[0]["labels"].astype(np.int16)
    im, lc = draw_partition(ax_map, first, starts, colors, theme, ids=False, marker_scale=0.85)
    fig.text(0.02, 0.945, "DARP - evolution of the partition", fontsize=17, fontweight="bold", color=theme["text"], va="center")
    phase_t = fig.text(0.02, 0.885, "", fontsize=12, fontweight="bold", color=theme["accent"], va="center")
    stat_t = fig.text(0.02, 0.845, "", fontsize=10, color=theme["muted"], va="center")
    fig.text(0.62, 0.84, "Cells per robot (dashed = target)", fontsize=10.5, fontweight="bold", color=theme["text"], va="center")

    def update(fi: int):
        fr = frames[fi]
        lab = fr["labels"].astype(np.int16)
        im.set_data(labels_to_rgb(lab, colors, theme))
        lc.set_segments(border_segments(lab))
        flat = lab[lab >= 0]
        counts = np.bincount(flat, minlength=k)
        md = int(np.max(np.abs(counts - targets)))
        phase_t.set_text(fr["phase"] + (f" | iteration {fr['it'] + 1}" if fr["phase"] == "DARP iterations" else ""))
        stat_t.set_text(f"max |count - target| = {md:,} cells")
        draw_bars(ax_bar, counts, targets, colors, theme, legend=False)
        y_max = max(float(np.max(counts)), float(np.max(targets))) * 1.18
        ax_bar.set_ylim(0, y_max)
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(str(path), writer=PillowWriter(fps=fps), dpi=72, savefig_kwargs={"facecolor": theme["bg"]})
    plt.close(fig)
    return path


# Map loading & demo generator
def read_moving_ai_map(path: str, obstacle_value: int = -1) -> np.ndarray:
    lines = Path(path).read_text().splitlines()
    i = next(j for j, ln in enumerate(lines) if ln.strip().lower() == "map") + 1
    rows = [ln for ln in lines[i:] if ln]
    width = max(len(r) for r in rows)
    g = np.full((len(rows), width), obstacle_value, dtype=np.int32)
    for r, ln in enumerate(rows):
        for c, ch in enumerate(ln):
            if ch in ".GS":
                g[r, c] = 0
    return g


def make_demo_map(h: int = 64, w: int = 96, seed: int = 7, obstacle_value: int = -1) -> np.ndarray:
    """Warehouse-style demo map with walls, wide doorways, and scattered obstacles."""
    rng = np.random.default_rng(seed)
    g = np.zeros((h, w), dtype=np.int32)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = obstacle_value
    gap = max(6, min(h, w) // 8)
    for c in (w // 3, 2 * w // 3):
        g[1:-1, c:c + 2] = obstacle_value
        for d in (int(rng.integers(3, h // 2 - gap)), int(rng.integers(h // 2 + 2, h - gap - 3))):
            g[d:d + gap, c:c + 2] = 0
    r = int(h * 0.55)
    g[r:r + 2, 1:w // 3] = obstacle_value
    g[r:r + 2, 2 * w // 3 + 2:w - 1] = obstacle_value
    g[r:r + 2, w // 3 + 4:w // 3 + 8] = 0
    for _ in range(max(10, h * w // 260)):
        rr, cc = int(rng.integers(2, h - 7)), int(rng.integers(2, w - 9))
        hh, ww = int(rng.integers(2, 6)), int(rng.integers(2, 9))
        g[rr:rr + hh, cc:cc + ww] = obstacle_value
    g[~largest_free_component(g, obstacle_value)] = obstacle_value
    return g


def sample_starts(grid: np.ndarray, k: int, seed: int = 0, obstacle_value: int = -1) -> List[Coord]:
    """Select k spread-out start positions using randomized farthest-point sampling."""
    rng = np.random.default_rng(seed)
    free = np.argwhere(grid != obstacle_value)
    chosen = [int(rng.integers(len(free)))]
    dmin = np.hypot(*(free - free[chosen[0]]).T)
    for _ in range(k - 1):
        top = np.argsort(-dmin)[: max(3, len(free) // 40)]
        j = int(rng.choice(top))
        chosen.append(j)
        dmin = np.minimum(dmin, np.hypot(*(free - free[j]).T))
    return [tuple(map(int, free[j])) for j in chosen]


# Main API
def visualize_darp(
    grid: np.ndarray,
    robot_starts: Sequence[Coord],
    out_dir: str = "darp_figures",
    theme: str = "light",
    gif: bool = True,
    title: Optional[str] = None,
    **darp_kwargs,
) -> Dict[str, Path]:
    """Run DARP and export dashboard, stages, and optional evolution GIF."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if gif:
        darp_kwargs.setdefault("record_every", 1)
    if "obstacle_value" not in darp_kwargs:
        arr = np.asarray(grid)
        if np.any(arr == 1) and not np.any(arr == -1):
            darp_kwargs["obstacle_value"] = 1
    solver = DARP(**darp_kwargs)
    solver.partition(np.asarray(grid), robot_starts, weights=darp_kwargs.get("weights"))
    paths = {
        "dashboard": plot_dashboard(solver, grid, robot_starts, out / "darp_dashboard.png", theme, title),
        "stages": plot_stages(solver, robot_starts, out / "darp_stages.png", theme),
    }
    if gif:
        g = make_animation(solver, robot_starts, out / "darp_evolution.gif", theme)
        if g:
            paths["animation"] = g
    paths["solver"] = solver  # type: ignore[assignment]
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", help="MovingAI .map file")
    ap.add_argument("--demo", action="store_true", help="use generated demo map")
    ap.add_argument("--size", default="64x96", help="demo map size, e.g. 64x96")
    ap.add_argument("--k", type=int, default=4, help="number of robots")
    ap.add_argument("--starts", help='coordinates "r,c;r,c;..." (default: auto sampled)')
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="darp_figures")
    ap.add_argument("--theme", choices=list(THEMES), default="light")
    ap.add_argument("--metric", choices=["geodesic", "euclidean"], default="geodesic")
    ap.add_argument("--weighting", choices=["additive", "multiplicative"], default="additive")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args()

    if a.map:
        grid = read_moving_ai_map(a.map)
    else:
        h, w = (int(x) for x in a.size.lower().split("x"))
        grid = make_demo_map(h, w, a.seed)
    if a.starts:
        starts = [tuple(int(v) for v in p.split(",")) for p in a.starts.split(";")]
    else:
        starts = sample_starts(grid, a.k, a.seed)
    res = visualize_darp(
        grid, starts, a.out, a.theme, gif=not a.no_gif,
        metric=a.metric, weighting=a.weighting, max_iter=a.max_iter,
    )
    for name, p in res.items():
        if name != "solver":
            print(f"{name:10s} -> {p}")
    info = res["solver"].info  # type: ignore[union-attr]
    print(
        f"counts={info['counts_final'].tolist()} targets={info['targets'].tolist()} "
        f"connected={info['connected']} time={info['time_total']:.3f}s"
    )


if __name__ == "__main__":
    main()
