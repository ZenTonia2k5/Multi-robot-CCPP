"""
Run DARP refinement experiments (LS / ALNS / GA) across multiple maps and seeds.
(Owned by Member 1)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import scipy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partitioning.darp_refine import METHODS, Robot, refine
from src.visualization.darp_app import GENERATORS, sample_starts

SPEEDS = [1.0, 2.0, 0.5, 1.5]
FIELDS = ["max_cost", "max_dev_pct", "cost_cv", "border_cells", "connected", "runtime"]


def job(a):
    kind, k, seed, method, size, budget, hetero = a
    grid = GENERATORS[kind](
        size[0], size[1], np.random.default_rng(seed), {"warehouse": 0.12, "maze": 0.05}.get(kind, 0)
    )
    starts = sample_starts(grid, k, seed, [])
    robots = [Robot(SPEEDS[i % 4] if hetero else 1.0) for i in range(k)]
    m = refine(grid, starts, method, robots, budget=budget, seed=seed)["metrics"]
    return {"map": kind, "k": k, "seed": seed, "method": method, **{f: m[f] for f in FIELDS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--hetero", action="store_true")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results_ext")
    a = ap.parse_args()
    kinds, ks, size = ["warehouse", "rooms", "maze"], [2, 4, 6, 8], (40, 60)
    if a.quick:
        ks, size, a.seeds, a.budget = [2, 4, 8], (24, 36), 3, 200
    # Reporting seeds start at 1000, separate from tuning seeds (< 100)
    jobs = [
        (m, k, 1000 + s, meth, size, a.budget, a.hetero)
        for m in kinds for k in ks for s in range(a.seeds) for meth in METHODS
    ]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(job, jobs))
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    with open(out / "raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "env.json").write_text(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__,
                "cpu": platform.processor(),
                "cpu_count": os.cpu_count(),
                "os": platform.platform(),
                **vars(a),
            },
            indent=2,
        )
    )
    by = {m: [r for r in rows if r["method"] == m] for m in METHODS}
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    print("method   border(med)  maxdev%(med)  connected  sec   max_cost vs darp: wins/ties/losses, p")
    for m, rs in by.items():
        d = np.array([x["max_cost"] for x in rs]) - np.array([x["max_cost"] for x in by["darp"]])
        p = wilcoxon(d).pvalue if wilcoxon and m != "darp" and np.any(d) else float("nan")
        med = lambda f: np.median([x[f] for x in rs])
        print(
            f"{m:8} {med('border_cells'):10.1f} {med('max_dev_pct'):13.2f} "
            f"{str(all(x['connected'] for x in rs)):>10} {med('runtime'):5.2f}   "
            f"{(d < -1e-9).sum()}/{(np.abs(d) <= 1e-9).sum()}/{(d > 1e-9).sum()}, p={p:.1e}"
        )
    try:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ks_ = sorted({r["k"] for r in rows})
        plt.figure(figsize=(9, 5))
        for m, rs in by.items():
            plt.plot(ks_, [np.median([r["max_cost"] for r in rs if r["k"] == k]) for k in ks_], marker="o", label=m)
        plt.xlabel("number of robots k")
        plt.ylabel("max region cost (estimate), median")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "cost_vs_k.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
