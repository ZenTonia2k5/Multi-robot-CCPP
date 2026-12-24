"""
DARP Studio - local browser UI for interactive DARP testing.
(Owned by Member 1)
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.partitioning.darp import DARP, largest_free_component

MAX_SIDE = 600
MAX_CELLS = 250_000
MAX_ROBOTS = 100
LOCK = threading.Lock()
MAPS_DIR: Path | None = None
HTML_PATH = Path(__file__).with_name("darp_app.html")


# Map helpers (0 = free, -1 = obstacle; wire format uses '.' / '#')
def grid_to_rows(g: np.ndarray) -> list[str]:
    return ["".join("." if v == 0 else "#" for v in row) for row in g]


def rows_to_grid(rows: list[str]) -> np.ndarray:
    if not rows:
        raise ValueError("Map is empty.")
    h, w = len(rows), max(len(r) for r in rows)
    if h > MAX_SIDE or w > MAX_SIDE or h * w > MAX_CELLS:
        raise ValueError(f"Map too large ({h}x{w}); limit {MAX_SIDE}x{MAX_SIDE} and {MAX_CELLS:,} cells.")
    g = np.full((h, w), -1, dtype=np.int32)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch == ".":
                g[r, c] = 0
    return g


def keep_largest(g: np.ndarray) -> np.ndarray:
    g = g.copy()
    if (g == 0).any():
        g[~largest_free_component(g, -1)] = -1
    return g


def parse_map_text(text: str) -> list[str]:
    lines = text.replace("\r", "").split("\n")
    low = [ln.strip().lower() for ln in lines]
    free = set(".0 _-GSg")
    if "map" in low[:8]:  # MovingAI format: type/height/width/map
        rows = lines[low.index("map") + 1:]
        free = set(".GS")
    else:
        rows = lines
    while rows and not rows[-1].strip():
        rows.pop()
    while rows and not rows[0].strip():
        rows.pop(0)
    if not rows:
        raise ValueError("No map rows found.")
    w = max(len(r) for r in rows)
    out = ["".join("." if (ch in free) else "#" for ch in r.ljust(w, "#")) for r in rows]
    if not any("." in r for r in out):
        raise ValueError("The map has no free cells.")
    rows_to_grid(out)
    return out


# Map generators
def gen_open(h, w, rng, density):
    return np.zeros((h, w), dtype=np.int32)


def gen_random(h, w, rng, density):
    g = np.where(rng.random((h, w)) < density, -1, 0).astype(np.int32)
    for _ in range(max(3, h * w // 500)):
        r, c = int(rng.integers(0, h)), int(rng.integers(0, w))
        g[r:r + int(rng.integers(2, 6)), c:c + int(rng.integers(2, 8))] = -1
    return keep_largest(g)


def gen_warehouse(h, w, rng, density):
    g = np.zeros((h, w), dtype=np.int32)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = -1
    gap = max(6, min(h, w) // 8)
    for c in (w // 3, 2 * w // 3):
        g[1:-1, c:c + 2] = -1
        lo2 = max(4, h // 2 - gap)
        for d in (int(rng.integers(3, lo2)), int(rng.integers(h // 2 + 2, max(h // 2 + 3, h - gap - 2)))):
            g[d:d + gap, c:c + 2] = 0
    r = int(h * 0.55)
    g[r:r + 2, 1:w // 3] = -1
    g[r:r + 2, 2 * w // 3 + 2:w - 1] = -1
    g[r:r + 2, w // 3 + 4:w // 3 + 8] = 0
    for _ in range(max(6, int(h * w * max(density, 0.02) / 25))):
        rr, cc = int(rng.integers(2, max(3, h - 7))), int(rng.integers(2, max(3, w - 9)))
        g[rr:rr + int(rng.integers(2, 6)), cc:cc + int(rng.integers(2, 9))] = -1
    return keep_largest(g)


def gen_rooms(h, w, rng, density):
    g = np.zeros((h, w), dtype=np.int32)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = -1
    rs = int(np.clip(min(h, w) // 4, 8, 18))
    rl = list(range(rs, h - 3, rs))
    cl = list(range(rs, w - 3, rs))
    for r in rl:
        g[r, :] = -1
    for c in cl:
        g[:, c] = -1
    rb, cb = [0] + rl + [h - 1], [0] + cl + [w - 1]
    dw = 3
    for r in rl:
        for a, b in zip(cb[:-1], cb[1:]):
            if b - a > dw + 2:
                x = int(rng.integers(a + 1, b - dw))
                g[r, x:x + dw] = 0
    for c in cl:
        for a, b in zip(rb[:-1], rb[1:]):
            if b - a > dw + 2:
                y = int(rng.integers(a + 1, b - dw))
                g[y:y + dw, c] = 0
    return keep_largest(g)


def gen_maze(h, w, rng, density):
    H, W = (h | 1), (w | 1)
    g = np.full((H, W), -1, dtype=np.int32)
    stack = [(1, 1)]
    g[1, 1] = 0
    while stack:
        r, c = stack[-1]
        nb = [
            (r + dr, c + dc, dr, dc)
            for dr, dc in ((2, 0), (-2, 0), (0, 2), (0, -2))
            if 0 < r + dr < H - 1 and 0 < c + dc < W - 1 and g[r + dr, c + dc] == -1
        ]
        if not nb:
            stack.pop()
            continue
        nr, nc, dr, dc = nb[int(rng.integers(len(nb)))]
        g[r + dr // 2, c + dc // 2] = 0
        g[nr, nc] = 0
        stack.append((nr, nc))
    loops = float(np.clip(density, 0.0, 0.3)) if density else 0.05
    for _ in range(int(H * W * loops / 4)):
        r, c = int(rng.integers(1, H - 1)), int(rng.integers(1, W - 1))
        if g[r, c] == -1 and ((g[r - 1, c] == 0 and g[r + 1, c] == 0) or (g[r, c - 1] == 0 and g[r, c + 1] == 0)):
            g[r, c] = 0
    return g[:h, :w]


def gen_cave(h, w, rng, density):
    g = (rng.random((h, w)) < (density if density else 0.45)).astype(np.int32)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
    for _ in range(5):
        p = np.pad(g, 1, constant_values=1)
        n = sum(p[1 + dr:1 + dr + h, 1 + dc:1 + dc + w] for dr in (-1, 0, 1) for dc in (-1, 0, 1))
        g = (n >= 5).astype(np.int32)
    return keep_largest(np.where(g == 1, -1, 0).astype(np.int32))


GENERATORS = {
    "warehouse": gen_warehouse,
    "random": gen_random,
    "rooms": gen_rooms,
    "maze": gen_maze,
    "cave": gen_cave,
    "open": gen_open,
}


def sample_starts(g: np.ndarray, k: int, seed: int, keep: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sample k start positions inside the largest free component using farthest-point sampling."""
    rng = np.random.default_rng(seed)
    comp = largest_free_component(g, -1)
    free = np.argwhere(comp)
    if len(free) < k:
        raise ValueError("Not enough free cells for that many robots.")
    chosen = [tuple(p) for p in keep if g[p[0], p[1]] == 0]
    if chosen:
        dmin = np.min([np.hypot(*(free - np.array(p)).T) for p in chosen], axis=0)
    else:
        j = int(rng.integers(len(free)))
        chosen = [tuple(int(x) for x in free[j])]
        dmin = np.hypot(*(free - free[j]).T)
    while len(chosen) < k:
        top = np.argsort(-dmin)[: max(3, len(free) // 40)]
        j = int(rng.choice(top))
        chosen.append(tuple(int(x) for x in free[j]))
        dmin = np.minimum(dmin, np.hypot(*(free - free[j]).T))
    return [(int(r), int(c)) for r, c in chosen[:k]]


# DARP solver wrapper
def _enc(lab: np.ndarray) -> str:
    return base64.b64encode((np.asarray(lab).astype(np.int16) + 1).astype(np.uint8).tobytes()).decode()


def _py(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, dict):
        return {k: _py(v) for k, v in x.items()}
    return x


def solve(payload: dict) -> dict:
    g = rows_to_grid(payload["rows"])
    h, w = g.shape
    starts = [(int(r), int(c)) for r, c in payload["starts"]]
    if not starts:
        raise ValueError("Add at least one robot.")
    if len(starts) > MAX_ROBOTS:
        raise ValueError(f"At most {MAX_ROBOTS} robots are supported.")
    opt = payload.get("options", {})
    kwargs = dict(
        metric=opt.get("metric", "geodesic"),
        weighting=opt.get("weighting", "additive"),
        max_iter=int(np.clip(int(opt.get("max_iter", 300)), 1, 2000)),
        record_every=1,
        max_frames=int(np.clip(6_000_000 // max(1, h * w), 8, 120)),
        balance_time_limit=float(opt.get("time_limit", 20.0)),
    )
    weights = payload.get("weights")
    if weights is not None:
        weights = [max(1e-6, float(x)) for x in weights]
        if all(abs(x - weights[0]) < 1e-12 for x in weights):
            weights = None
    solver = DARP(**kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        out = solver.partition(g, starts, weights=weights)
        elapsed = time.perf_counter() - t0
    info = {k: _py(v) for k, v in solver.info.items() if k != "starts"}
    return {
        "h": h,
        "w": w,
        "k": len(starts),
        "final": _enc(out),
        "stages": [
            {
                "title": s["title"],
                "labels": _enc(s["labels"]),
                "counts": _py(s["counts"]),
                "max_diff": s["max_diff"],
                "disconnected": s["disconnected"],
            }
            for s in solver.stages
        ],
        "frames": [
            {"phase": f["phase"], "it": f["it"], "labels": _enc(f["labels"])}
            for f in solver.frames
        ],
        "history": {
            "max_diff": solver.history["max_diff"],
            "disconnected": solver.history["disconnected_cells"],
        },
        "info": info,
        "elapsed": elapsed,
        "warnings": sorted({str(x.message) for x in caught}),
    }


# HTTP server
def list_maps() -> list[dict]:
    if not MAPS_DIR or not MAPS_DIR.exists():
        return []
    out = []
    for p in sorted(MAPS_DIR.rglob("*.map"))[:400]:
        out.append({"name": str(p.relative_to(MAPS_DIR)).replace("\\", "/"), "kb": round(p.stat().st_size / 1024, 1)})
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "DARPStudio/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text") or "json" in ctype else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode())

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                self._send(200, HTML_PATH.read_bytes(), "text/html")
            elif u.path == "/api/maps":
                self._json({"maps": list_maps()})
            elif u.path == "/api/map":
                name = parse_qs(u.query).get("name", [""])[0]
                if not MAPS_DIR:
                    raise ValueError("No maps directory configured (use --maps-dir).")
                p = (MAPS_DIR / name).resolve()
                if MAPS_DIR.resolve() not in p.parents or p.suffix != ".map" or not p.exists():
                    raise ValueError("Unknown map.")
                self._json({"rows": parse_map_text(p.read_text(errors="ignore")), "name": name})
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as e:
            self._json({"error": str(e)}, 400)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if u.path == "/api/solve":
                with LOCK:
                    self._json(solve(body))
            elif u.path == "/api/generate":
                kind = body.get("kind", "warehouse")
                if kind not in GENERATORS:
                    raise ValueError("Unknown generator.")
                h = int(np.clip(int(body.get("h", 56)), 8, MAX_SIDE))
                w = int(np.clip(int(body.get("w", 84)), 8, MAX_SIDE))
                if h * w > MAX_CELLS:
                    raise ValueError("Map too large.")
                rng = np.random.default_rng(int(body.get("seed", 1)))
                g = GENERATORS[kind](h, w, rng, float(body.get("density", 0.0)))
                self._json({"rows": grid_to_rows(g)})
            elif u.path == "/api/parse":
                self._json({"rows": parse_map_text(body.get("text", ""))})
            elif u.path == "/api/starts":
                g = rows_to_grid(body["rows"])
                keep = [(int(r), int(c)) for r, c in body.get("keep", [])]
                st = sample_starts(g, int(body["k"]), int(body.get("seed", 0)), keep)
                self._json({"starts": st})
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as e:
            self._json({"error": str(e)}, 400)


def main() -> None:
    global MAPS_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--maps-dir", help="directory containing .map files (default: ./benchmarks)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    cands = [Path(a.maps_dir)] if a.maps_dir else [Path.cwd() / "benchmarks", PROJECT_ROOT / "benchmarks"]
    MAPS_DIR = next((p for p in cands if p.exists()), None)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://{a.host}:{a.port}/"
    print(f"DARP Studio running at {url} (maps dir: {MAPS_DIR or 'none'}) Ctrl+C to stop")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
