"""deep.py <kind,part>...: every wide blind opening in the built design against the true depth there, and whether the app asks for it."""
import json, sys
from pathlib import Path
import numpy as np, trimesh
from app import guard
guard.limit(4, 580)
import bench4 as B, cad_real_bench as RB
from app.cad import design as D, levels as LV
dev = Path(__file__).resolve().parent.parent
for a in sys.argv[1:]:
    kind, part = a.split(":"); w = dev / kind / part; d = json.loads((w / "cad/real/design.json").read_text(encoding="utf-8"))
    truth = trimesh.load(w / "truth.stl", force="mesh"); got = trimesh.load(w / "cad/real/part.stl", force="mesh"); size = np.array([D.total(d, x) for x in "xyz"])
    step = float(truth.extents.max()) / RB.CELL; shape = tuple(np.ceil(np.maximum(truth.extents, got.extents) / step).astype(int) + 1); A = RB.solid(truth, step, shape); best = (0, None); c = truth.bounds.mean(0)
    for Q in (np.diag([1, 1, 1]), np.diag([-1, -1, 1]), np.diag([1, -1, -1]), np.diag([-1, 1, -1])):
        h = got.copy(); h.vertices = (h.vertices - truth.extents / 2) @ Q.T + c; G = RB.solid(h, step, shape); v = float((A & G).sum() / max((A | G).sum(), 1)); best = max(best, (v, Q.tolist()), key=lambda t: t[0])
    Q = np.array(best[1]); own = truth.copy(); own.vertices = (own.vertices - c) @ Q + truth.extents / 2   # the real part in the design's coordinates
    print("==", part, "score", round(best[0], 3))
    for f in d["features"]:
        if f["t"] not in ("hole", "rect", "slot") or f.get("face") not in D.FACES or f.get("keep") or not f.get("depth"): continue
        q = LV.feature_polygon(d, f)
        if q is None: continue
        dim = d["dims"][f["depth"]]; guess = "не се вижда" in (dim.get("ask") or "")
        ax = "xyz".index(f["axis"]); others = [i for i in range(3) if i != ax]; tot = size[ax]
        if 2 * (q.area / np.pi) ** .5 < .18 * max(size[others]) and not guess: continue
        n = 25; x0, y0, x1, y1 = q.buffer(-0.15 * (q.area / np.pi) ** .5).bounds; pts = np.array([(u, v) for u in np.linspace(x0, x1, n) for v in np.linspace(y0, y1, n)]); import shapely
        pts = pts[shapely.contains_xy(q, pts[:, 0], pts[:, 1])]; plus = f.get("side", "+") == "+"
        o = np.zeros((len(pts), 3)); o[:, others] = pts; o[:, ax] = tot + 50 if plus else -50; way = np.zeros_like(o); way[:, ax] = -1 if plus else 1
        res = []
        for m in (own, got):
            loc, ray, _ = m.ray.intersects_location(o, way, multiple_hits=False); dep = np.full(len(o), tot); dep[ray] = (tot - loc[:, ax]) if plus else loc[:, ax]; res.append(np.percentile(dep, [10, 50, 90]).round(1).tolist())
        base = D.base_of(d, f); under = D.depth_of(d, base) if base else 0
        print(f"  {f['id']:7}{f['face']:7} wide {2 * (q.area / np.pi) ** .5:5.1f} floor in design {under + D.value(d, f['depth']):5.1f} | true depth 10/50/90% {res[0]} built {res[1]} of {tot:.0f} | {'GUESS, asks for it' if guess else 'read, normal question'}")
