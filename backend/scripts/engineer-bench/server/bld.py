"""bld.py <design.json under engineer-dev>: area of every outline, then the solid's volume with the first k features."""
import copy, json, os, sys, time
from pathlib import Path
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 300)
from shapely.geometry import Polygon
from app.cad import build as B, design as D
dev = Path(__file__).resolve().parent.parent
d = json.load(open(dev / sys.argv[1], encoding="utf-8")); d = d.get("design", d)
L, W, H = (D.value(d, k) for k in ("L", "W", "H")); box = L * W * H
for v, s in d["views"].items():
    if s:
        p = Polygon([q[:2] for q in D.outline(d, v)]); a, b = D.VIEW_AXES[v]
        print(v, "points", len(s["pts"]), "valid", p.is_valid, "share", round(p.area / D.total(d, a) / D.total(d, b), 3), "problem", D.view_problem(d, v))
        if len(s["pts"]) < 40: print("   ", [(round(x, 1), round(y, 1)) for x, y, *_ in D.outline(d, v)])
F, t0 = d["features"], time.time()
def vol(feats):
    q = copy.deepcopy(d); q["features"] = copy.deepcopy(feats); ids = {f["id"] for f in feats}
    for f in q["features"]:
        if f.get("islands"): f["islands"] = [i for i in f["islands"] if i in ids]
        if f.get("on") and f["on"] not in ids: f.pop("on")
    try:
        s = B.solid(B.code(B.clean(q))); return round(s.Volume() / box, 3), s.isValid(), len(s.Solids())
    except Exception as e: return type(e).__name__, str(e)[:120]
print("all", vol(F), flush=True); print("none", vol([]), flush=True)
for k in range(1, len(F) + 1):
    if time.time() - t0 > 240: break
    f = F[k - 1]; print(k, f["id"], f["t"], f.get("face"), "KEEP" if f.get("keep") else "", vol(F[:k]), round(time.time() - t0), flush=True)
