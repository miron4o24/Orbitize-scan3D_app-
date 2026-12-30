"""rq.py <part>...: why round bodies are square: IoU of the outlines-only body with rectangular / elliptic sections, and circles seen from top and bottom."""
import sys, pickle, json, numpy as np, trimesh
from pathlib import Path
from scipy import ndimage
from PIL import Image
from app.cad import levels as LV, rounds as RD, service as SV, photos as P
from abl_core import hull, scorer
dev = Path(__file__).resolve().parent.parent
def span(mask):  # per height: lo, hi of the outline
    lo = np.full(mask.shape[1], np.nan); hi = lo.copy()
    for k in range(mask.shape[1]):
        q = np.flatnonzero(mask[:, k])
        if len(q): lo[k], hi[k] = q[0], q[-1] + 1
    return lo, hi
for p in sys.argv[1:]:
    st = pickle.load(open(dev / "out/look" / f"tless_{p}" / "state.pkl", "rb")); v = st["views"]; score = scorer(dev / "real" / f"tless_{p}" / "truth.stl")
    r = LV.Reader(__import__("copy").deepcopy(st["d"]), st["maps"], v); m0 = r.model; H = m0.size["z"]
    A = np.ones_like(m0.occ)
    for ax, n in (("z", "top"), ("y", "side"), ("x", "end")): np.moveaxis(A, "xyz".index(ax), 2)[~m0.raster(ax, [np.asarray(v[n]["outer"], float)])] = False
    B = A.copy(); a, b = m0.raster("y", [v["side"]["outer"]]), m0.raster("x", [v["end"]["outer"]]); (l1, h1), (l2, h2) = span(a), span(b)
    X, Y = np.meshgrid(np.arange(A.shape[0]) + .5, np.arange(A.shape[1]) + .5, indexing="ij"); eq = []
    for k in range(A.shape[2]):
        if np.isnan(l1[k]) or np.isnan(l2[k]): continue
        ra, rb = max(h1[k] - l1[k], 1) / 2, max(h2[k] - l2[k], 1) / 2; eq.append(abs(ra - rb) / max(ra, rb))
        B[..., k] &= ((X - (l1[k] + h1[k]) / 2) / ra) ** 2 + ((Y - (l2[k] + h2[k]) / 2) / rb) ** 2 <= 1.0
    print("==", p, "outlines only: rectangles", score(A), "round sections", score(B), "heights with equal widths (5%)", round(float(np.mean(np.array(eq) < .05)), 2), flush=True)
    r.run(); C = r.model.occ; print("   whole reading now", score(C), " with round sections", score(C & B), flush=True)
    job = dev / "real" / f"tless_{p}"; sh = SV.shots(job)
    for name in ("top", "bottom"):
        if name not in sh: continue
        s = sh[name]; o = np.asarray(s["outer"], float); c = (o.max(0) + o.min(0)) / 2; R0 = np.ptp(o, axis=0).mean() / 2; out = []
        for q in s.get("rounds") or []:
            pts = np.asarray(q["pts"]); cc = pts.mean(0); out.append((round(float(np.hypot(*(pts - cc).T).mean() / R0), 2), round(float(np.hypot(*(cc - c)) / R0), 2), q["full"]))
        print("  ", name, "circles (radius, off-centre, clear):", out, flush=True)
