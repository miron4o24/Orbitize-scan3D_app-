"""radial.py <part_mode>...: around every pit axis seen from top and bottom: read depth by radius (median, spread between directions) beside the true one, and circles on the photo."""
import pickle, sys
from pathlib import Path
from app import guard; guard.limit(3, 400)
import numpy as np, trimesh, math
from app.cad import levels as LV, design as D
dev = Path(__file__).resolve().parent.parent
for name in sys.argv[1:]:
    d, maps, views, part, size = pickle.load(open(dev / "out/st" / f"{name}.pkl", "rb")); L, W, H = size
    root = dev / ("set4" if part.startswith("tless") else "drawn")
    t = trimesh.load(root / part / "truth.stl", force="mesh"); t.apply_translation(-t.bounds[0]); P = trimesh.sample.sample_surface(t, 3000000, seed=0)[0]
    r = LV.Reader(d, maps, views)
    for m in maps.values():
        if m["axis"] != "z": continue
        N = 200; k = [0, 1]; T = m["T"]; i = np.clip((P[:, :2] / [L, W] * N).astype(int), 0, N - 1); h = P[:, 2] if m["sign"] > 0 else T - P[:, 2]
        true = np.full((N, N), np.nan); o = np.argsort(h); true[i[o, 0], i[o, 1]] = h[o]
        Z = np.where(m["M"], m["Z"], np.nan); rs = r.rings(m); done = []
        print("==", name, m["name"], "T", round(T, 1), "rings", [(round(q["hole"].centroid.x, 1), round(q["hole"].centroid.y, 1), round(2 * math.sqrt(q["hole"].area / math.pi), 1), round(q["high"], 1), round(q["part"], 2), round(q["dark"], 2)) for q in rs])
        for q in sorted(rs, key=lambda q: -q["hole"].area):
            c = q["hole"].centroid
            if any(math.hypot(c.x - a, c.y - b) < 2 for a, b in done) or q["hole"].area < 0.02 * L * W: continue
            done.append((c.x, c.y)); R0 = min(0.75 * math.sqrt(q["hole"].area) + 6, max(L, W) / 2); a = np.linspace(0, 2 * np.pi, 72, endpoint=False); rows = []
            for rad in np.arange(1, R0, 1.5):
                x, y = c.x + rad * np.cos(a), c.y + rad * np.sin(a); ok = (x > 0) & (x < L) & (y > 0) & (y < W); x, y = x[ok], y[ok]
                g = Z[(x / L * Z.shape[0]).astype(int), (y / W * Z.shape[1]).astype(int)]; w = true[(x / L * N).astype(int), (y / W * N).astype(int)]
                if np.isfinite(g).sum() < 20: continue
                rows.append(f"{rad:.0f}: {T - np.nanmedian(g):.1f}±{np.nanstd(g):.1f}/{T - np.nanmedian(w):.1f}±{np.nanstd(w):.1f}")
            print(f"  axis {c.x:.1f},{c.y:.1f} radius: read depth±spread/true", "  ".join(rows))
            if len(done) > 3: break
