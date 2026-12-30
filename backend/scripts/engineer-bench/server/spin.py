"""spin.py <part_mode_code>...: score of a built part turned about its vertical axis: does a round part lose only because its marks sit at another angle?"""
import sys, math
from pathlib import Path
from app import guard; guard.limit(3, 500)
import numpy as np, trimesh
dev = Path(__file__).resolve().parent.parent
def solid(mesh, n=110):
    p = trimesh.sample.sample_surface(mesh, 1500000, seed=0)[0]; return p
def vox(p, lo, ext, n):
    a = np.zeros(n, bool); i = ((p - lo) / ext * n).astype(int); i = i[((i >= 0) & (i < n)).all(1)]; a[tuple(i.T)] = True
    f = np.ones(a.shape, bool)
    for ax in range(3): f &= np.maximum.accumulate(a, ax) & np.flip(np.maximum.accumulate(np.flip(a, ax), ax), ax)
    return f
for name in sys.argv[1:]:
    part = "_".join(name.split("_")[:2]); t = trimesh.load(dev / "set4" / part / "truth.stl", force="mesh"); o = trimesh.load(dev / "out/tr" / name / "ours.stl", force="mesh")
    t.apply_translation(-t.bounds.mean(0)); o.apply_translation(-o.bounds.mean(0)); ext = np.maximum(t.extents, o.extents) * 1.05; ext[:2] = ext[:2].max(); n = np.round(ext / ext.max() * 120).astype(int)
    T = vox(solid(t), -ext / 2, ext, n); P = solid(o); rows = []
    for flip in (0, 1):
        for a in range(0, 360, 10):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); Q = P @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            if flip: Q = Q * [1, -1, -1]
            v = vox(Q, -ext / 2, ext, n); rows.append((round(float((v & T).sum() / (v | T).sum()), 3), flip, a))
    up = [r for r in rows if not r[1]]; print(name, "at 0:", up[0][0], "best:", sorted(up)[::-1][:4], "worst", min(up), flush=True)
