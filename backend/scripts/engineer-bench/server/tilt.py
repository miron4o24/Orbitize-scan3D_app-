import sys, pickle, numpy as np, trimesh
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from app.cad import levels as LV
dev = Path(__file__).resolve().parent.parent
name = sys.argv[1]
st = pickle.load(open(dev / "out/look" / name / "state.pkl", "rb"))
tr = trimesh.load(dev / "real" / name / "truth.stl", force="mesh"); tr.apply_translation(-tr.bounds[0])
P, _ = trimesh.sample.sample_surface(tr, 600000, seed=1)
for n in sys.argv[2:]:
    m = st["maps"][n]; T, U, V = m["T"], m["U"], m["V"]
    raw = LV.remade(m, curve=([0.0, T], [0.0, T]))["Z"]
    print(n, m["face"], "T U V", T, U, V, "curve", m["cam"]["curve"])
    nu, nv = 24, 12
    G = np.zeros((nu, nv)); i = np.minimum((P[:, 0] / U * nu).astype(int), nu - 1); j = np.minimum((P[:, 1] / V * nv).astype(int), nv - 1)
    np.maximum.at(G, (i, j), P[:, 2])
    def grid(Z):
        a, b = Z.shape
        return np.array([[np.median(Z[int(x * a / nu):int((x + 1) * a / nu), int(y * b / nv):int((y + 1) * b / nv)]) for y in range(nv)] for x in range(nu)])
    for title, g in (("truth (orientation as the file)", G), ("raw", grid(raw)), ("map", grid(m["Z"]))):
        print(title)
        for y in reversed(range(nv)): print(" ".join("%5.1f" % g[x, y] for x in range(nu)))
