import sys, pickle, math, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
here = Path(__file__).resolve().parent.parent
st = pickle.load(open(here / "out/look" / sys.argv[1] / "state.pkl", "rb"))
maps = st["maps"] if isinstance(st, dict) else st[1]
m = maps[sys.argv[2]]
Z, M, (du, dv) = m["Z"], m["M"], m["step"]
X, Y = np.meshgrid((np.arange(Z.shape[0]) + .5) * du, (np.arange(Z.shape[1]) + .5) * dv, indexing="ij")
rows = []
for c in sys.argv[3:]:
    u, v = map(float, c.split("/"))
    r = np.hypot(X - u, Y - v)
    rows.append([(np.percentile(Z[M & (r >= a) & (r < a + .5)], [15, 50, 85]) if (M & (r >= a) & (r < a + .5)).any() else [np.nan] * 3) for a in np.arange(0, 21, .5)])
for i, a in enumerate(np.arange(0, 21, .5)):
    print("d%5.1f" % (2 * a + .5), "  ".join("%5.1f %5.1f %5.1f" % tuple(q[i]) for q in rows))
