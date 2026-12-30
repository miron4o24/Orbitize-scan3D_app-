"""bow.py <look dir>...: how much the depth maps of the side photos bend across the part, per height (1 = circle, 0 = flat)."""
import sys, pickle, numpy as np
from pathlib import Path
dev = Path(__file__).resolve().parent.parent
for p in sys.argv[1:]:
    f = dev / "out/look" / p / "state.pkl"
    if not f.exists(): print("==", p, "no state"); continue
    st = pickle.load(open(f, "rb")); print("==", p, flush=True)
    for name, m in st["maps"].items():
        if m["axis"] == "z": print("  ", name, "rings", [(round(2 * q["full"], 2)) for q in m["shot"].get("rounds", [])][:3]); continue
        Z = np.where(m["M"], m["over"], np.nan); n = Z.shape[1]; out = []
        for k in range(12):
            a = Z[:, int(k * n / 12):int((k + 1) * n / 12)]; ok = np.isfinite(a).mean(1) > .6; i = np.flatnonzero(ok)
            if len(i) < 12: out.append(None); continue
            c, r = (i[0] + i[-1]) / 2, (i[-1] - i[0] + 1) / 2; prof = np.nanmedian(a[i], 1); t = (i - c) / r; mid = np.abs(t) < .85
            want = np.sqrt(1 - t[mid] ** 2) * r * m["step"][0]; X = np.c_[want, np.ones(mid.sum())]; b, *_ = np.linalg.lstsq(X, prof[mid], rcond=None); res = np.std(prof[mid] - X @ b)
            out.append((round(float(b[0]), 2), round(float(res / (r * m["step"][0])), 2)))
        print("  ", name, "bottom->top (bend, noise/r)", out, flush=True)
