"""near.py <part>...: a whole reading; every height where nearest() differs from the original rule and from lowest."""
import sys, pickle
from pathlib import Path
from app.cad import levels as LV
dev = Path(__file__).resolve().parent.parent
real, seen, where = LV.nearest, set(), [""]
def near(found, level, tol):
    out = real(found, level, tol); old = min(found)[1]; low = min(z for _, z in found); lo = min(q for q in found if q[1] <= low + tol)[1]
    if abs(out - old) > 0.05 or abs(out - lo) > 0.05:
        k = (where[0], round(level, 1), round(out, 1), round(old, 1), round(lo, 1))
        if k not in seen: seen.add(k); print("  ", where[0], "map", k[1], "nearest", k[2], "original", k[3], "lowest", k[4], "tol", round(tol, 2), [(round(a, 2), round(z, 1)) for a, z in found])
    return out
LV.nearest = near; was = LV.anchor
def anchor(m, lab, info, views, axis, sign):
    where[0] = f"{m['face']} T {m['T']:.1f}"; return was(m, lab, info, views, axis, sign)
LV.anchor = anchor
for p in sys.argv[1:]:
    st = pickle.load(open(dev / "out/look" / p / "state.pkl", "rb")); print("==", p); r = LV.Reader(st["d"], st["maps"], st["views"]); r.run()
    print("vol", round(float(r.model.occ.mean()), 3), {k: len(v["pts"]) for k, v in r.d["views"].items() if v})
