"""lean.py <part>...: every height where the two outlines disagree and what the rule decided."""
import sys, pickle
from pathlib import Path
from app.cad import levels as LV
dev = Path(__file__).resolve().parent.parent
real, seen = LV.lowest, set()
def low(found, tol, leaning):
    out = real(found, tol, leaning); k = (round(out, 1), leaning, tuple((round(a, 2), round(z, 1)) for a, z in found))
    if max(z for _, z in found) - min(z for _, z in found) > tol and k not in seen: seen.add(k); print("  ", k, flush=True)
    return out
LV.lowest = low
for p in sys.argv[1:]:
    f = dev / "out/look" / p / "state.pkl"
    if not f.exists(): print("==", p, "no state"); continue
    st = pickle.load(open(f, "rb")); print("==", p, flush=True); r = LV.Reader(st["d"], st["maps"], st["views"]); r.run()
