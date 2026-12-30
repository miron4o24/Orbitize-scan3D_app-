"""anc.py <part>...: regions of the top/bottom maps where the two side outlines disagree: map level, both outlines, the choice."""
import sys, pickle
from pathlib import Path
from app.cad import levels as LV
dev = Path(__file__).resolve().parent.parent
real, cur = LV.lowest, {}
def low(found, tol):
    out = real(found, tol)
    if len(found) > 1 and max(z for _, z in found) - min(z for _, z in found) > tol: cur.setdefault("log", []).append(([(round(a, 2), round(z, 1)) for a, z in found], round(out, 1), round(min(found)[1], 1)))
    return out
LV.lowest = low
was = LV.anchor
def anchor(m, lab, info, views, axis, sign):
    raw = {k: (round(r["level"], 1), round(r["mid"], 1), r["area"], r["flat"]) for k, r in info.items()}
    n = {id(v): 0 for v in ()}; cur["log"] = []; got = was(m, lab, info, views, axis, sign)
    for f, a, b in cur["log"]:
        ks = [k for k, r in info.items() if abs(r["level"] - a) < 0.06 and r.get("seen")]
        print("  ", axis, sign, "T", round(m["T"], 1), "outlines", f, "lowest", a, "old", b, "regions (map level, mid, area, flat)", [raw[k] for k in ks][:4])
    return got
LV.anchor = anchor
for p in sys.argv[1:]:
    st = pickle.load(open(dev / "out/look" / p / "state.pkl", "rb")); r = LV.Reader(st["d"], st["maps"], st["views"]); print("==", p)
    for n, m in st["maps"].items(): print(n); r.trees(m)
