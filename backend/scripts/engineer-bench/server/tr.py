"""tr.py <kind> <part>: reading with the round body, IoU against the truth after every step, and the level trees from top and bottom."""
import sys, pickle, copy, numpy as np
from pathlib import Path
from app.cad import levels as LV, turn as TN, design as D
from abl_core import scorer
dev = Path(__file__).resolve().parent.parent; kind, p = sys.argv[1:3]
st = pickle.load(open(dev / "out/look" / p / "state.pkl", "rb")); score = scorer(dev / kind / p / "truth.stl"); d = copy.deepcopy(st["d"])
g = TN.find(st["views"], st["maps"], *(D.value(d, k) for k in "LWH")); print("turn", g)
if g: TN.add(d, g)
r = LV.Reader(d, copy.deepcopy(st["maps"]), copy.deepcopy(st["views"])); last = [None]; seen = [set()]
def wrap(fn, n):
    def go(*a, **k):
        out = fn(*a, **k); v = float(r.model.occ.mean()); ids = {f["id"] for f in r.d["features"]}
        if v != last[0] or ids != seen[0]:
            print("  ", n, a[0]["face"] if a and isinstance(a[0], dict) and "face" in a[0] else "", "vol", round(v, 3), "iou, missing, extra", score(r.model.occ), "new", [(f["id"], f["face"], {k: round(D.value(r.d, f[k]), 1) for k in ("d", "w", "h", "depth") if f.get(k)}) for f in r.d["features"] if f["id"] not in seen[0] and f.get("face")], "gone", sorted(seen[0] - ids), flush=True)
        last[0], seen[0] = v, ids; return out
    return go
for n in ("face", "settle", "missed", "fourth", "unseen", "even", "nested", "blind", "floors", "exact", "bottoms", "plumb", "skirts", "drawn", "plain_top", "lined", "spare", "walled_in", "idle", "adrift", "complete", "beside", "sound"):
    if hasattr(r, n): setattr(r, n, wrap(getattr(r, n), n))
def text(node, i=0):
    print("  " * i + f"    {'up' if node.get('up') else 'down'} level {node['level']:.1f} seen {node.get('seen')} cells {int(node['mask'].sum())} d {2 * (node['mask'].sum() * m['step'][0] * m['step'][1] / np.pi) ** .5:.1f}")
    for k in node["kids"]: text(k, i + 1)
r.run()
for n in ("top", "bottom"):
    m = r.maps.get(n)
    if m: print(n, "T", m["T"]); text(m["root"])
