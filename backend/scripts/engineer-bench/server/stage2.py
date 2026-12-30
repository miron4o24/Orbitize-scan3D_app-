"""stage.py <part> [face]: only the Reader, from the saved maps; the features after every stage."""
import sys, pickle, time, numpy as np
from pathlib import Path
from app.cad import levels as LV, design as D
dev = Path(__file__).resolve().parent.parent
st = pickle.load(open(dev / "out/look" / sys.argv[1] / "state.pkl", "rb"))
only = sys.argv[2] if len(sys.argv) > 2 else None
r = LV.Reader(st["d"], st["maps"], st["views"])
t0, last = time.time(), {}
def show(tag):
    d = r.d; now = {}
    for f in r.new:
        if only and f.get("face") != only: continue
        try: v = {k: round(D.value(d, f[k]), 1) for k in ("d", "w", "h", "len", "depth", "r") if f.get(k)}
        except Exception as e: v = str(e)
        now[f["id"]] = f"{f['t']} {f.get('face')} {'KEEP' if f.get('keep') else ''} {v} isl {f.get('islands')} over {f.get('over')} {'free' if f.get('shape') else ''} {[round(x,1) for x in D.tilt_of(d,f)] if f.get('tilt') else ''}"
    print(f"-- {tag} {time.time()-t0:.0f}s vol {r.model.occ.mean():.3f}")
    for i, q in now.items():
        if last.get(i) != q: print("   ", "+" if i not in last else "~", i, q)
    for i in last:
        if i not in now: print("    - gone", i)
    last.clear(); last.update(now)
for n in ("face", "settle", "missed", "fourth", "unseen", "even", "nested", "blind", "ledges", "floors", "exact", "bottoms", "plumb", "skirts", "walled_in", "spare", "sound", "drawn", "plain_top", "lined", "idle", "adrift", "complete", "beside"):
    if not hasattr(r, n): continue
    def wrap(fn, n):
        def go(*a, **k):
            out = fn(*a, **k); show(n + (" " + a[0]["face"] if a and isinstance(a[0], dict) and "face" in a[0] else "")); return out
        return go
    setattr(r, n, wrap(getattr(r, n), n))
try: r.run()
finally: print("views", {k: (len(v["pts"]), bool(v.get("curve"))) for k, v in r.d["views"].items() if v}, "features", len(r.d["features"]))
