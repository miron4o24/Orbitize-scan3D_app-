"""Where part 24 loses/gains volume by height, against the truth, without and with the round body."""
import sys, pickle, copy, numpy as np
from pathlib import Path
from app.cad import levels as LV, turn as TN, design as D
from abl_core import scorer
dev = Path(__file__).resolve().parent.parent; p = sys.argv[1]
st = pickle.load(open(dev / "out/look" / p / "state.pkl", "rb")); score = scorer(dev / "real" / p / "truth.stl")
for on in (False, True):
    d = copy.deepcopy(st["d"]); g = TN.find(st["views"], st["maps"], *(D.value(d, k) for k in "LWH"))
    if on: TN.add(d, g)
    r = LV.Reader(d, copy.deepcopy(st["maps"]), copy.deepcopy(st["views"])); print("== round body", on)
    def wrap(n):
        fn = getattr(r, n)
        def go(*a, **k):
            old = {f["id"]: {q: round(D.value(r.d, f[q]), 1) for q in ("d", "w", "h", "depth") if f.get(q)} for f in r.d["features"]}
            before = r.model.occ.mean(); out = fn(*a, **k)
            new = {f["id"]: {q: round(D.value(r.d, f[q]), 1) for q in ("d", "w", "h", "depth") if f.get(q)} for f in r.d["features"]}
            if r.model.occ.mean() != before or old != new:
                print("  ", n, a[0]["face"] if a and isinstance(a[0], dict) and "face" in a[0] else "", "iou, missing, extra", score(r.model.occ), "changed", {k: (old.get(k), new.get(k)) for k in {**old, **new} if old.get(k) != new.get(k)}, flush=True)
            return out
        return go
    for n in ("face", "settle", "floors", "exact", "bottoms", "drawn", "plain_top", "lined", "spare", "walled_in", "idle", "adrift", "complete", "beside", "sound"): setattr(r, n, wrap(n))
    r.run(); print("   by height", np.round(r.model.occ.mean((0, 1))[::max(1, r.model.occ.shape[2] // 20)], 2))
