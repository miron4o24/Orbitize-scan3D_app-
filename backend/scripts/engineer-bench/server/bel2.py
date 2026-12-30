import pickle, copy, numpy as np
from pathlib import Path
from app.cad import levels as LV, turn as TN, design as D
dev = Path(__file__).resolve().parent.parent
def shown(self, axis):
    v = self.model.view(axis); n = v.shape
    print("  filled share by height", np.round(v.mean((0, 1))[:: max(1, n[2] // 12)], 2), "steps", [s[0] for s in (self.model.steps or [])])
    for k, m in self.maps.items():
        if m["axis"] == axis:
            near = self.model.near(axis, m["sign"]); mid = n[1] // 2
            print("  ", k, m["face"], "sign", m["sign"], "near across the middle", np.round(near[:: max(1, n[0] // 14), mid], 1))
            Z = np.nan_to_num(m["Z"]); print("      map across the middle", np.round(Z[:: max(1, Z.shape[0] // 14), Z.shape[1] // 2], 1))
    raise StopIteration
LV.Reader.believable = shown
for p in ("tless_02", "tless_03", "clevis"):
    st = pickle.load(open(dev / "out/look" / p / "state.pkl", "rb")); d = copy.deepcopy(st["d"]); g = TN.find(st["views"], st["maps"], *(D.value(d, k) for k in "LWH"))
    print(p, g["axis"], g["c"], [[(q[0], q[1]) for q in b][:: max(1, len(b) // 8)] for b in g["profile"]]); TN.add(d, g)
    try: LV.Reader(d, st["maps"], st["views"]).run()
    except StopIteration: pass
