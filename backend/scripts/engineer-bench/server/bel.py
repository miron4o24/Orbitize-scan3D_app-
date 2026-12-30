import pickle, copy, numpy as np
from pathlib import Path
from app.cad import levels as LV, turn as TN, design as D
dev = Path(__file__).resolve().parent.parent; real = LV.Reader.believable
def shown(self, m):
    if any(f["t"] == "turn" and f["axis"] == m["axis"] for f in self.d["features"]):
        near = LV.resized(self.model.near(m["axis"], m["sign"]), m["Z"].shape); on = m["M"] & (near > 0); Z = np.nan_to_num(m["Z"])
        print("  ", m["name"], m["face"], "above by", {t: round(float(np.mean(Z[on] > near[on] + t * m["T"])), 2) for t in (.05, .08, .12, .2, .3)}, "keeps", real(self, m), flush=True)
    return real(self, m)
LV.Reader.believable = shown
for f in sorted(dev.glob("out/look/*/state.pkl")):
    st = pickle.load(open(f, "rb")); d = copy.deepcopy(st["d"]); g = TN.find(st["views"], st["maps"], *(D.value(d, k) for k in "LWH"))
    print(f.parent.name, "turn", g and g["axis"], flush=True)
    if g: TN.add(d, g); LV.Reader(d, st["maps"], st["views"]).run()
