"""prof2.py: why no tilt on the switch; what the depth says around the cover plate's shallow slot."""
import pickle, numpy as np
from pathlib import Path
from app.cad import levels as LV
out = Path(__file__).resolve().parent.parent / "out/look"
st = pickle.load(open(out / "tless_25/state.pkl", "rb")); r = LV.Reader(st["d"], st["maps"], st["views"])
m = st["maps"]["top"]; print("T", m["T"], "U", m["U"], "V", m["V"], "step", m["step"])
def walk(n, i=0):
    s = r.shapes(m, n); print(" " * i, "up" if n.get("up") else "down", round(n["level"], 1), n["flat"], "score", round(n.get("score", 0), 2), [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in q.items() if k not in ("shape", "corners", "arcs")} for q in s])
    if n.get("up"):
        q = s[0]
        if q["t"] == "rect":
            box = [(q["u"] - q["w"] / 2, q["u"] + q["w"] / 2), (q["v"] - q["h"] / 2, q["v"] + q["h"] / 2)]
            for a in (0, 1):
                got = LV.tilted(m, n["mask"], box, a); print(" " * i, "tilted", a, got)
                if got:
                    v = LV.OTHER[m["axis"]][a]; print("slants", v, LV.slants(m, got, st["views"][v[0]], v[1], m["sign"], box[a], a))
    for k in n["kids"]: walk(k, i + 2)
r.regions(m) if False else None
root = r.trees(m); walk(root)
Z = np.where(m["M"], m["over"], np.nan)
print("over every 6 mm:"); s = m["step"]
print(np.round(Z[::max(int(6 / s[0]), 1), ::max(int(6 / s[1]), 1)].T[::-1], 0))
m = pickle.load(open(out / "cover_plate/state.pkl", "rb"))["maps"]["top"]; s = m["step"]
Z = np.where(m["M"], m["Z"], np.nan)
print("cover plate, v from 0 to 16 every 1, u from 40 to 90 every 4")
print(np.round(Z[int(40 / s[0]):int(90 / s[0]):int(4 / s[0]), 0:int(16 / s[1]):int(1 / s[1])].T[::-1], 2))
