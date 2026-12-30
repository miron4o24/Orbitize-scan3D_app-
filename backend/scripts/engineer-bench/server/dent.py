import sys, pickle, numpy as np
from pathlib import Path
code = Path.cwd(); sys.path.insert(0, str(code)); sys.path.insert(0, str(code / "tests"))
import test_cad_levels as T
from shapely.geometry import box
from app.cad import levels as LV
def look(m, r=None):
    lab, info = LV.regions(m); print({k: (round(q["level"], 2), q["flat"], q["area"], round(q["mid"], 2)) for k, q in info.items()})
    t = LV.tree(m, lab, info); print("  kids", [(round(k["level"], 2), k.get("dent"), int(k["mask"].sum()), k.get("up")) for k in t["kids"]])
    return t
for deep in (0.75, 0.8, 0.85, 0.89):
    m = T.top_map(T.steps((box(0, 0, 100, 70), 20), (box(37, 5, 67, 13), 20 - deep)), 100, 70, 20); print("deep", deep); t = look(m)
dev = Path(__file__).resolve().parent.parent
st = pickle.load(open(dev / "out/look/cover_plate/state.pkl", "rb")); m = st["maps"]["top"]; r = LV.Reader(st["d"], st["maps"], st["views"])
print("cover plate"); r.trees(m); t = look(m)
for k in t["kids"]:
    if k.get("dent"):
        s = r.shapes(m, k); print(s, k["score"], "photo", bool(m.get("photo")), "shown", r.shown(m, LV.polygon_of(s[0])), "rim", r.rim_seen(m, LV.polygon_of(s[0])))
