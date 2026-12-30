import sys, numpy as np
from pathlib import Path
code = Path.cwd(); sys.path.insert(0, str(code)); sys.path.insert(0, str(code / "tests"))
import test_cad_levels as T
from shapely.geometry import box
from app.cad import levels as LV
for tilt in (0.0, 1.2, 1.8):
  for deep in (1.0, 1.2, 1.5):
    hole = T.steps((box(37, 5, 67, 13), deep))
    m = T.top_map(lambda u, v: np.where((u >= 0) & (u <= 100) & (v >= 0) & (v <= 70), 20 - tilt * v / 70, 0.0) - hole(u, v), 100, 70, 20)
    lab, info = LV.regions(m); t = LV.tree(m, lab, info)
    print(tilt, deep, {k: (round(q["level"], 2), q["flat"], q["area"]) for k, q in info.items()}, "kids", [(round(k["level"], 2), k.get("dent"), int(k["mask"].sum())) for k in t["kids"]])
