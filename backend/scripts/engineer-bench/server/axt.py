import types, numpy as np
from pathlib import Path
from shapely.geometry import Point, box
from shapely.affinity import rotate
import app.cad.fit as new
old = types.ModuleType("app.cad.oldfit"); old.__package__ = "app.cad"; exec(compile((Path(__file__).parent / "oldfit.py").read_text(encoding="utf-8"), "old", "exec"), old.__dict__)
for w, h in ((20, 18), (21, 18), (21, 19), (22, 19)):
    for y1, y2 in ((8, -14), (10, -10), (12, -12), (4, -14)):
        s = Point(0, 0).buffer(25, 64).union(box(-w, -h, w, h)).union(box(-33, y2, 0, y2 + 9)).union(box(0, y1 - 9, 32, y1))
        out = []
        for a in (0, 20, -35):
            q = np.asarray(rotate(s, a, origin=(0, 0)).exterior.coords)[:-1]; out.append((a, round(old.main_axes(q)[2], 1), round(new.main_axes(q)[2], 1)))
        print(w, h, y1, y2, out)
