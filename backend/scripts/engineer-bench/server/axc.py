import json, sys, numpy as np
from pathlib import Path
import app.cad.fit as new
import types
old = types.ModuleType("app.cad.oldfit"); old.__package__ = "app.cad"; old.__file__ = "x"; exec(compile((Path(__file__).parent / "oldfit.py").read_text(encoding="utf-8"), "old", "exec"), old.__dict__)
dev = Path(__file__).resolve().parent.parent; n = 0
for f in sorted([*dev.glob("real/*/cad/shots.json"), *dev.glob("drawn/*/cad/shots.json")]):
    for k, s in json.load(open(f)).items():
        n += 1; q = np.array(s["outer"], float) * [1, -1]; a, b = old.main_axes(q), new.main_axes(q); r = lambda x: round(float(np.ptp(q @ x[1]) / np.ptp(q @ x[0])), 3)
        if abs(a[2] - b[2]) > .3: print(f.parts[-3], k, "angle", round(a[2], 1), "->", round(b[2], 1), "ratio", r(a), "->", r(b))
print("photos", n)
