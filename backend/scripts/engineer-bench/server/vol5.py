"""The same two walls: the wall width read, for finer depth pictures and walls of other widths."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, str(Path.cwd().parent / "r10b"))
from app import guard; guard.limit(2.5, 400)
import numpy as np
from app.cad import assemble as AS, design as D, levels as LV
print("code", LV.__file__)
from tests.test_cad_levels import rect_view, steps, top_map
from shapely.geometry import box
for w in (6, 8, 12, 16):
    f = steps((box(0, 0, 80, 60), 12.0), (box(0, 0, w, 60), 30.0), (box(80 - w, 0, 80, 60), 30.0))
    m = top_map(f, 80., 60., 30.); Z = m["Z"]; row = Z[:, Z.shape[1] // 2]; n = len(row)
    x = (np.arange(n) + .5) / n * 80; print("wall", w, "cells", Z.shape, "cell mm", round(80 / n, 2), "depth picture", m["disp"].shape, "map falls through 21 mm at", round(float(np.interp(-21, -row[: n // 2], x[: n // 2])), 2), [round(float(v), 1) for v in row[int((w - 2) / 80 * n): int((w + 4) / 80 * n)]])
    views = {"top": rect_view(80, 60), "side": rect_view(80, 30), "end": rect_view(60, 30)}
    d = LV.apply(AS.assemble(views, 80., 60., 30.), {"top": m}, views)
    print("   read", [(q["t"], {k: round(D.value(d, q[k]), 2) for k in ("w", "h", "depth") if q.get(k)}) for q in d["features"]])
