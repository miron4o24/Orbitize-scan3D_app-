"""Where the volume of the two-wall test comes from: sizes read, and the same with the walls and the floor alone."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from app import guard; guard.limit(2.5, 300)
import numpy as np
from tests import test_cad_cuts as T
from app.cad import design as D
f = T.steps((T.box(0, 0, 80, 60), 12.0), (T.box(0, 0, 8, 60), 30.0), (T.box(72, 0, 80, 60), 30.0))
side = [(0, 0), (80, 0), (80, 30), (72, 30), (72, 12), (8, 12), (8, 30), (0, 30)]
for name, s in (("outline shows the gap", side), ("no gap in outline", None)):
    d, mesh = T.built(f, s, None, Path(tempfile.mkdtemp()))
    print("==", name, "volume", round(mesh.volume), "true 74880", mesh.extents.round(2).tolist())
    for q in d["features"]: print("  ", q["id"], q["t"], q.get("face"), q.get("keep"), {k: round(D.value(d, q[k]), 2) for k in ("w", "h", "d", "depth") if q.get(k)})
    for z in (3, 11, 11.7, 12.3, 13, 20, 29):
        c = mesh.section(plane_origin=[0, 0, mesh.bounds[0][2] + z], plane_normal=[0, 0, 1])
        print("   z", z, "area", None if c is None else round(c.to_2D()[0].area, 1) if hasattr(c, "to_2D") else round(c.to_planar()[0].area, 1), "true", 4800 if z < 12 else 960)
