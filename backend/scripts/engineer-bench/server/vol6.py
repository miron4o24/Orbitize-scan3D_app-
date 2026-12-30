import sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from app import guard; guard.limit(2.5, 400)
import numpy as np
from app.cad import assemble as AS, design as D, levels as LV
from tests.test_cad_levels import rect_view, steps, top_map
from shapely.geometry import box
for w in (8, 12):
    f = steps((box(0, 0, 80, 60), 12.0), (box(0, 0, w, 60), 30.0), (box(80 - w, 0, 80, 60), 30.0))
    m = top_map(f, 80., 60., 30.); print("== wall", w)
    op, sh = LV.primitive, LV.Reader.shapes
    def prim(poly, U, V, cover=None, cell=0., clip=None, exact=False):
        r = op(poly, U, V, cover, cell, clip, exact); print("  primitive bounds", np.round(poly.bounds, 2), "cover", None if cover is None else np.round(cover.bounds, 2), "->", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k in ("t", "u", "v", "w", "h", "touch", "score")}); return r
    def shapes(self, m, node):
        had = "shapes" in node; r = sh(self, m, node)
        if not had: x = np.nonzero(node["mask"].any(1))[0]; print("  node level", round(node["level"], 1), "up", node.get("up"), "cells", x.min(), x.max(), "mm", round(x.min() * m["step"][0], 2), round((x.max() + 1) * m["step"][0], 2), "->", [(q["t"], round(q.get("w", 0), 2)) for q in r])
        return r
    LV.primitive, LV.Reader.shapes = prim, shapes
    ex = LV.Reader.sized
    def sized(self, f, b, done, share=1.0): print("  sized", f["id"], np.round(b, 2), "by", traceback.extract_stack()[-2].name); return ex(self, f, b, done, share)
    LV.Reader.sized = sized
    views = {"top": rect_view(80, 60), "side": rect_view(80, 30), "end": rect_view(60, 30)}
    d = LV.apply(AS.assemble(views, 80., 60., 30.), {"top": m}, views)
    print("   read", [(q["t"], {k: round(D.value(d, q[k]), 2) for k in ("w", "h", "depth") if q.get(k)}) for q in d["features"]]); LV.primitive, LV.Reader.shapes, LV.Reader.sized = op, sh, ex
