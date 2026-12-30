import sys, numpy as np
sys.path.insert(0, ".")
from app.cad import turn as TN
from tests import test_cad_turn as T
real = TN.bend
def bend(m, a, lo, hi):
    k = real(m, a, lo, hi); print("   bend", m["name"], round(lo, 2), round(hi, 2), k and round(k, 2)); return k
TN.bend = bend
for shape, rad, top in (("round", T.bottle, T.ROUND), ("square", T.bottle, T.SQUARE), ("soft", T.bottle, T.SOFT), ("round", T.mixed, T.ROUND)):
    v = T.views_of(rad, top); print(shape, rad.__name__)
    for ax in "zxy":
        g = TN.along(v, T.maps_of(shape, rad), ax, {"x": 40., "y": 40., "z": 60.}); print("  ", ax, g and (round(g[0], 3), g[1]["c"], [(p[0], p[-1], len(p)) for p in g[1]["profile"]]))
