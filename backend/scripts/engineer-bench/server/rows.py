"""rows.py <part_mode>...: per height band: widths, centres, bend from every photo, true section (area share of box, roundness), and what turn.along decides."""
import pickle, sys
from pathlib import Path
from app import guard; guard.limit(3, 400)
import numpy as np, trimesh, math
from shapely.geometry import Polygon, Point
from app.cad import turn as TN, design as D
dev = Path(__file__).resolve().parent.parent
for name in sys.argv[1:]:
    d, maps, views, part, size = pickle.load(open(dev / "out/st" / f"{name}.pkl", "rb")); L, W, H = size; sz = dict(zip("xyz", size))
    print("==", name, size, "found", None if (g := TN.find(views, maps, L, W, H)) is None else (g["axis"], g["c"], [(q[0], q[-1]) for q in g["profile"]]))
    t = trimesh.load(dev / "set4" / part / "truth.stl", force="mesh"); t.apply_translation(-t.bounds[0])
    face = Polygon(np.asarray(views["top"]["outer"], float)).buffer(0); eq = math.sqrt(face.area / math.pi); disc = Point(face.centroid).buffer(eq, 64); print("  top outline round", round(face.intersection(disc).area / face.union(disc).area, 3), "area share", round(face.area / L / W, 3))
    q = [TN.widths(views[v]["outer"], views[v]["U"], views[v]["V"], k) for v, k in TN.VIEWS["z"]]
    for z in np.arange(0.02, 1, 0.05):
        i = int(z * TN.ROWS); (l1, h1, s1), (l2, h2, s2) = [(float(np.median(a[max(i - 2, 0): i + 3])), float(np.median(b[max(i - 2, 0): i + 3])), bool(s[i])) for a, b, s in q]
        c = ((l1 + h1) / 2, (l2 + h2) / 2); b = {}
        for m in maps.values():
            if m["axis"] != "z": k = TN.bend(m, 1 - D.plane_axes(m["axis"]).index("z"), max(z - 0.025, 0), min(z + 0.025, 1)); b[m["name"]] = None if k is None else round(k, 2)
        try:
            sec = t.section(plane_origin=[0, 0, z * H], plane_normal=[0, 0, 1]); P2 = [np.asarray(p)[:, :2] for p in sec.discrete]; polys = [Polygon(p).buffer(0) for p in P2 if len(p) > 3]; big = max(polys, key=lambda p: p.area); bx = big.bounds; e = Point(big.centroid).buffer(math.sqrt(big.area / math.pi), 64); true = f"box {[round(v, 1) for v in bx]} round {big.intersection(e).area / big.union(e).area:.2f}"
        except Exception as x: true = repr(x)[:60]
        print(f"  z {z:.2f} u {l1:5.1f}-{h1:5.1f} {'solid' if s1 else 'open '} v {l2:5.1f}-{h2:5.1f} {'solid' if s2 else 'open '} w {h1 - l1:5.1f} {h2 - l2:5.1f} c {c[0]:.1f} {c[1]:.1f} inner {face.boundary.distance(Point(c)):.1f} bend {b} TRUE {true}")
