import pickle, numpy as np
from pathlib import Path
from shapely.geometry import box
from app.cad import levels as LV, rounds as RO, walls as WA
out = Path(__file__).resolve().parent.parent / "out/look/enclosure"
st = pickle.load(open(out / "state.pkl", "rb")); r = LV.Reader(st["d"], st["maps"], st["views"])
for n, m in st["maps"].items():
    if m["axis"] == "z": continue
    root = m["root"] = r.trees(m); nd = LV.ndimage
    if root is None or not root["flat"]: print(n, "not flat"); continue
    Z = np.where(m["M"], m["Z"], np.nan); rows = np.nanmedian(Z, 0)[None] + np.nanmedian(Z, 1)[:, None] - np.nanmedian(Z)
    parts, c = nd.label(nd.binary_opening(root["base"] & (np.nan_to_num(rows - Z) > LV.WINDOW * m["T"]), iterations=2))
    for i in range(1, c + 1):
        C = nd.binary_fill_holes(parts == i); poly = LV.outline_of(C, m)
        if C.sum() < 2 * LV.least_cells(m) or poly is None: continue
        s = [LV.primitive(poly, m["U"], m["V"], None, max(m["step"]))]; k = {"level": 0.0}
        x0, y0, x1, y1 = poly.bounds; small = min(x1 - x0, y1 - y0); high = LV.depth_at(m, poly)[1]; e = r.photo(m)
        print(n, "level", round(k["level"], 1), "of", round(m["T"], 1), {a: (round(b, 2) if isinstance(b, float) else b) for a, b in s[0].items() if a != "shape"}, "bounds", np.round(poly.bounds, 2), "small", round(small, 2), "least", round(LV.SQUARE_LEAST * max(m["U"], m["V"]), 2))
        place = lambda q: LV.to_photo(m, q, high)
        b, sides = WA.straight(e, place, poly.bounds, max(1.5, 0.15 * small)); print("  straight", np.round(b, 2), np.round(sides, 2), "iou", round(LV.iou(box(*b), poly), 2))
        half = 0.4999 * min(b[2] - b[0], b[3] - b[1]); ways = [LV.rounded(*b, q * half) for q in (*LV.SQUARE_ROUND, 1.0)]
        lines = [place(np.asarray(q.exterior.coords)[:-1]) for q in ways]; yes, same = RO.corners(e, lines[0], lines)
        print("  corners", np.round(yes, 2), "same", round(float(same), 2), "shown", [round(float(on.mean()), 2) if len(on) else 0 for on in (RO.shows(e, q, 1.2) for q in lines)])
        print("  rings", [(round(q["full"], 2), round(LV.overlap(q["hole"], poly), 2)) for q in r.rings(m) if LV.overlap(q["hole"], poly) > 0.2])
