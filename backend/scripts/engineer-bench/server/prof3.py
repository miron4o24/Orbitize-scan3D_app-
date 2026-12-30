import pickle, numpy as np
from pathlib import Path
from app.cad import levels as LV
out = Path(__file__).resolve().parent.parent / "out/look"
st = pickle.load(open(out / "tless_25/state.pkl", "rb")); m = st["maps"]["top"]; views = st["views"]
np.set_printoptions(linewidth=230, precision=1, suppress=True)
for t in range(3):
    lab, info = LV.regions(m)
    print("== pass", t, {k: (round(q["level"], 1), q["flat"], q["area"], round(q["mid"], 1)) for k, q in info.items()})
    print(lab[::20, ::14].T[::-1])
    img = np.zeros(lab.shape)
    for k, r in info.items(): img[lab == k] = r["level"]
    for ax, (view, along) in enumerate(LV.OTHER["z"]):
        n = lab.shape[ax]; env = LV.envelope(views[view]["outer"], along, m["sign"], m["U"] if ax == 0 else m["V"], m["T"], n)
        top = img.max(1 - ax); print(view, "env", env[::max(n // 30, 1)]); print("   top", top[::max(n // 30, 1)])
        for k, r in info.items():
            on = LV.ndimage.binary_erosion((lab == k).any(1 - ax) & (top <= r["level"] + 1e-3), iterations=3); got = env[on & ~np.isnan(env)]
            print("   region", k, "cells", len(got), "of", n, "median", np.median(got) if len(got) else None, "p10/90", np.percentile(got, [10, 90]) if len(got) else None)
    old = m["cam"]["curve"]; curve = LV.anchor(m, lab, info, views, "z", m["sign"])
    print("curve", [np.round(c, 1).tolist() for c in curve], {k: (round(q["level"], 1), q["seen"]) for k, q in info.items()})
    if t == 2 or (len(curve[0]) <= 2 and old is None): break
    if old is not None:
        xs = sorted(set(old[0]) | {float(np.interp(x, old[1], old[0])) for x in curve[0]}); curve = (xs, [float(np.interp(np.interp(x, *old), *curve)) for x in xs])
    m.update(LV.remade(m, curve=curve))
