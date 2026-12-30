import pickle, copy, numpy as np
from pathlib import Path
from app.cad import levels as LV, turn as TN, design as D
dev = Path(__file__).resolve().parent.parent
for p in ("tless_11", "tless_24", "clevis", "tless_15"):
    st = pickle.load(open(dev / "out/look" / p / "state.pkl", "rb")); g = TN.find(st["views"], st["maps"], *(D.value(st["d"], k) for k in "LWH"))
    r = LV.Reader(copy.deepcopy(st["d"]), copy.deepcopy(st["maps"]), copy.deepcopy(st["views"])); r.run(); m = r.model
    v = m.view(g["axis"]); a, b = D.plane_axes(g["axis"]); n = v.shape
    x, y = ((np.arange(k) + .5) / k * m.size[q] - c * m.size[q] for k, q, c in zip(n[:2], (a, b), g["c"])); far = np.hypot(x[:, None], y[None])[..., None]; at = (np.arange(n[2]) + .5) / n[2]
    for part in g["profile"]:
        rr = TN.radius(part, (m.size[a] + m.size[b]) / 2, at); on = rr > 0; box = np.maximum(4 * rr**2, 1e-9) / (m.size[a] * m.size[b]) * n[0] * n[1]
        c = (v & (far > 1.15 * rr)).sum((0, 1)) / box
        print(p, g["axis"], part[0][0], part[-1][0], "corner share by height", np.round(c[on][:: max(1, on.sum() // 10)], 3), "cut from box", round(float((v & (far > rr) & on).mean()), 4), "cut from this section", round(float((v & (far > rr))[..., on].sum() / max(1, v[..., on].sum())), 3), flush=True)
