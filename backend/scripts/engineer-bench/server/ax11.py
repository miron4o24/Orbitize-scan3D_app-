import json, math, numpy as np
from pathlib import Path
from app.cad import fit, photos as P, service as S
dev = Path(__file__).resolve().parent.parent
job = dev / "real/tless_11"; sh = json.load(open(job / "cad/shots.json"))
for n, s in sh.items():
    q = np.array(s["outer"], float) * [1, -1]; l, b, phi = fit.main_axes(q)
    poly = P.Polygon(q).buffer(0); ring = np.asarray(poly.exterior.coords); step = poly.length / 720; p = fit.resample(ring, step); k = 6; N = len(p); e = np.r_[p, p, p]
    f = e[N + k:2 * N + k] - e[N - k:2 * N - k]; st = np.hypot(*f.T) > .985 * 2 * k * step; ang = np.degrees(np.arctan2(f[:, 1], f[:, 0])) % 90; h = np.bincount(np.round(ang[st]).astype(int) % 90, minlength=90); sm = sum(np.roll(h, i) for i in (-2, -1, 0, 1, 2)); top = np.argsort(-sm)[:3]
    area = {a: round(float(np.ptp(q @ [math.cos(math.radians(a)), math.sin(math.radians(a))]) * np.ptp(q @ [-math.sin(math.radians(a)), math.cos(math.radians(a))]))) for a in range(0, 90, 10)}
    print(n, "phi", round(phi, 1), "ratio", round(float(np.ptp(q @ b) / np.ptp(q @ l)), 3), "peaks", [(int(t), round(float(sm[t] / N), 2)) for t in top], "background", round(float(np.median(sm) / N), 2), "area", area)
L = P.layout(sh); print({n: (o["view"], np.round(o["eu"], 2).tolist(), o["primary"]) for n, o in L["orient"].items()}, L["same"], L["warnings"])
