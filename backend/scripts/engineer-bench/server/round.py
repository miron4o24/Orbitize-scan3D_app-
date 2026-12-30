"""round.py <part_mode>...: which heights TN.find calls round, with SAME limits, and what TN.needed says about the read body (no build)."""
import pickle, sys, copy
from pathlib import Path
from app import guard; guard.limit(4, 560)
import numpy as np
from app.cad import turn as TN, levels as LV, design as D
dev = Path(__file__).resolve().parent.parent
src = Path(TN.__file__).read_text(encoding="utf-8")
def variant(rule):
    ns = type(sys)("app.cad.turnx"); ns.__package__ = "app.cad"; exec(compile(src.replace("        on &= r <= inner\n", rule), "turnx", "exec"), ns.__dict__); return ns
kinds = {"now": TN, "inner+6%": variant("        on &= r <= inner * (1 + SAME)\n"), "no inner": variant("        pass\n")}
for name in sys.argv[1:]:
    d, maps, views, part, size = pickle.load(open(dev / "out/st" / f"{name}.pkl", "rb"))
    found = {k: t.find(views, maps, *size) for k, t in kinds.items()}
    print("==", name, {k: None if g is None else (g["axis"], g["c"], [(q[0], q[-1], len(q)) for q in g["profile"]]) for k, g in found.items()}, flush=True)
    if not any(found.values()): continue
    r = LV.Reader(copy.deepcopy(d), copy.deepcopy(maps), copy.deepcopy(views)); r.run(); m = r.model
    for k, g in found.items():
        if g is None: continue
        v, (a, b) = m.view(g["axis"]), D.plane_axes(g["axis"]); n = v.shape; x, y = ((np.arange(q) + 0.5) / q * m.size[s] - c * m.size[s] for q, s, c in zip(n[:2], (a, b), g["c"])); far = np.hypot(x[:, None], y[None])[..., None]; at = (np.arange(n[2]) + 0.5) / n[2]
        for p in g["profile"]:
            rr = TN.radius(p, (m.size[a] + m.size[b]) / 2, at); on = rr > 0; box = np.maximum(4 * rr**2, 1e-9) / (m.size[a] * m.size[b]) * n[0] * n[1]
            print("  ", k, p[0], p[-1], "corner share", np.round(((v & (far > 1.15 * rr)).sum((0, 1)) / box)[on][::6], 3).tolist(), "would take", round(float((v & (far > rr) & on).mean()), 4))
        print("  ", k, "needed", None if (q := TN.needed(g, m)) is None else [(p[0], p[-1]) for p in q["profile"]], flush=True)
