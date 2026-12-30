import sys, pickle, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from app.cad import levels as LV
dev = Path(__file__).resolve().parent.parent
st = pickle.load(open(dev / "out/look" / sys.argv[1] / "state.pkl", "rb"))
m = st["maps"]["top"]; v = st["views"]; T = m["T"]
for name, al, size in (("side", 1, m["U"]), ("end", 1, m["V"])):
    q = v[name]; print(name, {k: (len(x) if hasattr(x, "__len__") else x) for k, x in q.items()})
    outs = [("outer", q["outer"])] + [("seen", o) for o in q.get("seen", [])] + [("raw", o) for o in q.get("raw", [])]
    for t, o in outs: print("%6s" % t, " ".join("%5.1f" % x for x in LV.envelope(o, al, 1, size, T, 48)))
raw = LV.remade(m, curve=([0.0, T], [0.0, T]))
m2 = m | raw
lab, info = LV.regions(m2)
for k, r in info.items(): print(k, {a: b for a, b in r.items() if a in ("level", "flat", "area", "sag", "mid", "low")})
a, b = lab.shape
for y in reversed(range(30)): print(" ".join("%3d" % lab[int((x + .5) * a / 44), int((y + .5) * b / 30)] for x in range(44)))
