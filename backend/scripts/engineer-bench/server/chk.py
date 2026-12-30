"""chk.py <part>: the safety check on the reading of round 1 (lowest everywhere), with and without the lower limit in common()."""
import copy, json, os, pickle, sys
from pathlib import Path
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 500)
import numpy as np
from app.cad import build as B, levels as LV, trust as TR
dev = Path(__file__).resolve().parent.parent
real = LV.lowest; LV.lowest = lambda found, tol, leaning: real(found, tol, True)
st = pickle.load(open(dev / "out/look" / sys.argv[1] / "state.pkl", "rb")); plain = copy.deepcopy(st["d"])
r = LV.Reader(st["d"], st["maps"], st["views"]); new = r.run(); m = r.model
outers = {v: np.asarray(q["outer"], float).tolist() for v, q in st["views"].items() if v in ("top", "side", "end")}
own = {v: m.shadow(a).astype(int).tolist() for v, a in (("top", "z"), ("side", "y"), ("end", "x"))}
H = B.HELPERS; line = "    low = max(least * b, a + b - room * (1 + 1e-3))\n"; assert line in H
for name, text in (("fix on", H), ("fix off", H.replace(line, "    low = least * b\n"))):
    B.HELPERS = text; print(name, json.dumps(TR.verdict(copy.deepcopy(new), copy.deepcopy(plain), outers, float(m.occ.mean()), own)), flush=True)
