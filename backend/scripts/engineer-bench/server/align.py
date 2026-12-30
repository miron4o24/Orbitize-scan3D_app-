"""align.py: for every saved result, the benchmark's score as it is (centres of the boxes matched) and with the built part put where its own coordinates say."""
import json, sys
from pathlib import Path
import numpy as np, trimesh
from app import guard; guard.limit(3, 580)
import cad_real_bench as RB
dev = Path(__file__).resolve().parent.parent
def both(t, g, tag):
    step = float(t.extents.max()) / RB.CELL; shape = tuple(np.ceil(np.maximum(t.extents, g.extents) / step).astype(int) + 1); A = RB.solid(t, step, shape); best = 0; c = t.bounds.mean(0); own = None
    for Q in (np.diag([1, 1, 1]), np.diag([-1, -1, 1]), np.diag([1, -1, -1]), np.diag([-1, 1, -1])):
        h = g.copy(); v = h.vertices - t.extents / 2; h.vertices = v @ Q.T + c; B = RB.solid(h, step, shape); q = float((A & B).sum() / (A | B).sum())
        if q > best: best, own = q, (int((B & ~A).sum()), int((A & ~B).sum()))
    print(tag, "centred", RB.compare(g, t)[0]["iou"], "in place", round(best, 3), "size built", g.extents.round(1).tolist(), "true", t.extents.round(1).tolist(), flush=True)
every = [f"tless_{n:02d}@real/tless_{n:02d}/cad/real/part.stl" for n in (2, 3, 5, 6, 8, 9, 10, 11, 15, 22, 24, 25, 27, 29)] + ["tless_04@real2/tless_04/cad/real/part.stl", "tless_04@out/t4_base/tless_04_ours.stl"]
if sys.argv[1] == "sv": every = [f"{q.name.rsplit('_', 1)[0]}@out/sv/{q.name}/cad/real/part.stl" for q in sorted((dev / "out/sv").glob("tless_*_*")) if (q / "cad/real/part.stl").exists()]
for f in every:
    part, stl = f.split("@"); t = trimesh.load(dev / "real" / part / "truth.stl", force="mesh"); g = trimesh.load(dev / stl, force="mesh"); both(t, g, f)
