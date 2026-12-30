"""abl.py <real|drawn> <part> <variant>...: IoU (as in the benchmark: hollow seen from six sides) of the model read with a change switched off."""
import sys, pickle, time, copy, numpy as np, trimesh
from pathlib import Path
from scipy import ndimage
from app.cad import levels as LV
dev = Path(__file__).resolve().parent.parent
kind, part, *vs = sys.argv[1:]
truth = trimesh.load(dev / kind / part / "truth.stl", force="mesh"); P0 = trimesh.sample.sample_surface(truth, int(4e6), seed=0)[0] - truth.bounds[0]; ext = truth.extents
def hull(s):
    f = np.ones(s.shape, bool)
    for ax in range(3): f &= np.maximum.accumulate(s, ax) & np.flip(np.maximum.accumulate(np.flip(s, ax), ax), ax)
    return f
def score(occ):
    n = np.array(occ.shape); A = np.zeros(occ.shape, bool); at = np.clip((P0 / ext * n).astype(int), 0, n - 1); A[tuple(at.T)] = True; A = hull(A)
    er = occ & ~ndimage.binary_erosion(occ, border_value=0); best = (0,)
    for fl in ((), (0, 1), (1, 2), (0, 2)):
        B = hull(np.flip(er, fl) if fl else er); best = max(best, (round(float((A & B).sum() / (A | B).sum()), 4), round(float((A & ~B).mean()), 3), round(float((B & ~A).mean()), 3)))
    return best
keep = {k: getattr(LV.Reader, k) for k in dir(LV.Reader) if callable(getattr(LV.Reader, k)) and not k.startswith("__")}; near = getattr(LV, "nearest", None)
for v in vs:
    for k, f in keep.items(): setattr(LV.Reader, k, f)
    LV.nearest = near
    for q in v.split("-")[1:]:
        if q == "nearest": LV.nearest = lambda found, level, tol: min(found)[1]
        elif q == "lowest": LV.nearest = lambda found, level, tol: min(z for _, z in found)
        elif q == "dent": LV.Reader.dented = lambda self, m, node: False
        elif q == "square":
            f0 = keep["square"]; LV.Reader.square = lambda self, *a, shrunk=False, **k: None if shrunk else f0(self, *a, **k)
        else: setattr(LV.Reader, q, lambda self, *a, **k: None)
    st = pickle.load(open(dev / "out/look" / part / "state.pkl", "rb")); t = time.time()
    try: r = LV.Reader(st["d"], st["maps"], st["views"]); r.run(); print(v, "iou, missing, extra", score(r.model.occ), "features", len(r.d["features"]), f"{time.time() - t:.0f}s", flush=True)
    except Exception as e: print(v, "ERR", repr(e)[:150], flush=True)
