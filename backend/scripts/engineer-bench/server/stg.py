"""stg.py <real|drawn> <part> <variant>...: IoU (as in the benchmark: hollow seen from six sides) of the model read with a change switched off."""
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
names = ("face", "settle", "missed", "fourth", "unseen", "even", "nested", "blind", "ledges", "floors", "exact", "bottoms", "plumb", "skirts", "drawn", "plain_top", "lined", "spare", "walled_in", "idle", "adrift", "complete", "beside", "sound")
for v in vs:
    st = pickle.load(open(dev / "out/look" / part / "state.pkl", "rb")); near = getattr(LV, "nearest", None)
    if v == "x-nearest": LV.nearest = lambda found, level, tol: min(found)[1]
    r = LV.Reader(st["d"], st["maps"], st["views"]); last = [None]; print("==", v)
    def wrap(fn, n):
        def go(*a, **k):
            out = fn(*a, **k); vol = float(r.model.occ.mean())
            if vol != last[0]: last[0] = vol; print("  ", n, a[0]["face"] if a and isinstance(a[0], dict) and "face" in a[0] else a[0] if a and isinstance(a[0], str) else "", "vol", round(vol, 3), "iou, missing, extra", score(r.model.occ), flush=True)
            return out
        return go
    for n in names:
        if hasattr(r, n): setattr(r, n, wrap(getattr(r, n), n))
    r.run(); LV.nearest = near
