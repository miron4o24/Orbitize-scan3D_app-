import numpy as np, trimesh
from scipy import ndimage
def hull(s):
    f = np.ones(s.shape, bool)
    for ax in range(3): f &= np.maximum.accumulate(s, ax) & np.flip(np.maximum.accumulate(np.flip(s, ax), ax), ax)
    return f
def scorer(path):
    t = trimesh.load(path, force="mesh"); P0 = trimesh.sample.sample_surface(t, int(4e6), seed=0)[0] - t.bounds[0]; ext = t.extents
    def score(occ):
        n = np.array(occ.shape); A = np.zeros(occ.shape, bool); at = np.clip((P0 / ext * n).astype(int), 0, n - 1); A[tuple(at.T)] = True; A = hull(A)
        er = occ & ~ndimage.binary_erosion(occ, border_value=0); best = (0,)
        for fl in ((), (0, 1), (1, 2), (0, 2)):
            B = hull(np.flip(er, fl) if fl else er); best = max(best, (round(float((A & B).sum() / (A | B).sum()), 3), round(float((A & ~B).mean()), 3), round(float((B & ~A).mean()), 3)))
        return best
    return score
