"""The benchmark of the code under test, with the score both ways: "iou" (middles matched, as before) and "placed" (where the part's own coordinates say)."""
import numpy as np
import cad_real_bench as RB
old = RB.compare
def compare(got, truth):
    row, g = old(got, truth); step = float(truth.extents.max()) / RB.CELL; shape = tuple(np.ceil(np.maximum(truth.extents, got.extents) / step).astype(int) + 1)
    A = RB.solid(truth, step, shape); c, best = truth.bounds.mean(0), (0, None)
    for Q in (np.diag([1, 1, 1]), np.diag([-1, -1, 1]), np.diag([1, -1, -1]), np.diag([-1, 1, -1])):
        h = got.copy(); h.vertices = (h.vertices - truth.extents / 2) @ Q.T + c; B = RB.solid(h, step, shape); v = float((A & B).sum() / max((A | B).sum(), 1))
        if v > best[0]: best = (v, h, round(float((B & ~A).sum() / (A | B).sum()), 3), round(float((A & ~B).sum() / (A | B).sum()), 3))
    return row | {"placed": round(best[0], 3), "extra": best[2], "missing": best[3], "size": got.extents.round(1).tolist()}, best[1]
RB.compare = compare
if __name__ == "__main__": RB.main()
