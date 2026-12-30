"""spare.py <part>: for every region that spare() looks at, how much of it reaches the height of the model."""
import sys, pickle, numpy as np
from pathlib import Path
from scipy import ndimage
from app.cad import levels as LV
dev = Path(__file__).resolve().parent.parent
st = pickle.load(open(dev / "out/look" / sys.argv[1] / "state.pkl", "rb"))
r = LV.Reader(st["d"], st["maps"], st["views"])
old = r.spare
def go(m):
    print("==", m["face"], "T", round(m["T"], 1), "least", LV.least_cells(m))
    for node in [n for n in LV.walk(m["root"]) if not n["flat"]] if m.get("root") else ():
        on = node["base"] & m["M"]
        if not on.any(): continue
        mid, tol = float(np.median(m["Z"][on])), max(LV.STEP * m["T"], LV.STEP_MM)
        low = on & (np.abs(m["Z"] - mid) < tol)
        near = LV.resized(r.model.near(m["axis"], m["sign"]), m["Z"].shape)
        wide = on & (near > mid + 2 * tol)
        cut = ndimage.binary_opening(low & (near > mid + 2 * tol), iterations=3)
        gap = (near - m["Z"])[wide]
        print(f"  cells {on.sum()} low {low.sum()/on.sum():.2f} mid {mid:.1f} tol {tol:.2f} wide {wide.sum()} cut {cut.sum()} near {np.median(near[wide]) if wide.any() else 0:.1f}",
              "reach at 1,1.5,2 tol:", [int((gap < k * tol).sum()) for k in (1, 1.5, 2)], "best gap p2,p10", np.round(np.percentile(gap, [2, 10]), 1) if wide.any() else "")
    n = len(r.new); old(m); print("  added", len(r.new) - n)
r.spare = go
r.run()
