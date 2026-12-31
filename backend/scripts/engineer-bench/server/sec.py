"""sec.py <run folder in out/tr>...: cross-sections through the middle: truth (left), built (right), as pictures, and the volumes."""
import sys
from pathlib import Path
import numpy as np, trimesh, shapely
from PIL import Image, ImageDraw
dev = Path(__file__).resolve().parent.parent; rows = []
def cut(m, k, n=360):
    m = m.copy(); m.apply_translation(-m.bounds.mean(0)); s = m.section(plane_origin=[0, 0, 0], plane_normal=np.eye(3)[k]); im = Image.new("L", (n, n), 255); size = m.extents.max() * 1.1
    if s is None: return im
    ax = [i for i in range(3) if i != k]; g = np.zeros((n, n), bool); lines = [q[:, ax] for q in s.discrete]
    for q in lines:
        t = Image.new("1", (n, n)); ImageDraw.Draw(t).polygon([(float((x / size + .5) * n), float((.5 - y / size) * n)) for x, y in q], fill=1); g ^= np.asarray(t)
    return Image.fromarray(np.where(g, 60, 255).astype(np.uint8))
for a in sys.argv[1:]:
    p = "_".join(a.split("_")[:2]); T = trimesh.load(dev / "set4" / p / "truth.stl", force="mesh"); B = trimesh.load(dev / "out/tr" / a / "ours.stl", force="mesh"); box = np.prod(T.extents)
    print(a, "volume truth", round(T.volume / box, 3), "built", round(B.volume / box, 3)); im = Image.new("L", (1440, 360), 255); [im.paste(cut(m, k), (360 * i, 0)) for i, (m, k) in enumerate(((T, 0), (B, 0), (T, 1), (B, 1)))]; rows.append(im)
o = Image.new("L", (1440, 360 * len(rows))); [o.paste(q, (0, 360 * i)) for i, q in enumerate(rows)]; o.save(dev / "out/sec.png")
