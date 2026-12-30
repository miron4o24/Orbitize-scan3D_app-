"""look.py <real|drawn> <part>: height maps, regions and level tree of every photo -> out/look/<part>/ (pictures and text)."""
import os, pickle, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 300)
import trimesh
from app.cad import service as S, levels as LV, assemble as AS, design as D
kind, name = sys.argv[1:3]
dev = Path(__file__).resolve().parent.parent
job, out = dev / kind / name, dev / "out" / "look" / name
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
truth = trimesh.load(job / "truth.stl", force="mesh")
L, W, H = (float(x) for x in truth.extents)
sh = S.shots(job)
lay, views, warn, maps = S.read_photos(job, sh, (L, W, H), S.sanitize_flips(None), False)
views = LV.better_views(views, maps)
maps = LV.reframed(maps, views)
d = AS.assemble(views, L, W, H)
print("size", L, W, H, "read", round(time.time() - t0, 1), "s", warn)
pickle.dump({"d": d, "maps": maps, "views": views, "lay": lay}, open(out / "state.pkl", "wb"))
r = LV.Reader(d, maps, views)
rng = np.random.default_rng(1)
pal = rng.integers(60, 255, (400, 3)); pal[0] = 0
def show(a): return Image.fromarray(np.flipud(np.swapaxes(a, 0, 1)).astype(np.uint8)).resize((a.shape[0] * 2, a.shape[1] * 2), 0)
def text(node, i=0):
    s = r.shapes(m, node)
    sh_ = "; ".join(" ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in q.items() if k not in ("shape", "corners", "arcs")) for q in s)
    print("  " * i + f"{'up' if node.get('up') else 'down'} level {node['level']:.1f} flat {node['flat']} seen {node.get('seen')} cells {int(node['mask'].sum())} score {node.get('score', 0):.2f} | {sh_}")
    for k in node["kids"]: text(k, i + 1)
for n, m in maps.items():
    root = r.trees(m)
    print(f"\n== {n} face {m['face']} T {m['T']:.1f} U {m['U']:.1f} V {m['V']:.1f} step {m['step'][0]:.2f} curve {m['cam']['curve']}")
    if root is None: continue
    for k, q in m["info"].items(): print("  region", k, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in q.items()})
    text(root)
    z = np.repeat((np.clip(np.where(m["M"], m["Z"], 0) / m["T"], 0, 1) * 255)[..., None], 3, 2)
    a, b = show(z), show(pal[m["lab"] % 400])
    im = Image.new("RGB", (a.width, a.height + b.height + 8), "red"); im.paste(a, (0, 0)); im.paste(b, (0, a.height + 8))
    im.save(out / f"{n}.png")
    for q in r.rings(m): print("  ring", [round(float(x), 1) for x in (q["hole"].centroid.x, q["hole"].centroid.y, 2 * (q["hole"].area / np.pi) ** .5)], "full", round(q["full"], 2), "dark", round(q["dark"], 2), "part", round(q["part"], 2), "high", round(q["high"], 1))
print("total", round(time.time() - t0, 1), "s")
