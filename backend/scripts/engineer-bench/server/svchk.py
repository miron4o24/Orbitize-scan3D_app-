"""svchk.py <part>: read outline (red) and computed outline (green) on the photos; bounds of the built parts."""
import sys
part = sys.argv[1]; sys.argv = ["sv.py", part, ""]
from pathlib import Path
code = (Path(__file__).parent / "sv.py").read_text(encoding="utf-8").rsplit("for m in modes: run(m)", 1)[0]; exec(compile(code, str(Path(__file__).parent / "sv.py"), "exec"))
from PIL import Image, ImageDraw
o = Image.new("RGB", (1500, 1000))
for i, n in enumerate(raw):
    im = Image.open(src / "photos" / f"{n}.jpg").convert("RGB"); dr = ImageDraw.Draw(im); a = [tuple(p) for p in raw[n]["outer"]]; b = [tuple(p) for p in EX[n][0]["outer"]]
    dr.line(a + a[:1], fill=(255, 0, 0), width=4); dr.line(b + b[:1], fill=(0, 255, 0), width=3); q = np.array(a + b); x0, y0 = q.min(0) - 30; s = max(np.ptp(q, axis=0)) + 60
    o.paste(im.crop((int(x0), int(y0), int(x0 + s), int(y0 + s))).resize((500, 500)), (500 * (i % 3), 500 * (i // 3))); print(n, EX[n][2:])
o.save(res / f"chk_{part}.jpg")
for m in ("base", "OD", "O", "D"):
    f = res / f"{part}_{m}/cad/real/part.stl"
    if f.exists(): t = trimesh.load(f, force="mesh"); print(m, "bounds", t.bounds.round(2).tolist(), "true size", ext.round(2).tolist(), "bodies", t.body_count)
rows = Image.new("L", (6 * 250, 500))
for i, n in enumerate(raw):
    z = np.load(next((src / "cad/levels").glob(f"{n}-*.npz"))); b = [int(v) for v in z["box"]]; a = z["disp"].astype(np.float32); e = EX[n][1][b[1]:b[3], b[0]:b[2]]; e = LV.resized(e, a.shape) if e.shape != a.shape else e
    m = ndimage.binary_erosion(e > e.min() * 1.0005, iterations=4); k = lambda p, q: round(float(np.corrcoef(p, q)[0, 1]), 2)
    print(n, "read depth vs exact depth, correlation on the part:", k(a[m], e[m]), "inside spread mm", round(float(np.ptp(1 / np.percentile(e[m], [2, 98]))), 1))
    for j, q in enumerate((a, e)):
        lo, hi = np.percentile(q[m], [1, 99]); rows.paste(Image.fromarray(np.uint8(np.clip((q - lo) / max(hi - lo, 1e-9), 0, 1) * 255)).resize((250, 250)), (250 * i, 250 * j))
rows.save(res / f"dep_{part}.png")
