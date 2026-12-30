"""table.py <parts>: set4/tless_NN = every part with photos on a table (the benchmark's own on_table). Sets with a table are copied as they are."""
import json, math, shutil, sys
from pathlib import Path
import numpy as np
from app import guard; guard.limit(5, 580)
dev = Path(__file__).resolve().parent.parent
base = (dev / "tools" / "sv.py").read_text(encoding="utf-8").split("def exact(name, shot):")[0].split("part, modes =")[0]
exec(compile(base, "sv", "exec"))
import cad_real_bench as RB
from PIL import Image
from tests.cad_photos import exif
fit = (dev / "tools" / "sv.py").read_text(encoding="utf-8"); fit = "def camera(name" + fit.split("def camera(name")[1].split("CAM = {}")[0]
for num in map(int, sys.argv[1:]):
    part = f"tless_{num:02d}"; out = dev / "set4" / part
    src = next(p for p in (dev / "real2" / part, dev / "real" / part, dev.parent / "cad" / "tless" / part) if (p / "photos/top.jpg").exists())
    corner = lambda q: np.median(np.asarray(Image.open(q).convert("RGB"), float)[:80, :80])
    if out.exists(): print(part, "exists"); continue
    (out / "photos").mkdir(parents=True); shutil.copy2(src / "truth.stl", out)
    if corner(src / "photos/front.jpg") > 25:
        for f in (src / "photos").iterdir(): shutil.copy2(f, out / "photos")
        if (src / "cad/shots.json").exists():
            (out / "cad").mkdir(); shutil.copy2(src / "cad/shots.json", out / "cad"); shutil.copytree(src / "cad/levels", out / "cad/levels")
        print(part, "copied from", src.parent.name); continue
    truth = trimesh.load(src / "truth.stl", force="mesh"); ext = truth.extents
    CORN = np.asarray(truth.convex_hull.vertices) - truth.bounds[0]; PTS = trimesh.sample.sample_surface(truth, int(2e6), seed=0)[0] - truth.bounds[0]; exec(compile(fit, "fit", "exec"))
    sheet = Image.new("RGB", (1500, 1000))
    for i, n in enumerate(("top", "front", "back", "right", "left", "bottom")):
        im = Image.open(src / "photos" / f"{n}.jpg"); f35 = im.getexif().get_ifd(0x8769).get(0xA405); im = im.convert("RGB"); a = ndimage.gaussian_filter(np.asarray(im, np.float32).max(2), 1.5)
        m = ndimage.binary_opening(a > 34, iterations=3); lab, k = ndimage.label(m); m = ndimage.binary_fill_holes(ndimage.binary_closing(lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, k + 1)))), iterations=6))
        c = max(measure.find_contours(np.pad(m, 1).astype(float), 0.5), key=len)[:, ::-1] - 1; s = {"outer": c[::4], "size": list(im.size), "f35": f35}
        f, Q, t, err = camera(n, s); im = RB.on_table(im, np.asarray(truth.vertices - truth.bounds[0]) @ Q.T + t, np.asarray(truth.faces), f, num); im.save(out / "photos" / f"{n}.jpg", quality=95, exif=exif(int(f35)))
        p = (CORN @ Q.T + t); p = f * p[:, :2] / p[:, 2:]; print(part, n, "f35", f35, "edge misfit px", round(err, 1), flush=True); sheet.paste(im.resize((375, 500)), (500 * (i % 3), 500 * (i // 3)))
    sheet.save(out / "sheet_table.jpg"); print(part, "put on a table")
