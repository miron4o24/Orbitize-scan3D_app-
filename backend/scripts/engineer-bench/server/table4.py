"""Part 04's photos on a table (benchmark's own on_table) in real2/tless_04; the original folder stays."""
import sys
from pathlib import Path
sys.argv = ["sv.py", "tless_04", ""]
code = (Path(__file__).parent / "sv.py").read_text(encoding="utf-8").rsplit("for m in modes: run(m)", 1)[0].split("t0 = time.time(); EX =")[0]; exec(compile(code, "sv", "exec"))
import cad_real_bench as RB
from PIL import Image
from tests.cad_photos import exif
out = dev / "real2" / part; (out / "photos").mkdir(parents=True, exist_ok=True); shutil.copy2(src / "truth.stl", out)
o = Image.new("RGB", (1500, 1000))
for i, (n, s) in enumerate(raw.items()):
    f, Q, t, _ = camera(n, s); im = Image.open(src / "photos" / f"{n}.jpg").convert("RGB")
    im = RB.on_table(im, np.asarray(truth.vertices) @ Q.T + t, np.asarray(truth.faces), f, 4); im.save(out / "photos" / f"{n}.jpg", quality=95, exif=exif(int(round(s["f35"]))))
    o.paste(im.resize((375, 500)), (500 * (i % 3), 500 * (i // 3)))
o.save(res / "table4.jpg")
