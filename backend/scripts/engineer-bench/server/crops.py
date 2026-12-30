"""crops.py <kind>...: every part's top and front photo, cropped around the outline -> out/crops/<kind>_<part>.jpg."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from app.cad import service as S, vision as VI
dev = Path(__file__).resolve().parent.parent; out = dev / "out/crops"; out.mkdir(parents=True, exist_ok=True)
for kind in sys.argv[1:]:
    for f in sorted((dev / kind).glob("*/cad/shots.json")):
        job = f.parent.parent; sh = json.loads(f.read_text(encoding="utf-8")); o = Image.new("RGB", (840, 420), "white")
        for i, v in enumerate(("top", "front")):
            if v not in sh or not S.photo_path(job, v): continue
            im = VI.load(S.photo_path(job, v)); p = np.asarray(sh[v]["outer"]); a, b = p.min(0), p.max(0); c, r = (a + b) / 2, 0.6 * (b - a).max()
            o.paste(im.convert("RGB").crop(tuple(int(q) for q in (*(c - r), *(c + r)))).resize((420, 420)), (420 * i, 0))
        o.save(out / f"{kind}_{job.name}.jpg", quality=88); print(kind, job.name)
