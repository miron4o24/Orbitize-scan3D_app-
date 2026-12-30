import numpy as np
from pathlib import Path
from PIL import Image
dev = Path(__file__).resolve().parent.parent
for root in (dev / "real", dev / "real2", dev.parent / "cad" / "tless"):
    print("##", root.name)
    for j in sorted(root.glob("tless_*")):
        got = []
        for n in ("top", "bottom", "front", "back", "right", "left"):
            f = j / "photos" / f"{n}.jpg"
            if not f.exists(): got.append("none"); continue
            a = np.asarray(Image.open(f).convert("RGB"), float); c = np.concatenate([a[:80, :80].reshape(-1, 3), a[-80:, -80:].reshape(-1, 3), a[:80, -80:].reshape(-1, 3), a[-80:, :80].reshape(-1, 3)])
            got.append("BLACK" if np.median(c) < 25 else str(int(np.median(c))))
        print(j.name, got, "raw" if (j / "raw").exists() else "", "truth" if (j / "truth.stl").exists() else "")
