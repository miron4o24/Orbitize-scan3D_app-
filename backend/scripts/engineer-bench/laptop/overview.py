"""overview.py <folder> <out.jpg>: one row per part - photos, real shape, original, now, scores. folder/rows.json lists the rows; no rendering, only pasting."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
d, out = Path(sys.argv[1]), sys.argv[2]; rows = json.loads((d / "rows.json").read_text())
F = lambda n, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", n)
K, X = 300, [20, 330, 940, 1250, 1560, 1880]; W = 2300
def cell(path, i, n=420): return Image.open(path).convert("RGB").crop((i * n, 24, i * n + n, 420)).resize((K, int(K * 396 / 420)))
H = 170 + sum(70 if "title" in r else K + 14 for r in rows); im = Image.new("RGB", (W, H), "white"); g = ImageDraw.Draw(im)
g.text((20, 16), "Engineering mode: every test part, before and after", font=F(38, True), fill="black")
g.text((20, 66), "Score = how much of the built shape overlaps the real one. 1.00 is a perfect copy. Built from 6 photos and the measured size.", font=F(22), fill="#444")
for x, t in zip(X, ("Part", "Test photos (top, front)", "Real shape", "Original code", "Now", "Score")): g.text((x, 120), t, font=F(24, True), fill="black")
y = 160
for r in rows:
    if "title" in r:
        g.rectangle((0, y + 8, W, y + 58), fill="#e8edf3"); g.text((20, y + 18), r["title"], font=F(26, True), fill="black"); y += 70; continue
    g.text((X[0], y + 20), r["name"], font=F(30, True), fill="black"); g.multiline_text((X[0], y + 64), r.get("what", ""), font=F(20), fill="#444")
    im.paste(Image.open(d / r["photo"]).convert("RGB").resize((2 * K, K)), (X[1], y))
    im.paste(cell(d / r["now"], r["ti"]), (X[2], y))
    if r["old_score"] is None: g.rectangle((X[3], y, X[3] + K, y + K), fill="#f7e3e3"); g.text((X[3] + 30, y + 130), "refused to build", font=F(28, True), fill="#a22")
    else: im.paste(cell(d / r["old"], r["ti"] + 1), (X[3], y))
    im.paste(cell(d / r["now"], r["ti"] + 1), (X[4], y))
    a, b = r["old_score"], r["new_score"]; g.text((X[5], y + 60), f"original  {'-' if a is None else f'{a:.3f}'}", font=F(26), fill="#444"); g.text((X[5], y + 100), f"now       {b:.3f}", font=F(28, True), fill="black")
    diff = None if a is None else b - a; t, c = ("now builds", "#1a7a3a") if a is None else ("no change", "#666") if abs(diff) < 0.0005 else (f"{diff:+.3f}", "#1a7a3a" if diff > 0 else "#a22")
    g.text((X[5], y + 146), t, font=F(30, True), fill=c)
    y += K + 14; g.line((0, y - 7, W, y - 7), fill="#ddd")
im.save(out, quality=88); print(im.size)
