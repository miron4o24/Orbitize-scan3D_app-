"""one.py <part> <view>: cut one photo of set4 out again from nothing and compare with the outline in the cache. Writes nothing there."""
import json, logging, os, sys, time
from pathlib import Path
logging.basicConfig(level=logging.INFO)
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 500)
import numpy as np
from shapely.geometry import Polygon
from app.cad import service as S, vision as VI, locate as L
job = Path(__file__).resolve().parent.parent / "set4" / sys.argv[1]; v = sys.argv[2]
p = S.photo_path(job, v); im = VI.load(p); t = time.time()
real = L.cut
def cut(*a):
    r = real(*a); print("SAM score", round(float(r[2]), 3), "needed", L.MIN_SCORE); return r
L.cut = cut
new = VI.segment(S.session(), p); old = json.loads((job / "cad/shots.json").read_text(encoding="utf-8"))[v]
a, b = (Polygon(q["outer"]).buffer(0) for q in (old, new))
print("ONE", sys.argv[1], v, "cached", old["by"], "now", new["by"], "available", L.available(), "overlap", round(a.intersection(b).area / a.union(b).area, 4), "holes", len(old["holes"]), len(new["holes"]), round(time.time() - t), "s")
