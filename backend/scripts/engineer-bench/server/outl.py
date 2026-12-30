"""outl.py <kind> <part> <k>: the outlines of the first k photos, with the app's own code; the rest is already in cad/shots.json.
One new photo per process, so that the models of one photo are gone before the next."""
import json, os, sys, time
from pathlib import Path
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 500)
from app.cad import service as S, vision as VI, locate as L
real = VI.located
def located(im):  # memory only: when the main models decline a photo, unload them before the backup ones start
    got = real(im)
    if got is None:
        import gc
        L.release(); gc.collect(); print("declined by the main models")
    return got
VI.located = located
kind, part, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
job = Path(__file__).resolve().parent.parent / kind / part
names, t = S.present(job)[:k], time.time()
S.present = lambda _: names
got = S.shots(job)
print("OUTL", part, k, {n: (got[n].get("by"), len(got[n]["outer"])) for n in names}, round(time.time() - t, 1), "s")
