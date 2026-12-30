"""up.py <kind> <part>...: what upright.turns decides, from the cached maps, with its notes. The cached turns.json is only read."""
import os, sys, json, pickle, time
from pathlib import Path
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 300)
import trimesh
from app.cad import service as S, levels as LV, upright as UP
dev = Path(__file__).resolve().parent.parent
for name in sys.argv[2:]:
    job = dev / sys.argv[1] / name
    t = time.time()
    L, W, H = (float(x) for x in trimesh.load(job / "truth.stl", force="mesh").extents)
    sh = S.shots(job)
    got = {}
    was = UP.turns
    def spy(maps, views, lay=None, note=None):
        note = {} if note is None else note
        out = was(maps, views, lay, note)
        got["out"], got["note"] = out, note
        return out
    UP.turns = spy
    old = (job / "cad" / "turns.json").read_text() if (job / "cad" / "turns.json").exists() else None
    if old is not None: (job / "cad" / "turns.json").unlink()
    S.read_photos(job, sh, (L, W, H), S.sanitize_flips(None), False)
    if old is not None: (job / "cad" / "turns.json").write_text(old)
    elif (job / "cad" / "turns.json").exists(): (job / "cad" / "turns.json").unlink()
    UP.turns = was
    print("==", name, "cached", old, "now", got.get("out"), round(time.time() - t, 1), "s", flush=True)
    for k, (total, told) in sorted((got.get("note") or {}).items(), key=lambda q: -q[1][0]):
        print("  ", k, round(total, 2), " | ".join(" ".join(map(str, r)) for r in told))
