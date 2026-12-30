"""bld4.py <part> <design.json>: the whole build (made) with different orders of the attempts in common(); notes, volume, IoU."""
import json, os, sys, time, tempfile
from pathlib import Path
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 300)
import trimesh, cad_real_bench as CR
from app.cad import build as B, design as D
dev = Path(__file__).resolve().parent.parent; part = sys.argv[1]
d = json.load(open(dev / sys.argv[2], encoding="utf-8")); d = d.get("design", d); truth = trimesh.load(dev / "real" / part / "truth.stl", force="mesh")
H = B.HELPERS; i = H.index("def common("); j = H.index("def joined("); C = H[i:j]; k = C.index("    return sure([")
tail = lambda ways: C[:k] + "    return sure([" + ", ".join("lambda: " + w for w in ways) + "], good)\n\n\n"
W = {"a": "body.intersect(tool)", "b": "tool.intersect(body)", "n": "body.intersect(tool, clean=False)", "t": "body.intersect(tool, clean=False, tol=1e-3)",
     "u": "body.intersect(tool.translate(NUDGE))", "v": "body.intersect(tool.translate(NUDGE), clean=False)"}
box = D.total(d, "x") * D.total(d, "y") * D.total(d, "z")
for name, order in (("now", "abntuv"), ("nudge first", "abnuvt"), ("nudge no clean", "abnvut")):
    t = time.time(); B.HELPERS = H[:i] + tail([W[q] for q in order]) + H[j:]
    try:
        q, text, shape, notes = B.made(json.loads(json.dumps(d)))
        f = Path(tempfile.mkdtemp(dir=dev / "out")) / "p.stl"; shape.exportStl(str(f), 0.05, 0.2)
        print(name, "vol", round(shape.Volume() / box, 3), "whole", shape.isValid(), CR.compare(trimesh.load(f, force="mesh"), truth)[0], f"{time.time() - t:.0f}s", flush=True); f.unlink(); f.parent.rmdir()
        for n in notes: print("    ", n)
    except Exception as e: print(name, repr(e)[:200], flush=True)
