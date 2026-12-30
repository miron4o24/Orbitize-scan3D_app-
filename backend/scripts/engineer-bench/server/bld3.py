"""bld3.py: every way to intersect the two outline bodies of out/b8/part_code.py."""
import os
from pathlib import Path
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 300)
import cadquery as cq
dev = Path(__file__).resolve().parent.parent
code = (dev / "out/b8/part_code.py").read_text(encoding="utf-8").splitlines()
k = next(i for i, l in enumerate(code) if l.startswith("body = common("))
g = {"__name__": "part"}; exec("\n".join(code[:k]), g)
A, B, vol, N = g["body"], g["end_solid"], g["volume"], g["NUDGE"]; box = g["L"] * g["W"] * g["H"]
big = cq.Workplane("XY").box(g["L"] + 20, g["W"] + 20, g["H"] + 20, centered=False).translate((-10, -10, -10))
ways = {"A&B": lambda: A.intersect(B), "B&A": lambda: B.intersect(A), "noclean": lambda: A.intersect(B, clean=False), "tol": lambda: A.intersect(B, clean=False, tol=1e-3),
        "nudge": lambda: A.intersect(B.translate(N)), "nudge noclean": lambda: A.intersect(B.translate(N), clean=False),
        "A-(big-B)": lambda: A.cut(big.cut(B)), "B-(big-A)": lambda: B.cut(big.cut(A)), "A-(A-B)": lambda: A.cut(A.cut(B)), "A-B": lambda: A.cut(B)}
print("a", vol(A) / box, A.val().isValid(), "b", vol(B) / box, B.val().isValid(), "nudge", N)
for n, f in ways.items():
    try: q = f(); print(n, round(vol(q) / box, 4), q.val().isValid(), flush=True)
    except Exception as e: print(n, type(e).__name__, str(e)[:80], flush=True)
