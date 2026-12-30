"""mkd.py <drawn part>...: inputs of service.with_levels for the drawn parts -> out/st/<part>_base.pkl"""
import pickle, sys
from pathlib import Path
from app import guard; guard.limit(2.5, 580)
import trimesh
from app.cad import service as S
dev = Path(__file__).resolve().parent.parent; to = dev / "out" / "st"; to.mkdir(exist_ok=True)
class Stop(BaseException): pass
for part in sys.argv[1:]:
    job = dev / "drawn" / part; L, W, H = (float(x) for x in trimesh.load(job / "truth.stl", force="mesh").extents)
    def grab(j, d, maps, views): pickle.dump((d, maps, views, part, (L, W, H)), open(to / f"{part}_base.pkl", "wb")); raise Stop
    S.with_levels = grab
    try: S.shots(job); S.assemble(job, {"L": L, "W": W, "H": H}); print(part, "NOT CAUGHT")
    except Stop: print(part, "saved", flush=True)
