"""mk.py <part> <modes with .>: what goes into service.with_levels (d, maps, views), from the photos (base) and from the exact model (OD) -> out/st/<part>_<mode>.pkl"""
import pickle, sys
part, wanted = sys.argv[1:3]; sys.argv = ["sv.py", part, ""]
from pathlib import Path
code = (Path(__file__).parent / "sv.py").read_text(encoding="utf-8").rsplit("for m in modes: run(m)", 1)[0]; exec(compile(code, str(Path(__file__).parent / "sv.py"), "exec"))
to = dev / "out" / "st"; to.mkdir(exist_ok=True)
class Stop(BaseException): pass
now = [None]
def grab(job, d, maps, views): pickle.dump((d, maps, views, part, (L, W, H)), open(to / f"{part}_{now[0]}.pkl", "wb")); raise Stop
S.with_levels = grab
for m in wanted.split("."):
    now[0] = m
    try: run(m)
    except Stop: print(part, m, "saved")
