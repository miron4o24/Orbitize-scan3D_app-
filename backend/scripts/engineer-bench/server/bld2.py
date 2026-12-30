"""bld2.py <design.json>: run the generated part.py statement by statement; the volume after each one that changes a solid."""
import ast, json, os, sys
from pathlib import Path
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 300)
from app.cad import build as B, design as D
dev = Path(__file__).resolve().parent.parent
d = json.load(open(dev / sys.argv[1], encoding="utf-8")); d = d.get("design", d)
box = D.value(d, "L") * D.value(d, "W") * D.value(d, "H")
code = B.code(B.clean(d)); (dev / "out" / "b8").mkdir(exist_ok=True); (dev / "out/b8/part_code.py").write_text(code, encoding="utf-8")
g = {"__name__": "part"}; last = {}
for node in ast.parse(code).body:
    src = ast.get_source_segment(code, node)
    try: exec(compile(ast.Module([node], []), "part", "exec"), g)
    except Exception as e: print("ERR", type(e).__name__, str(e)[:100], "|", src[:150]); break
    for k, v in list(g.items()):
        if isinstance(v, (list, dict)) or k.startswith("__"): continue
        try: s = v.val() if hasattr(v, "val") else v; q = round(sum(o.Volume() for o in (v.vals() if hasattr(v, "vals") else [v])) / box, 4)
        except Exception: continue
        if q and last.get(k) != (id(v), q):
            print(f"{node.lineno:4d} {k} vol {q} was {last.get(k, (0, 0))[1]} | {' '.join(src.split())[:170]}", flush=True); last[k] = (id(v), q)
